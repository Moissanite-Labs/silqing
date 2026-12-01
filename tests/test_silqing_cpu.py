#!/usr/bin/env python3
"""Pure-CPU unit, C++20/AVX-512 parity, SECDED fault-trap, and hygiene suite for Silqing 2.0.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", zero PyTorch/HF weight loads, pure Python stdlib).
Zero bare asserts, zero unseeded RNG, LF-only, bit-identical deterministic stdout across:
  python3 -I -B tests/test_silqing_cpu.py
  python3 -I -O -B tests/test_silqing_cpu.py
  python3 -I -B -W error tests/test_silqing_cpu.py
"""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = Path("/tmp/silqing_build")

INTERNAL_ID_RE = re.compile(
    r"(?:(?i:\btrack[-_ ]?s\d+[a-z0-9_-]*\b)"
    r"|\bEXP-Q\d+[A-Za-z0-9_-]*\b"
    r"|\bEXP-S\d+[A-Za-z0-9_-]*\b"
    r"|\bKG-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSOP-\d+[A-Za-z0-9-]*\b"
    r"|\bCS-\d+[A-Za-z0-9-]*\b"
    r"|\bAUDIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|\bP22[0-9][a-z]*\b"
    r"|\bP23[0-9][a-z]*\b"
    r"|\bS164\b|\bS18[0-9][a-z]?\b|\bS21[0-9][a-z]?\b|\bS232\b"
    + "|" + "expe" + "dition/track-"
    + "|" + "Pro" + "jects/expe" + "dition"
    + r"|\b(?:" + "kaizen-v" + r"\d+|" + "cartographer-p" + r"\d+|" + "corpus-p" + r"\d+|"
    + "council-" + "router|" + "swarm_" + "wait|" + "aletheia-" + "snaps|" + "aletheia_" + "mut_|" + "fast_" + "mut_)\b"
    + r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
)


class SilqingColdJob(ctypes.Structure):
    _fields_ = [
        ("w13_ptr", ctypes.c_void_p),
        ("w13_sc", ctypes.c_void_p),
        ("w2_ptr", ctypes.c_void_p),
        ("w2_sc", ctypes.c_void_p),
        ("weight", ctypes.c_float),
        ("tok_idx", ctypes.c_int32),
        ("is_45bpw", ctypes.c_int32),
    ]


class SilqingSecdedStats(ctypes.Structure):
    _fields_ = [
        ("sec_repaired", ctypes.c_uint32),
        ("ded_trapped", ctypes.c_uint32),
        ("safe_halt", ctypes.c_int),
    ]


def check_cond(cond: bool, name: str, failures: list[str]) -> None:
    if not cond:
        failures.append(name)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def monna7(e: int) -> int:
    r = 0
    for b in range(7):
        if (e >> b) & 1:
            r |= 1 << (6 - b)
    return r


def canonical_tree_reduce_128_py(xs: list[float]) -> float:
    warps: list[float] = []
    for w in range(4):
        lane = [f32(xs[w * 32 + i]) for i in range(32)]
        stride = 1
        while stride <= 16:
            nxt = [f32(lane[i] + lane[i ^ stride]) for i in range(32)]
            lane = nxt
            stride <<= 1
        warps.append(lane[0])
    return f32(f32(warps[0] + warps[1]) + f32(warps[2] + warps[3]))


def f32_bits(x: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", x))[0])


def swar127_in_domain_py(packed_u64: int) -> bool:
    return ((packed_u64 & 0x8080808080808080) == 0) and (
        (((packed_u64 - 0x0101010101010101) & (~packed_u64) & 0x8080808080808080) & 0xFFFFFFFFFFFFFFFF) == 0
    )


def swar127_negate_py(packed_u64: int) -> int:
    if not swar127_in_domain_py(packed_u64):
        return 0
    return ((~packed_u64) + 0x0101010101010101) & 0xFFFFFFFFFFFFFFFF


def cpu_has_avx512() -> bool:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return False
    txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            return {"avx512f", "avx512bw", "avx512dq", "avx512vl"}.issubset(flags)
    return False


def check_repo_hygiene(failures: list[str]) -> dict[str, int]:
    slash = chr(47)
    rx_home = re.compile(slash + "ho" + "me" + slash + r"[A-Za-z0-9._-]+")
    rx_users = re.compile(slash + "Us" + "ers" + slash + r"[A-Za-z0-9._-]+")
    rx_secret = re.compile(
        r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
        r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
    )
    weight_exts = {".slqi", ".slgb", ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".onnx", ".npz", ".npy", ".so", ".o", ".a"}
    text_exts = {".py", ".c", ".cpp", ".cu", ".cuh", ".hpp", ".h", ".md", ".json", ".yml", ".yaml", ".txt"}

    files_checked = 0
    elf_cnt = 0
    wt_cnt = 0
    pycache_cnt = 0
    for p in sorted(REPO_ROOT.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_symlink():
            failures.append(f"symlink:{p.relative_to(REPO_ROOT)}")
            continue
        if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo"):
            pycache_cnt += 1
            failures.append(f"pycache:{p.relative_to(REPO_ROOT)}")
            continue
        if p.is_file():
            files_checked += 1
            if p.suffix in weight_exts:
                wt_cnt += 1
                failures.append(f"weight_or_obj:{p.relative_to(REPO_ROOT)}")
            raw = p.read_bytes()
            if raw[:4] == b"\x7fELF":
                elf_cnt += 1
                failures.append(f"elf:{p.relative_to(REPO_ROOT)}")
            if p.suffix in text_exts or p.name == "Makefile":
                if b"\r" in raw:
                    failures.append(f"crlf:{p.relative_to(REPO_ROOT)}")
                txt = raw.decode("utf-8")
                if rx_home.search(txt) or rx_users.search(txt):
                    failures.append(f"home_leak:{p.relative_to(REPO_ROOT)}")
                if rx_secret.search(txt):
                    failures.append(f"secret_leak:{p.relative_to(REPO_ROOT)}")
                if INTERNAL_ID_RE.search(txt):
                    failures.append(f"internal_id:{p.relative_to(REPO_ROOT)}")
                if p.suffix == ".py":
                    tree = ast.parse(txt, filename=str(p))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Assert):
                            failures.append(f"bare_assert:{p.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', 0)}")
    return {"files_checked": files_checked, "elf": elf_cnt, "weights": wt_cnt, "pycache": pycache_cnt}


def _test_hardened_c11_ffi(lib: ctypes.CDLL, has_avx2: int, has_bw: int, has_vnni: int, failures: list[str]) -> dict[str, int | bool]:
    lib.silqing_transpose_16x16_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.silqing_transpose_16x16_i32.restype = ctypes.c_int
    src = (ctypes.c_int32 * 256)(*[((r * 37 - c * 19 + 11) ^ (r * c)) for r in range(16) for c in range(16)])
    dst = (ctypes.c_int32 * 256)()
    used_avx2 = ctypes.c_int(0)
    check_cond(lib.silqing_transpose_16x16_i32(src, dst, ctypes.byref(used_avx2)) == 0, "transpose_16x16", failures)
    for r in range(16):
        for c in range(16):
            check_cond(dst[c * 16 + r] == src[r * 16 + c], f"transpose_mismatch_{r}_{c}", failures)
    check_cond(lib.silqing_transpose_16x16_i32(src, src, None) == -1, "transpose_alias_fail_closed", failures)

    lib.silqing_s216_guard_u8_maddubs_domain.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.silqing_s216_guard_u8_maddubs_domain.restype = ctypes.c_int
    u_ok = (ctypes.c_uint8 * 32)(*([128] * 32))
    u_bad = (ctypes.c_uint8 * 32)(*([128] * 31 + [129]))
    check_cond(lib.silqing_s216_guard_u8_maddubs_domain(u_ok, 32) == 0, "guard_u128_ok", failures)
    check_cond(lib.silqing_s216_guard_u8_maddubs_domain(u_bad, 32) == -2, "guard_u129_rc_m2", failures)
    check_cond(lib.silqing_s216_guard_u8_maddubs_domain(u_ok, 15) == -1, "guard_bad_len_rc_m1", failures)

    sig = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    for fn in (
        lib.silqing_s216_split_scale16_u8s8_scalar,
        lib.silqing_s216_split_scale16_u8s8_avx2_guarded,
        lib.silqing_s216_split_scale16_u8s8_avx512bw_guarded,
        lib.silqing_s216_split_scale16_u8s8_avx512vnni,
    ):
        fn.argtypes = sig
        fn.restype = ctypes.c_int

    n_len = 128
    u_vals = [(i * 17 + 5) % 129 for i in range(n_len)]
    s_vals = [((i * 29 + 13) % 255) - 127 for i in range(n_len)]
    u_sc_vals = [3 + (g % 7) for g in range(n_len // 16)]
    s_sc_vals = [-5 + 2 * (g % 6) for g in range(n_len // 16)]
    ref_exact = sum(
        sum(u_vals[g * 16 + j] * s_vals[g * 16 + j] for j in range(16)) * u_sc_vals[g] * s_sc_vals[g]
        for g in range(n_len // 16)
    )
    u_c = (ctypes.c_uint8 * n_len)(*u_vals)
    s_c = (ctypes.c_int8 * n_len)(*s_vals)
    usc_c = (ctypes.c_int16 * (n_len // 16))(*u_sc_vals)
    ssc_c = (ctypes.c_int16 * (n_len // 16))(*s_sc_vals)

    out_sc = ctypes.c_int64(0)
    check_cond(lib.silqing_s216_split_scale16_u8s8_scalar(u_c, usc_c, s_c, ssc_c, n_len, ctypes.byref(out_sc)) == 0, "split_scalar_rc", failures)
    check_cond(out_sc.value == ref_exact, "split_scalar_val", failures)

    if has_avx2 == 1:
        out_a2 = ctypes.c_int64(0)
        check_cond(lib.silqing_s216_split_scale16_u8s8_avx2_guarded(u_c, usc_c, s_c, ssc_c, n_len, ctypes.byref(out_a2)) == 0, "split_avx2_rc", failures)
        check_cond(out_a2.value == ref_exact, "split_avx2_val", failures)
    if has_bw == 1:
        out_bw = ctypes.c_int64(0)
        check_cond(lib.silqing_s216_split_scale16_u8s8_avx512bw_guarded(u_c, usc_c, s_c, ssc_c, n_len, ctypes.byref(out_bw)) == 0, "split_bw_rc", failures)
        check_cond(out_bw.value == ref_exact, "split_bw_val", failures)
    if has_vnni == 1:
        out_vn = ctypes.c_int64(0)
        check_cond(lib.silqing_s216_split_scale16_u8s8_avx512vnni(u_c, usc_c, s_c, ssc_c, n_len, ctypes.byref(out_vn)) == 0, "split_vnni_rc", failures)
        check_cond(out_vn.value == ref_exact, "split_vnni_val", failures)

    u_sat = list(u_vals)
    s_sat = list(s_vals)
    u_sat[0] = 129
    u_sat[1] = 255
    s_sat[0] = -128
    s_sat[1] = -128
    u_sat_c = (ctypes.c_uint8 * n_len)(*u_sat)
    s_sat_c = (ctypes.c_int8 * n_len)(*s_sat)
    out_a2_sat = ctypes.c_int64(999)
    rc_a2_sat = lib.silqing_s216_split_scale16_u8s8_avx2_guarded(u_sat_c, usc_c, s_sat_c, ssc_c, n_len, ctypes.byref(out_a2_sat))
    check_cond(rc_a2_sat == -2 and out_a2_sat.value == 0, "avx2_u129_fail_closed", failures)
    out_bw_sat = ctypes.c_int64(999)
    rc_bw_sat = lib.silqing_s216_split_scale16_u8s8_avx512bw_guarded(u_sat_c, usc_c, s_sat_c, ssc_c, n_len, ctypes.byref(out_bw_sat))
    check_cond(rc_bw_sat == -2 and out_bw_sat.value == 0, "bw_u129_fail_closed", failures)

    lib.silqing_s216_run_freivalds_audit.argtypes = [ctypes.POINTER(ctypes.c_int)] * 5
    lib.silqing_s216_run_freivalds_audit.restype = ctypes.c_int
    f_clean = ctypes.c_int(0)
    f_det = ctypes.c_int(0)
    f_tot = ctypes.c_int(0)
    f_u129 = ctypes.c_int(0)
    f_tr = ctypes.c_int(0)
    rc_f = lib.silqing_s216_run_freivalds_audit(
        ctypes.byref(f_clean), ctypes.byref(f_det), ctypes.byref(f_tot), ctypes.byref(f_u129), ctypes.byref(f_tr)
    )
    check_cond(
        rc_f == 0 and f_clean.value == 1 and f_det.value == 64 and f_tot.value == 64 and f_u129.value == -2 and f_tr.value == 1,
        "freivalds_64of64_audit",
        failures,
    )

    lib.silqing_kv_h8_had163_selftest.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    lib.silqing_kv_h8_had163_selftest.restype = ctypes.c_int
    kv_err = ctypes.c_double(1.0)
    kv_bij = ctypes.c_int(0)
    rc_kv = lib.silqing_kv_h8_had163_selftest(ctypes.byref(kv_err), ctypes.byref(kv_bij))
    check_cond(rc_kv == 0 and kv_err.value == 0.0 and kv_bij.value == 1, "h8_had163_kv_selftest", failures)

    return {
        "freivalds_detected": int(f_det.value),
        "freivalds_total": int(f_tot.value),
        "kv_pack_bijection_ok": bool(kv_bij.value == 1),
        "u129_guard_rc": int(rc_bw_sat),
    }


def main() -> int:
    failures: list[str] = []
    hygiene = check_repo_hygiene(failures)

    rng = random.Random(20261128)
    xs = [f32(rng.uniform(-4.0, 4.0)) for _ in range(128)]
    py_tree = canonical_tree_reduce_128_py(xs)
    check_cond(math.isfinite(py_tree), "py_tree_finite", failures)

    seen_m = {monna7(e) for e in range(128)}
    check_cond(len(seen_m) == 128, "monna7_bijection", failures)

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cpu_bin = BUILD_DIR / "silqing_cpu_selftest"
    if not cpu_bin.is_file():
        subprocess.run(["make", "compile-cpu"], cwd=str(REPO_ROOT), env=env, check=True)
    p_cpu = subprocess.run([str(cpu_bin)], env=env, capture_output=True, text=True, check=False)
    check_cond(p_cpu.returncode == 0, f"silqing_cpu_selftest exit={p_cpu.returncode}", failures)
    cpu_json = json.loads(p_cpu.stdout.strip().splitlines()[-1]) if p_cpu.stdout.strip() else {}
    check_cond(cpu_json.get("status") == "PASS" and cpu_json.get("fails") == 0, "silqing_cpu_selftest status", failures)

    avx_bin = BUILD_DIR / "silqing_avx512_test"
    avx_so = BUILD_DIR / "libsilqing_avx512.so"
    if not avx_bin.is_file() or not avx_so.is_file():
        subprocess.run(["make", "compile-avx512"], cwd=str(REPO_ROOT), env=env, check=True)

    avx_mode = "compile_only_non_avx512_host"
    hardened_res: dict[str, int | bool] | None = None
    if cpu_has_avx512():
        avx_mode = "executed"
        p_avx = subprocess.run([str(avx_bin), "--self-test", "--quiet"], env=env, capture_output=True, text=True, check=False)
        check_cond(p_avx.returncode == 0, f"silqing_avx512_test exit={p_avx.returncode}", failures)

        lib = ctypes.CDLL(str(avx_so))
        lib.silqing_s216_cpu_features.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        lib.silqing_s216_cpu_features.restype = ctypes.c_int
        has_avx2 = ctypes.c_int(0)
        has_bw = ctypes.c_int(0)
        has_vnni = ctypes.c_int(0)
        check_cond(lib.silqing_s216_cpu_features(ctypes.byref(has_avx2), ctypes.byref(has_bw), ctypes.byref(has_vnni)) == 0, "cpu_features", failures)
        hardened_res = _test_hardened_c11_ffi(lib, has_avx2.value, has_bw.value, has_vnni.value, failures)

        lib.silqing_canonical_tree_reduce_128_c.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.silqing_canonical_tree_reduce_128_c.restype = ctypes.c_float
        lib.silqing_swar127_in_domain_u64.argtypes = [ctypes.c_uint64]
        lib.silqing_swar127_in_domain_u64.restype = ctypes.c_int
        lib.silqing_swar127_negate_u64.argtypes = [ctypes.c_uint64]
        lib.silqing_swar127_negate_u64.restype = ctypes.c_uint64
        lib.silqing_swar127_negate_u64_checked.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.silqing_swar127_negate_u64_checked.restype = ctypes.c_int

        edge_cases = [
            xs,
            [-0.0] * 128,
            [f32(math.ldexp(1.0, -140))] * 128,
            [f32(rng.uniform(-50.0, 50.0)) if i < 64 else f32(rng.uniform(-1e-6, 1e-6)) for i in range(128)],
        ]
        for case_idx, vec in enumerate(edge_cases):
            vec_c = (ctypes.c_float * 128)(*vec)
            c_tree = float(lib.silqing_canonical_tree_reduce_128_c(vec_c))
            py_val = canonical_tree_reduce_128_py(vec)
            check_cond(f32_bits(c_tree) == f32_bits(py_val), f"tree_reduce_case_{case_idx}", failures)

        for _ in range(16):
            bvals = [rng.randint(1, 127) for _ in range(8)]
            packed = 0
            for idx_b, bv in enumerate(bvals):
                packed |= (bv & 0xFF) << (8 * idx_b)
            check_cond(lib.silqing_swar127_in_domain_u64(ctypes.c_uint64(packed)) == 1, "swar127_valid_ffi", failures)
            chk_u64 = ctypes.c_uint64(0)
            check_cond(lib.silqing_swar127_negate_u64_checked(ctypes.c_uint64(packed), ctypes.byref(chk_u64)) == 0, "swar127_checked_ffi", failures)
            neg_c = int(lib.silqing_swar127_negate_u64(ctypes.c_uint64(packed)))
            check_cond(neg_c == swar127_negate_py(packed) and neg_c == int(chk_u64.value), "swar127_exact_ffi", failures)
        for bad_packed in (0x0101010101010001, 0x0101018001010101, 0x01010101FF010101):
            chk_bad = ctypes.c_uint64(0xDEADBEEF)
            check_cond(lib.silqing_swar127_in_domain_u64(ctypes.c_uint64(bad_packed)) == 0, "swar127_reject_ffi", failures)
            check_cond(lib.silqing_swar127_negate_u64(ctypes.c_uint64(bad_packed)) == 0, "swar127_fail_closed_ffi", failures)
            check_cond(
                lib.silqing_swar127_negate_u64_checked(ctypes.c_uint64(bad_packed), ctypes.byref(chk_bad)) != 0 and int(chk_bad.value) == 0,
                "swar127_checked_fail_closed_ffi",
                failures,
            )

        lib.silqing_avx512_run_selftest.argtypes = [ctypes.c_int]
        lib.silqing_avx512_run_selftest.restype = ctypes.c_int
        lib.silqing_avx512_run_cold_expert_ffn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(SilqingSecdedStats),
        ]
        lib.silqing_avx512_run_cold_expert_ffn.restype = ctypes.c_int
        lib.silqing_avx512_run_cold_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(SilqingColdJob), ctypes.c_void_p, ctypes.POINTER(SilqingSecdedStats),
        ]
        lib.silqing_avx512_run_cold_batch.restype = ctypes.c_int
        check_cond(lib.silqing_avx512_run_selftest(0) == 0, "silqing_avx512_run_selftest", failures)

        hidden = 2304
        inter = 1152
        w13_n_u64 = 2 * inter * (hidden // 32) * 2
        w13_n_sc = 2 * inter * (hidden // 32)
        w2_n_u64 = hidden * (inter // 32) * 2
        w2_n_sc = hidden * (inter // 32)
        w13_u64 = (ctypes.c_uint64 * w13_n_u64)(*([0x2222222222222222] * w13_n_u64))
        w13_sc = (ctypes.c_uint16 * w13_n_sc)(*([0x3800] * w13_n_sc))
        w2_u64 = (ctypes.c_uint64 * w2_n_u64)(*([0x2222222222222222] * w2_n_u64))
        w2_sc = (ctypes.c_uint16 * w2_n_sc)(*([0x3800] * w2_n_sc))

        x_vals = [f32(rng.gauss(0.0, 0.5)) for _ in range(4 * hidden)]
        x_batch = (ctypes.c_float * (4 * hidden))(*x_vals)
        ref_y = (ctypes.c_float * (4 * hidden))()
        st_ref = SilqingSecdedStats()
        for t in range(4):
            x_ptr = ctypes.cast(ctypes.byref(x_batch, t * hidden * 4), ctypes.c_void_p)
            y_ptr = ctypes.cast(ctypes.byref(ref_y, t * hidden * 4), ctypes.c_void_p)
            rc = lib.silqing_avx512_run_cold_expert_ffn(x_ptr, w13_u64, w13_sc, w2_u64, w2_sc, y_ptr, 1, 1, ctypes.byref(st_ref))
            check_cond(rc == 0 and st_ref.sec_repaired == 0 and st_ref.ded_trapped == 0, f"cold_ref_{t}", failures)

        for nj in (1, 4):
            out_y = (ctypes.c_float * (4 * hidden))()
            jobs = (SilqingColdJob * nj)()
            for j in range(nj):
                jobs[j].w13_ptr = ctypes.addressof(w13_u64)
                jobs[j].w13_sc = ctypes.addressof(w13_sc)
                jobs[j].w2_ptr = ctypes.addressof(w2_u64)
                jobs[j].w2_sc = ctypes.addressof(w2_sc)
                jobs[j].weight = 0.75
                jobs[j].tok_idx = j % 4
                jobs[j].is_45bpw = 1
            st_b = SilqingSecdedStats()
            rc_b = lib.silqing_avx512_run_cold_batch(x_batch, 4, nj, jobs, out_y, ctypes.byref(st_b))
            check_cond(rc_b == 0 and st_b.sec_repaired == 0 and st_b.ded_trapped == 0, f"cold_batch_nj_{nj}", failures)
            for j in range(nj):
                tok = j % 4
                base = tok * hidden
                bit_diffs = sum(
                    1
                    for d in range(hidden)
                    if not math.isfinite(out_y[base + d])
                    or f32_bits(out_y[base + d]) != f32_bits(ref_y[base + d] * f32(0.75))
                )
                check_cond(bit_diffs == 0, f"cold_batch_nj_{nj}_tok_{tok}", failures)

        w13_u64[0] ^= (1 << 4) | (1 << 8)
        out_ded = (ctypes.c_float * hidden)(*([1.0] * hidden))
        job_ded = (SilqingColdJob * 1)()
        job_ded[0].w13_ptr = ctypes.addressof(w13_u64)
        job_ded[0].w13_sc = ctypes.addressof(w13_sc)
        job_ded[0].w2_ptr = ctypes.addressof(w2_u64)
        job_ded[0].w2_sc = ctypes.addressof(w2_sc)
        job_ded[0].weight = 1.0
        job_ded[0].tok_idx = 0
        job_ded[0].is_45bpw = 1
        st_ded = SilqingSecdedStats()
        rc_ded = lib.silqing_avx512_run_cold_batch(x_batch, 1, 1, job_ded, out_ded, ctypes.byref(st_ded))
        check_cond(rc_ded != 0 and st_ded.ded_trapped >= 1 and st_ded.safe_halt == 1, "cold_batch_ded_halt", failures)
        check_cond(max(abs(out_ded[d]) for d in range(hidden)) == 0.0, "cold_batch_ded_zero", failures)

    status = "PASS" if not failures else "FAIL"
    print(json.dumps({
        "mode": "test_silqing_cpu",
        "status": status,
        "fails": len(failures),
        "failures": failures,
        "avx512_runtime": avx_mode,
        "hardened_c11": hardened_res,
        "hygiene": hygiene,
        "cpu_selftest": cpu_json,
    }, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
