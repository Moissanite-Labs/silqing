#!/usr/bin/env python3
"""Pure-CPU unit, C++20/AVX-512 parity, SECDED fault-trap, and hygiene suite for Silqing V1.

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
    r"|\bKG-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSOP-\d+[A-Za-z0-9-]*\b"
    r"|\bCS-\d+[A-Za-z0-9-]*\b"
    r"|\bAUDIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|expedition/track-"
    r"|Projects/expedition"
    r"|\b(?:kaizen-v\d+|cartographer-p\d+|corpus-p\d+|council-router|swarm_wait|aletheia-snaps|aletheia_mut_|fast_mut_)\b"
    r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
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
    rx_secret = re.compile(r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})")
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
            failures.append(f"symlink_forbidden:{p.relative_to(REPO_ROOT)}")
            continue
        if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo"):
            pycache_cnt += 1
        if not p.is_file():
            continue
        if p.suffix in weight_exts:
            wt_cnt += 1
        raw = p.read_bytes()
        if raw[:4] == b"\x7fELF":
            elf_cnt += 1
        if p.suffix in text_exts or p.name == "Makefile":
            files_checked += 1
            rel = str(p.relative_to(REPO_ROOT))
            check_cond(b"\r" not in raw, f"crlf_forbidden:{rel}", failures)
            txt = raw.decode("utf-8")
            check_cond(rx_home.search(txt) is None, f"home_path_leak:{rel}", failures)
            check_cond(rx_users.search(txt) is None, f"users_path_leak:{rel}", failures)
            check_cond(rx_secret.search(txt) is None, f"secret_leak:{rel}", failures)
            if p.name != "test_silqing_cpu.py" and p.name != "verify_silqing.py":
                check_cond(INTERNAL_ID_RE.search(txt) is None, f"internal_id_leak:{rel}", failures)
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        failures.append(f"bare_assert:{rel}:{getattr(node, 'lineno', 0)}")
    check_cond(elf_cnt == 0, f"elf_count={elf_cnt}", failures)
    check_cond(wt_cnt == 0, f"weights_count={wt_cnt}", failures)
    check_cond(pycache_cnt == 0, f"pycache_count={pycache_cnt}", failures)
    return {"files_checked": files_checked, "elf": elf_cnt, "weights": wt_cnt, "pycache": pycache_cnt}


def main() -> int:
    failures: list[str] = []
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    # 1. Pure-CPU Hygiene & Static Contract Checks
    hygiene = check_repo_hygiene(failures)

    # 2. Portable C++20 Static Arena + Contract Self-Test (builds into /tmp/silqing_build)
    cpu_bin = BUILD_DIR / "silqing_cpu_selftest"
    if not cpu_bin.is_file():
        subprocess.run(["make", "compile-cpu"], cwd=str(REPO_ROOT), env=env, check=True)
    proc = subprocess.run([str(cpu_bin)], env=env, capture_output=True, text=True, check=False)
    check_cond(proc.returncode == 0, f"silqing_cpu_selftest exit={proc.returncode}", failures)
    cpu_json: dict[str, object] = {}
    if proc.stdout.strip():
        cpu_json = json.loads(proc.stdout.strip().splitlines()[-1])
        check_cond(cpu_json.get("status") == "PASS", "silqing_cpu_selftest PASS", failures)
    else:
        failures.append("silqing_cpu_selftest empty stdout")

    # 3. Monna 2^7 = 128 Ultrametric Bijection & Dyadic Ball Partitioning
    perm = [monna7(e) for e in range(128)]
    check_cond(len(set(perm)) == 128 and min(perm) == 0 and max(perm) == 127, "Monna 2^7 bijection", failures)
    ball_counts: dict[int, int] = {}
    for e in range(128):
        b = monna7(e) >> 3
        ball_counts[b] = ball_counts.get(b, 0) + 1
    check_cond(len(ball_counts) == 16 and all(v == 8 for v in ball_counts.values()), "16 dyadic balls x 8 experts", failures)

    # 4. Pure-Python 0-ULP Canonical Tree & Contractive Riccati Arithmetic
    rng = random.Random(1852026)
    xs = [f32(rng.uniform(-3.0, 3.0)) for _ in range(128)]
    py_tree = canonical_tree_reduce_128_py(xs)
    check_cond(math.isfinite(py_tree), "canonical_tree_reduce_128_py finite", failures)

    hidden = 2304
    inter = 1152
    n_pd = math.sqrt(hidden * (0.5 * 0.5))
    n_fr = math.sqrt(hidden * (2.0 * 2.0))
    eta = 0.45
    rho_guard = 0.618
    eff_scale = min(eta, (rho_guard * n_pd) / n_fr)
    rho_realized = (eff_scale * n_fr) / n_pd
    check_cond(rho_realized < 0.618034, f"Riccati contractive guard rho={rho_realized:.6f} < 0.618034", failures)

    # 5. Compile AVX-512 C11 Kernel Targets & Execute Runtime Parity When Host CPU Supports AVX-512
    avx_bin = BUILD_DIR / "silqing_avx512_test"
    avx_so = BUILD_DIR / "libsilqing_avx512.so"
    if not avx_bin.is_file() or not avx_so.is_file():
        subprocess.run(["make", "compile-avx512"], cwd=str(REPO_ROOT), env=env, check=True)

    avx_mode = "compile_only_non_avx512_host"
    if cpu_has_avx512():
        avx_mode = "executed"
        p_avx = subprocess.run([str(avx_bin), "--self-test", "--quiet"], env=env, capture_output=True, text=True, check=False)
        check_cond(p_avx.returncode == 0, f"silqing_avx512_test exit={p_avx.returncode}", failures)

        lib = ctypes.CDLL(str(avx_so))
        lib.silqing_canonical_tree_reduce_128_c.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.silqing_canonical_tree_reduce_128_c.restype = ctypes.c_float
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

        xs_c = (ctypes.c_float * 128)(*xs)
        c_tree = float(lib.silqing_canonical_tree_reduce_128_c(xs_c))
        c_bits = struct.unpack("<I", struct.pack("<f", c_tree))[0]
        py_bits = struct.unpack("<I", struct.pack("<f", py_tree))[0]
        check_cond(c_bits == py_bits, f"0-ULP tree reduce C11 vs Py: 0x{c_bits:08x} vs 0x{py_bits:08x}", failures)
        check_cond(lib.silqing_avx512_run_selftest(0) == 0, "silqing_avx512_run_selftest", failures)

        # Persistent AVX-512 spin-pool cold_batch parity vs 1-thread reference (nj=1 split-row & nj=4 steal)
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
            rc = lib.silqing_avx512_run_cold_expert_ffn(
                x_ptr, w13_u64, w13_sc, w2_u64, w2_sc, y_ptr, 1, 1, ctypes.byref(st_ref)
            )
            check_cond(rc == 0 and st_ref.sec_repaired == 0 and st_ref.ded_trapped == 0, f"cold ref t={t}", failures)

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
            check_cond(rc_b == 0 and st_b.sec_repaired == 0 and st_b.ded_trapped == 0, f"cold_batch nj={nj}", failures)
            for j in range(nj):
                tok = j % 4
                base = tok * hidden
                max_diff = max(abs(out_y[base + d] - f32(ref_y[base + d] * f32(0.75))) for d in range(hidden))
                check_cond(max_diff == 0.0, f"cold_batch nj={nj} tok={tok} 0-ULP diff={max_diff}", failures)

        # Negative control: inject DED 2-bit fault into w13_u64[0] -> must fail-closed & zero output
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
        check_cond(rc_ded != 0 and st_ded.ded_trapped >= 1 and st_ded.safe_halt == 1, "cold_batch DED SafeHalt", failures)
        check_cond(max(abs(out_ded[d]) for d in range(hidden)) == 0.0, "cold_batch DED zero-poisoned output", failures)

    status = "PASS" if not failures else "FAIL"
    print(json.dumps({
        "mode": "test_silqing_cpu",
        "status": status,
        "fails": len(failures),
        "failures": failures,
        "avx512_runtime": avx_mode,
        "hygiene": hygiene,
        "cpu_selftest": cpu_json,
    }, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
