#!/usr/bin/env python3
"""Reproducible CPU, CUDA SASS, and live-SLQI verification script for Silqing 2.0.

Modes:
  --cpu-selftest : Pure-CPU verification (hygiene, README-to-receipt binding, negative controls, C++20/AVX-512 tests).
  --check        : Offline receipt + README binding + zero-energy-claim + repository hygiene audit.
  --audit-cuda   : Compile sm_86 CUDA kernels + verify <= 48 regs, 0 B spill/stack, 0 LDL/STL.
  --selftest-gpu : Run live CUDA sm_86 self-test (3/3 SEC, 3/3 DED, 1/1 IRIS, 0-ULP tree, Had.16.3).
  --run-slqi P   : Execute live .slqi benchmark with NVML telemetry against pack P.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent
BUILD_DIR = Path("/tmp/silqing_build")
RECEIPT_PATH = REPO_ROOT / "docs" / "V2_0_BENCHMARK_RECEIPT.json"

ENERGY_CONTROL_TAG = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
EXPECTED_SLQI_SHA256 = "87457ec564907865a9a1ec49711c2e3a36d0451eaad814fd36768b44a3a0b1bf"
EXPECTED_SLQI_BYTES = 12067738528
EXPECTED_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
EXPECTED_HF_URL = "https://huggingface.co/ahrazzle/Silqing-2.0"

README_POWER_CLAIM_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:J/tok|tok/J|Wh)\b|\b(?:Avg|Peak)\s+Power\s*\(`?W`?\))",
    re.IGNORECASE,
)


def _require(cond: bool, code: str, msg: str) -> None:
    """Fail-closed invariant check without using bare assert statements."""
    if not cond:
        raise ValueError(f"[{code}] {msg}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _validate_receipt_and_readme(receipt: dict[str, Any], readme_txt: str) -> dict[str, Any]:
    """Validate V2.0 benchmark receipt schema and bind every published README metric to it."""
    _require(receipt.get("schema") == "silqing.v2_0.verification_receipt", "BAD_SCHEMA", "Unexpected receipt schema")
    _require(receipt.get("release_stage") == "v2_0_live_silicon_verified", "BAD_STAGE", "Unexpected release_stage")
    _require(receipt.get("overall_status") == "HONEST_PARTIAL_KILL_GATE_DISCLOSURE", "BAD_STATUS", "Unexpected overall_status")
    _require(receipt.get("energy_power_status") == ENERGY_CONTROL_TAG, "BAD_ENERGY_TAG", "Unexpected energy tag")
    _require(receipt.get("energy_disclaimer") == ENERGY_DISCLAIMER, "BAD_DISCLAIMER", "Missing disclaimer")
    _require(receipt.get("huggingface_repo") == EXPECTED_HF_URL, "BAD_HF_REPO", "Unexpected huggingface_repo")

    art = receipt.get("artifact", {})
    _require(art.get("slqi_sha256") == EXPECTED_SLQI_SHA256, "BAD_SLQI_SHA", "SHA256 mismatch")
    _require(art.get("slqi_bytes") == EXPECTED_SLQI_BYTES, "BAD_SLQI_BYTES", "Byte count mismatch")
    _require(art.get("config_sha256") == EXPECTED_CONFIG_SHA256, "BAD_CONFIG_SHA", "config.json SHA256 mismatch")

    sass = receipt.get("compile_and_sass", {})
    _require(sass.get("arch") == "sm_86", "BAD_SASS_ARCH", "Unexpected SASS arch")
    _require(int(sass.get("max_regs", 999)) <= 48, "BAD_SASS_REGS", "max_regs > 48")
    _require(int(sass.get("stack_bytes", 1)) == 0 and int(sass.get("spill_bytes", 1)) == 0, "BAD_SASS_SPILL", "Non-zero stack/spill")
    _require(int(sass.get("sass_ldl", 1)) == 0 and int(sass.get("sass_stl", 1)) == 0, "BAD_SASS_LDLSTL", "Non-zero LDL/STL")

    parity = receipt.get("parity_and_safety", {})
    fp32 = parity.get("fp32_parity", {})
    traps = fp32.get("runtime_ded_iris_traps", {})
    _require(all(bool(traps.get(k)) for k in ("gpu_ded", "gpu_iris", "avx_cold_ded")), "BAD_RUNTIME_TRAPS", "All 3 runtime traps must pass")
    avx_h = parity.get("cpu_avx_hardening", {})
    _require(
        int(avx_h.get("u129_guard_rc", 0)) == -2
        and int(avx_h.get("freivalds_detected", 0)) == 64
        and int(avx_h.get("freivalds_total", 0)) == 64
        and bool(avx_h.get("asan_ubsan_clean"))
        and bool(avx_h.get("transpose_16x16_ok")),
        "BAD_AVX_HARDENING",
        "AVX hardening checks must pass",
    )

    t32k = receipt.get("t32k_arena_live", {})
    for prof in ("had163_3b2b", "had163_3b3b"):
        p_info = t32k.get(prof, {})
        _require(
            bool(p_info.get("fits_vram_cap"))
            and bool(p_info.get("pos_32767_step_ok"))
            and bool(p_info.get("pos_32768_rejected")),
            "BAD_T32K_FIT",
            f"T=32K fit failed for {prof}",
        )

    qual = receipt.get("quality", {})
    fp_q = qual.get("fp32_kv", {})
    q33 = qual.get("had163_3b3b", {})
    q32 = qual.get("had163_3b2b", {})
    _require(
        int(q33.get("passkey_niah_hits", 0)) == 40
        and int(q33.get("passkey_niah_total", 0)) == 40
        and int(q32.get("passkey_niah_hits", 0)) == 40
        and int(q32.get("passkey_niah_total", 0)) == 40,
        "BAD_PASSKEY",
        "Passkey 40/40 required",
    )

    nvml = receipt.get("nvml_benchmarks", {})
    for arm_name in ("b16_k3_default_kv", "b16_k3_fp32_kv", "b1_k3_default_kv", "b1_k3_fp32_kv", "b1_k1_default_kv"):
        arm = nvml.get(arm_name, {})
        _require(bool(arm.get("telemetry_complete")), "BAD_NVML_COMPLETE", f"Incomplete NVML on {arm_name}")
        _require(int(arm.get("kirchhoff_imbalance", 1)) == 0, "BAD_KIRCHHOFF", f"Non-zero Kirchhoff on {arm_name}")
        _require(int(arm.get("dyn_vram_delta_bytes", 1)) == 0, "BAD_DYN_VRAM", f"Non-zero dyn VRAM on {arm_name}")

    _require(EXPECTED_HF_URL in readme_txt, "README_HF_LINK", "README missing HF Silqing-2.0 link")
    _require(ENERGY_CONTROL_TAG in readme_txt, "README_UNCONTROLLED_TAG", "README missing UNCONTROLLED_LAPTOP_NOT_CLAIMED marker")
    _require("HF_UPLOAD_CHECKLIST.md" in readme_txt, "README_CHECKLIST_LINK", "README missing HF checklist link")
    _require(
        README_POWER_CLAIM_RE.search(readme_txt) is None,
        "README_POWER_CLAIM_FORBIDDEN",
        "Public GitHub README must not publish uncontrolled laptop W/J/tok/tok/J/Wh claims",
    )
    _require("not Lean-certified here" in readme_txt, "README_HOLOEMIT_SCOPE", "README must clarify cross-repo HoloEmit scope")

    # Bind exact formatted README values directly to receipt fields so tampering either fails --check.
    gsm_delta_33 = float(q33["gsm8k_k3_nll"]) - float(fp_q["gsm8k_k3_nll"])
    wt2_delta_33 = float(q33["wt2_k3_t2048_nll"]) - float(fp_q["wt2_k3_t2048_nll"])
    cd_delta_33 = float(q33["countdown_k3_nll"]) - float(fp_q["countdown_k3_nll"])
    wt2_delta_32 = float(q32["wt2_k3_t2048_nll"]) - float(fp_q["wt2_k3_t2048_nll"])

    bound_tokens = [
        ("README_BIND_B1_PARITY", f"{float(fp32['b1_max_logit_err']):.3e}"),
        ("README_BIND_B2_PARITY", f"{float(fp32['b2_seq260_max_logit_err']):.3e}"),
        ("README_BIND_B1_1031_PARITY", f"{float(fp32['b1_seq1031_max_logit_err']):.3e}"),
        ("README_BIND_B16_PARITY", f"{float(fp32['b16_max_logit_err']):.3e}"),
        ("README_BIND_B16_SEQ8_PARITY", f"{float(fp32['b16_seq8_max_logit_err']):.3e}"),
        ("README_BIND_WT2_33_NLL", f"{float(q33['wt2_k3_t2048_nll']):.4f}"),
        ("README_BIND_WT2_33_DELTA", f"+{wt2_delta_33:.4f}"),
        ("README_BIND_WT2_32_DELTA", f"+{wt2_delta_32:.4f}"),
        ("README_BIND_GSM8K_33_NLL", f"{float(q33['gsm8k_k3_nll']):.4f}"),
        ("README_BIND_GSM8K_33_DELTA", f"+{gsm_delta_33:.4f}"),
        ("README_BIND_CD_33_DELTA", f"+{cd_delta_33:.4f}"),
        ("README_BIND_VRAM_GIB", f"{int(t32k['had163_3b3b']['vram_used_bytes']) / (1024**3):.3f}"),
        ("README_BIND_SLOTS_33", f"{int(t32k['had163_3b3b']['hot_slots_active']):,}"),
        ("README_BIND_SLOTS_32", f"{int(t32k['had163_3b2b']['hot_slots_active']):,}"),
        ("README_BIND_B16_TOKS", f"{float(nvml['b16_k3_default_kv']['tok_per_s']):.2f}"),
        ("README_BIND_B16_FP32_TOKS", f"{float(nvml['b16_k3_fp32_kv']['tok_per_s']):.2f}"),
        ("README_BIND_B1_K3_TOKS", f"{float(nvml['b1_k3_default_kv']['tok_per_s']):.2f}"),
        ("README_BIND_B1_K3_FP32_TOKS", f"{float(nvml['b1_k3_fp32_kv']['tok_per_s']):.2f}"),
        ("README_BIND_B1_K1_TOKS", f"{float(nvml['b1_k1_default_kv']['tok_per_s']):.2f}"),
        ("README_BIND_B1_K3_HIT", f"{float(nvml['b1_k3_default_kv']['hyst2_hit_rate']) * 100.0:.2f}%"),
        ("README_BIND_B1_K3_CHATTER", f"{float(nvml['b1_k3_default_kv']['chatter_cut_frac']) * 100.0:.2f}%"),
        ("README_BIND_B1_K3_RECALL", f"{float(nvml['b1_k3_default_kv']['prefetch_recall']) * 100.0:.2f}%"),
        ("README_BIND_B1_K3_STALL", f"{float(nvml['b1_k3_default_kv']['cold_stall_ratio']):.4f}"),
        ("README_BIND_B16_HIT", f"{float(nvml['b16_k3_default_kv']['hyst2_hit_rate']) * 100.0:.2f}%"),
        ("README_BIND_MAIN_KERNELS", str(int(sass["main_kernels"]))),
        ("README_BIND_BENCH_KERNELS", str(int(sass["bench_kernel_entries"]))),
    ]
    for code, token in bound_tokens:
        _require(token in readme_txt, code, f"README missing receipt-bound token {token!r}")

    return {
        "mode": "check",
        "status": "PASS",
        "receipt_schema": receipt["schema"],
        "slqi_sha256": art["slqi_sha256"],
        "bound_tokens": len(bound_tokens),
    }


def _expect_fail_code(fn: Any, expected_code: str) -> None:
    try:
        fn()
    except ValueError as exc:
        if f"[{expected_code}]" not in str(exc):
            raise ValueError(f"Expected [{expected_code}], got: {exc}") from exc
        return
    raise ValueError(f"Expected failure [{expected_code}] did not trigger")


def run_negative_control_probes(receipt: dict[str, Any], readme_txt: str) -> int:
    """Verify tamper resistance across receipt fields, README figures, and power-claim gates."""
    probes = 0

    r_bad_schema = copy.deepcopy(receipt)
    r_bad_schema["schema"] = "tampered.schema"
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_bad_schema, readme_txt), "BAD_SCHEMA")
    probes += 1

    r_bad_trap = copy.deepcopy(receipt)
    r_bad_trap["parity_and_safety"]["fp32_parity"]["runtime_ded_iris_traps"]["avx_cold_ded"] = False
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_bad_trap, readme_txt), "BAD_RUNTIME_TRAPS")
    probes += 1

    r_bad_toks = copy.deepcopy(receipt)
    r_bad_toks["nvml_benchmarks"]["b1_k3_default_kv"]["tok_per_s"] = 99.99
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_bad_toks, readme_txt), "README_BIND_B1_K3_TOKS")
    probes += 1

    r_bad_gsm = copy.deepcopy(receipt)
    r_bad_gsm["quality"]["had163_3b3b"]["gsm8k_k3_nll"] = 1.4400
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_bad_gsm, readme_txt), "README_BIND_GSM8K_33_NLL")
    probes += 1

    bad_readme_toks = readme_txt.replace("36.47", "48.50")
    _expect_fail_code(lambda: _validate_receipt_and_readme(receipt, bad_readme_toks), "README_BIND_B1_K3_TOKS")
    probes += 1

    bad_readme_pwr = readme_txt + "\n| Avg Power | 0.5398 J/tok |\n"
    _expect_fail_code(lambda: _validate_receipt_and_readme(receipt, bad_readme_pwr), "README_POWER_CLAIM_FORBIDDEN")
    probes += 1

    bad_readme_holo = readme_txt.replace("not Lean-certified here", "Lean-certified here", 1)
    _expect_fail_code(lambda: _validate_receipt_and_readme(receipt, bad_readme_holo), "README_HOLOEMIT_SCOPE")
    probes += 1

    return probes


def check_receipt_and_hygiene() -> dict[str, Any]:
    _require(RECEIPT_PATH.is_file(), "MISSING_RECEIPT", f"Missing {RECEIPT_PATH}")
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    readme_path = REPO_ROOT / "README.md"
    _require(readme_path.is_file(), "MISSING_README", "Missing README.md")
    readme_txt = readme_path.read_text(encoding="utf-8")
    return _validate_receipt_and_readme(receipt, readme_txt)


def run_cpu_selftest() -> dict[str, Any]:
    chk = check_receipt_and_hygiene()
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    n_probes = run_negative_control_probes(receipt, readme_txt)

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r_test = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tests" / "test_silqing_cpu.py")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    _require(r_test.returncode == 0, "CPU_TEST_FAIL", r_test.stdout + r_test.stderr)
    cpu_res = json.loads(r_test.stdout.strip().splitlines()[-1])
    _require(cpu_res.get("status") == "PASS", "CPU_TEST_STATUS", str(cpu_res))
    return {
        "mode": "cpu-selftest",
        "status": "PASS",
        "receipt_check": chk,
        "negative_control_probes": n_probes,
        "cpu_suite": cpu_res,
    }


def run_cuda_audit() -> dict[str, Any]:
    nvcc = shutil.which("nvcc") or ("/opt/cuda/bin/nvcc" if Path("/opt/cuda/bin/nvcc").is_file() else "")
    _require(bool(nvcc), "NVCC_MISSING", "nvcc not found in PATH or /opt/cuda/bin")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(
        ["make", "compile-cuda", "compile-shared", "audit-sass"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    _require(r.returncode == 0, "CUDA_AUDIT_FAIL", r.stdout + r.stderr)
    pat = re.compile(
        r"Function properties for ([^\n]+)\n\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
        r"\nptxas info\s+: Used (\d+) registers"
    )
    entries = []
    for log_name in ("ptxas_kernels.log", "ptxas_bench.log", "ptxas_shared.log"):
        log_txt = (BUILD_DIR / log_name).read_text(encoding="utf-8")
        entries.extend(pat.findall(log_txt))
    _require(len(entries) >= 40, "KERNEL_COUNT", f"Expected >= 40 ptxas kernel entries, got {len(entries)}")
    max_regs = max(int(e[4]) for e in entries)
    max_stack = max(int(e[1]) for e in entries)
    spill = sum(int(e[2]) + int(e[3]) for e in entries)
    _require(max_regs <= 48 and max_stack == 0 and spill == 0, "SPILL_OR_REGS", f"regs={max_regs} stack={max_stack} spill={spill}")
    return {
        "mode": "audit-cuda",
        "status": "PASS",
        "entries": len(entries),
        "max_regs": max_regs,
        "stack_bytes": max_stack,
        "spill_bytes": spill,
    }


def run_gpu_selftest() -> dict[str, Any]:
    bench_bin = BUILD_DIR / "silqing_bench_sm86"
    if not bench_bin.is_file():
        run_cuda_audit()
    r = subprocess.run([str(bench_bin), "--selftest-gpu"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    _require(r.returncode == 0, "GPU_SELFTEST_FAIL", r.stdout + r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def run_slqi_bench(slqi_path: Path, batch: int, tokens: int) -> dict[str, Any]:
    _require(slqi_path.is_file(), "SLQI_MISSING", f"Missing {slqi_path}")
    _require(slqi_path.stat().st_size == EXPECTED_SLQI_BYTES, "SLQI_SIZE", f"Unexpected byte count for {slqi_path}")
    actual_sha = _sha256_file(slqi_path)
    _require(actual_sha == EXPECTED_SLQI_SHA256, "SLQI_SHA", f"Expected {EXPECTED_SLQI_SHA256}, got {actual_sha}")
    bench_bin = BUILD_DIR / "silqing_bench_sm86"
    if not bench_bin.is_file():
        run_cuda_audit()
    r = subprocess.run(
        [str(bench_bin), "--run-slqi", str(slqi_path), "--batch", str(batch), "--tokens", str(tokens)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    _require(r.returncode == 0, "SLQI_BENCH_FAIL", r.stdout + r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Silqing 2.0 Verification Suite")
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--audit-cuda", action="store_true")
    parser.add_argument("--selftest-gpu", action="store_true")
    parser.add_argument("--run-slqi", type=Path, default=None)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()

    if args.check:
        res = check_receipt_and_hygiene()
    elif args.audit_cuda:
        res = run_cuda_audit()
    elif args.selftest_gpu:
        res = run_gpu_selftest()
    elif args.run_slqi is not None:
        res = run_slqi_bench(args.run_slqi, args.batch, args.tokens)
    else:
        res = run_cpu_selftest()
    print(json.dumps(res, sort_keys=True))
    return 0 if res.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
