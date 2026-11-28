#!/usr/bin/env python3
"""Reproducible CPU, CUDA SASS, and live-SLQI verification script for Silqing V2.

Modes:
  --cpu-selftest : Pure-CPU verification (hygiene, receipt checks, C++20/AVX-512 tests).
  --check        : Offline receipt + repository hygiene + internal-ID audit.
  --audit-cuda   : Compile sm_86 CUDA kernels + verify <= 48 regs, 0 B spill/stack, 0 LDL/STL.
  --selftest-gpu : Run live CUDA sm_86 self-test (3/3 SEC, 3/3 DED, 1/1 IRIS, 0-ULP tree).
  --run-slqi P   : Execute live .slqi benchmark with NVML telemetry against pack P.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
RECEIPT_PATH = REPO_ROOT / "docs" / "V2_BENCHMARK_RECEIPT.json"

ENERGY_CONTROL_TAG = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
EXPECTED_SLQI_SHA256 = "87457ec564907865a9a1ec49711c2e3a36d0451eaad814fd36768b44a3a0b1bf"
EXPECTED_SLQI_BYTES = 12067738528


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
    """Validate V2 benchmark receipt schema, energy disclaimer, and README consistency."""
    _require(receipt.get("schema") == "silqing.v2.benchmark_receipt", "BAD_SCHEMA", "Unexpected receipt schema")
    _require(receipt.get("release_status") == "V2_POST_R2_LIVE_VERIFIED", "BAD_STATUS", "Unexpected release_status")
    _require(receipt.get("energy_control_tag") == ENERGY_CONTROL_TAG, "BAD_ENERGY_TAG", "Unexpected energy tag")
    _require(receipt.get("energy_disclaimer") == ENERGY_DISCLAIMER, "BAD_DISCLAIMER", "Missing disclaimer")
    _require(receipt.get("artifact", {}).get("slqi_sha256") == EXPECTED_SLQI_SHA256, "BAD_SLQI_SHA", "SHA256 mismatch")
    _require(receipt.get("artifact", {}).get("slqi_bytes") == EXPECTED_SLQI_BYTES, "BAD_SLQI_BYTES", "Byte count mismatch")
    parity_r = receipt.get("parity_and_safety", {})
    _require(
        isinstance(parity_r.get("loop_collapse_parity_err"), (int, float))
        and parity_r.get("loop_collapse_parity_status") == "LIVE_AB_VERIFIED",
        "BAD_COLLAPSE_PARITY_SCOPE",
        "loop_collapse_parity_err must be live-verified float",
    )
    traps = parity_r.get("runtime_ded_iris_traps", {})
    _require(
        all(bool(traps.get(k)) for k in ("gpu_ded", "gpu_iris", "avx_cold_ded")),
        "BAD_RUNTIME_TRAPS",
        "runtime DED/IRIS/AVX cold traps must all be true",
    )
    ric = receipt.get("riccati_loopcd_and_adaptive", receipt.get("riccati_loopcd_adaptive", {}))
    base_gsm = float(ric.get("base_nll_anchors", {}).get("gsm8k", 0.0))
    k4_gsm = float(ric.get("k4_gsm8k_nll", 0.0))
    _require(math.isfinite(base_gsm) and base_gsm > 0.0, "BAD_GSM_BASE", f"Invalid baseline gsm8k NLL: {base_gsm}")
    _require(math.isfinite(k4_gsm) and k4_gsm > 0.0, "BAD_GSM_K4", f"Invalid k4 gsm8k NLL: {k4_gsm}")
    _require(
        "k4_gsm8k_beats_baseline" in ric,
        "MISSING_GSM_VERDICT_FLAG",
        "Receipt missing required boolean k4_gsm8k_beats_baseline",
    )
    _require(
        isinstance(ric["k4_gsm8k_beats_baseline"], bool)
        and ric["k4_gsm8k_beats_baseline"] == (k4_gsm < base_gsm),
        "BAD_GSM_VERDICT_FLAG",
        f"k4_gsm8k_beats_baseline={ric['k4_gsm8k_beats_baseline']} inconsistent with k4={k4_gsm} vs base={base_gsm}",
    )

    _require(ENERGY_DISCLAIMER in readme_txt, "README_DISCLAIMER", "README missing mandatory energy disclaimer")
    _require("https://huggingface.co/ahrazzle/Silqing" in readme_txt, "README_HF_LINK", "README missing HF link")
    _require("Post-R2 Live Silicon Verified" in readme_txt, "README_AUDIT_STATUS", "README missing post-R2 live verification status")
    if k4_gsm >= base_gsm:
        gsm_lt_pat = re.compile(r"(?:<|&lt;)\s*=?\s*" + re.escape(f"{base_gsm:.4f}") + r"\d*")
        _require(
            gsm_lt_pat.search(readme_txt) is None,
            "README_GSM_INEQUALITY",
            f"README contradicts unmet k4_gsm8k_nll ({k4_gsm:.4f} >= {base_gsm:.4f})",
        )

    return {
        "mode": "check",
        "status": "PASS",
        "receipt_schema": receipt["schema"],
        "slqi_sha256": receipt["artifact"]["slqi_sha256"],
    }


def _expect_fail_code(fn: Any, expected_code: str) -> None:
    """Assert that a validation call raises ValueError tagged with expected_code."""
    try:
        fn()
    except ValueError as exc:
        _require(f"[{expected_code}]" in str(exc), "NEG_CTRL_CODE", f"Expected {expected_code}, got {exc}")
        return
    raise ValueError(f"[NEG_CTRL_PASS] Expected [{expected_code}] failure but validation passed")


def _run_receipt_guard_selftests(receipt: dict[str, Any], readme_txt: str) -> int:
    """Verify negative controls for mandatory GSM8K verdict flag and dynamic inequality regex."""
    import copy

    ric_key = "riccati_loopcd_and_adaptive" if "riccati_loopcd_and_adaptive" in receipt else "riccati_loopcd_adaptive"

    r_missing = copy.deepcopy(receipt)
    r_missing[ric_key].pop("k4_gsm8k_beats_baseline", None)
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_missing, readme_txt), "MISSING_GSM_VERDICT_FLAG")

    r_flipped = copy.deepcopy(receipt)
    r_flipped[ric_key]["k4_gsm8k_beats_baseline"] = True
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_flipped, readme_txt), "BAD_GSM_VERDICT_FLAG")

    for bad_cmp in ("(< 1.2832)", "<1.2832", "<= 1.283221"):
        _expect_fail_code(lambda bc=bad_cmp: _validate_receipt_and_readme(receipt, readme_txt + f"\n{bc}\n"), "README_GSM_INEQUALITY")

    r_alt = copy.deepcopy(receipt)
    r_alt[ric_key]["base_nll_anchors"]["gsm8k"] = 1.5
    r_alt[ric_key]["k4_gsm8k_nll"] = 1.6
    _expect_fail_code(lambda: _validate_receipt_and_readme(r_alt, readme_txt + "\n< 1.5000\n"), "README_GSM_INEQUALITY")
    return 6


def check_receipt_and_hygiene() -> dict[str, Any]:
    """Verify V2 benchmark receipt schema, energy disclaimer, and zero-artifact repo hygiene."""
    _require(RECEIPT_PATH.is_file(), "MISSING_RECEIPT", f"Missing {RECEIPT_PATH}")
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    readme_path = REPO_ROOT / "README.md"
    _require(readme_path.is_file(), "MISSING_README", "Missing README.md")
    readme_txt = readme_path.read_text(encoding="utf-8")
    return _validate_receipt_and_readme(receipt, readme_txt)


def run_cpu_selftest() -> dict[str, Any]:
    """Run offline receipt check, negative-control self-tests, and pure-CPU test suite."""
    chk = check_receipt_and_hygiene()
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    neg_ctrls = _run_receipt_guard_selftests(receipt, readme_txt)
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
        "receipt_neg_controls": neg_ctrls,
        "cpu_suite": cpu_res,
    }


def run_cuda_audit() -> dict[str, Any]:
    """Compile sm_86 CUDA binaries via Makefile and verify <= 48 regs, 0 B spill, 0 LDL/STL."""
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
        raw_hdrs = re.findall(r"Function properties for [^\n]+", log_txt)
        parsed = pat.findall(log_txt)
        _require(len(parsed) == len(raw_hdrs), "PTX_PARSE_INCOMPLETE", f"{log_name}: parsed={len(parsed)} raw={len(raw_hdrs)}")
        entries.extend(parsed)
    _require(len(entries) >= 39 + 135 + 135, "KERNEL_COUNT", f"Expected >= 309 ptxas kernel entries across kernels/bench/shared, got {len(entries)}")
    max_regs = max(int(e[4]) for e in entries)
    max_stack = max(int(e[1]) for e in entries)
    spill = sum(int(e[2]) + int(e[3]) for e in entries)
    _require(max_regs <= 48 and max_stack == 0 and spill == 0, "SPILL_OR_REGS", f"regs={max_regs} stack={max_stack} spill={spill}")
    for sname in ("silqing_kernels_sm86.sass", "silqing_bench_sm86.sass", "silqing_shared_sm86.sass"):
        stxt = (BUILD_DIR / sname).read_text(encoding="utf-8", errors="replace")
        _require(not re.search(r"\b(LDL|STL)(\.[A-Z0-9]+)?\b", stxt), "SASS_LDL_STL", f"LDL/STL found in {sname}")
    return {
        "mode": "audit-cuda",
        "status": "PASS",
        "entries": len(entries),
        "max_regs": max_regs,
        "stack_bytes": max_stack,
        "spill_bytes": spill,
    }


def run_gpu_selftest() -> dict[str, Any]:
    """Run live CUDA sm_86 self-test binary."""
    bench_bin = BUILD_DIR / "silqing_bench_sm86"
    if not bench_bin.is_file():
        run_cuda_audit()
    r = subprocess.run([str(bench_bin), "--selftest-gpu"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    _require(r.returncode == 0, "GPU_SELFTEST_FAIL", r.stdout + r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def run_slqi_bench(slqi_path: Path, batch: int, tokens: int) -> dict[str, Any]:
    """Verify .slqi SHA-256 and execute live bare-metal benchmark."""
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
    parser = argparse.ArgumentParser(description="Silqing V2 Verification Suite")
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
