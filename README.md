<p align="center">
  <a href="https://github.com/Moissanite-Labs/silqing">GitHub</a> |
  <a href="https://huggingface.co/ahrazzle/Silqing-2.0">Hugging Face (Silqing 2.0)</a> |
  <a href="https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008">SiliQuant Flagships</a> |
  <a href="docs/HF_UPLOAD_CHECKLIST.md">HF Release Checklist</a> |
  <a href="LICENSE">Apache-2.0 License</a>
</p>

# Silqing 2.0 (`Moissanite-Labs/silqing`)

> [!IMPORTANT]
> **Live Silicon Verification & Honest Boundary Disclosure:** All parity, held-out quality, `T = 32,768` arena fit, safety-trap, and compiler/SASS checks below were measured live on an `NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB, sm_86)` + `Intel Core i9-11900H` against [`ahrazzle/Silqing-2.0`](https://huggingface.co/ahrazzle/Silqing-2.0) (`inkling2_formb.slqi`, `12,067,738,528 B`, `0.0 s` repack). Throughput figures below carry `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and are hardware observations on an uncontrolled laptop rather than controlled product claims. Provisional `100 Hz` NVML power/energy telemetry is recorded separately inside [`docs/V2_0_BENCHMARK_RECEIPT.json`](docs/V2_0_BENCHMARK_RECEIPT.json) and the Hugging Face release receipt (no power or energy efficiency claims are made in this repository).

**Silqing 2.0** is the quantized-KV, split-KV-cured, and `AVX-512`/`AVX2`-hardened bare-metal **CUDA `sm_86` + Intel `AVX-512`** inference engine for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`, `26.39B` total / `26.07B` text / `5.35B` active at `K=3`, `24` physical layers with a `12`-layer recurrent loop core `L6..17`, `128` routed experts/layer top-`8`, `head_dim = 128`, `use_value_norm_no_gamma = true`, `0` text `k_bias` tensors).

* **Source Repository:** [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing)
* **Hugging Face Model Release (`Silqing 2.0`):** [`ahrazzle/Silqing-2.0`](https://huggingface.co/ahrazzle/Silqing-2.0) (includes root `config.json` with `trackDownloads: true` and full `SHA256SUMS`, paired in [**`SiliQuant Flagships`**](https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008); supersedes [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing))
* **Upstream Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`)
* **License:** Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE_UPSTREAM_LICENSE.txt`](NOTICE_UPSTREAM_LICENSE.txt))
* **Asymmetric Sensitivity Study:** [`docs/ASYMMETRIC_SENSITIVITY_STUDY.md`](docs/ASYMMETRIC_SENSITIVITY_STUDY.md) — four-arm controlled study (`-30.76%` footprint, Passkey `40/40`, causal `+0.0648` GSM8K NLL vs matched-byte null; 2-bit early layers falsified at `+0.2104` WikiText-2 NLL).
* **Silqing-2.1-Compact Roadmap:** [`docs/SILQING_2_1_COMPACT_ROADMAP.md`](docs/SILQING_2_1_COMPACT_ROADMAP.md) — `3-bit` early layers, protected `v_proj`/`o_proj`/`L18` PKM, tiered `lm_head`/`embed`, `<= 9.5 GB` with falsifiable acceptance gates.
* **Allocation Spec Test:** [`tests/test_asymmetric_allocation_spec.py`](tests/test_asymmetric_allocation_spec.py) — pure-Python exact bit-budget, footprint-bound, and fail-closed negative-control checks for the roadmap.

---

## **Architecture Highlights (V1 -> Silqing 2.0)**

1. **Exact-Pass Full-`128D` `H_8 x Had.16.3` Quantized KV Ring (`silqing_arena.hpp`, `silqing_kernels_sm86.cu`, `silqing_runtime_sm86.cuh`):**
   Applies the exact flat-entry orthogonal transform $R = \frac{1}{\sqrt{128}}(H_8 \otimes I_{16})\,\mathrm{diag}(s)\,(I_8 \otimes \mathrm{Had.16.3})\,\mathrm{diag}(d)$ ($R^T R = I_{128}$, exact $\mathbb{Q}$-verified $\mathrm{crest}^2 = 1/1$) to every key and value vector with symmetric Lloyd–Max centroids calibrated strictly on `wikitext-2-raw-v1/validation`. At `T = 32,768` (`K=3`, `8` full + `40` sliding pass-layers), `3bK/3bV` (`49/16 = 3.0625 bpw`, `784 B/tok/layer`, `256/49 = 5.2245x` vs `BF16`) packs `32K` KV into **`226.62 MiB`** (`237,633,536 B`), and `3bK/2bV` (`41/16 = 2.5625 bpw`, `656 B/tok/layer`, `256/41 = 6.2439x` vs `BF16`) packs `32K` KV into **`189.62 MiB`** (`198,836,224 B`; `681.62 MiB` @ `128K`), executing `pos = 32,767` live inside **`6.122 GiB`** VRAM (`pos = 32,768` rejected, `0 B` dynamic alloc).
2. **`29.9x` `B=2 (pos=0..259)` Split-KV & `W_o` Parity Cure (`1.055e-3 -> 3.529e-05`):**
   Upgrades the `168`-tensor unquantized `BF16` loop-core `W_o` projection (`L6..17`) to a 3-term `BF16` mantissa split (`a_hi + a_mid + a_lo`) paired with `FP64` online-softmax partition merging and exact `dist >= 1024` sliding-window relative-bias zero masking (`pos=0..1030` error **`8.392e-05`**).
3. **Hardened C11 `AVX-512` / `AVX2` Cold-Expert Engine (`silqing_avx512.c`):**
   Integrates `4 x (8x8)` `AVX2` `16x16` `int32` transposition with runtime ISA detection, fail-closed `u <= 128` `VPMADDUBSW` saturation protection (`rc = -2` on `u = 129`) across `AVX2` and `AVX-512BW` split-scale paths (preserving full `[0..255]` `VPDPBUSD` exactness on `AVX-512 VNNI`), and exact `GF(2^61 - 1)` Mersenne Freivalds verification (`64/64` single-entry faults detected, `ASan`/`UBSan` clean).
4. **Zero-Spill `40`-Main / `141`-Shared `sm_86` Kernels & Fail-Closed Hardware Safety (`silqing_engine.hpp`):**
   Every CUDA entry point (`40` main, `141` bench, `141` shared `.so` kernels) compiles with **`<= 48` registers**, **`0 B` stack**, **`0 B` spill**, and **`0` SASS `LDL`/`STL`** instructions, with `0/0` clean SECDED errors, `3/3` SEC heal (`0.0` diff), `3/3` DED safe halt, `1/1` IRIS trap, `3/3` live `step()` runtime traps (`gpu_ded`, `gpu_iris`, `avx_cold_ded`), `0`-ULP `128`-lane tree reduction, `126/126` exact `FP8 E4M3FN`, and `123/123` exact `FP8 E5M2`.

---

## **Verified Benchmarks & Honest Ceilings (`docs/V2_0_BENCHMARK_RECEIPT.json`)**

All metrics below are cryptographically bound by `verify_silqing.py --check` to [`docs/V2_0_BENCHMARK_RECEIPT.json`](docs/V2_0_BENCHMARK_RECEIPT.json).

### **1. Held-Out Quality & Long-Context Retrieval (`K=3`, Disjoint `WT2_val` Calibration)**

| KV Mode Profile | KV Rate (`bpw` / Comp. vs `BF16`) | `WikiText-2` (`T=2048`) NLL / PPL | Delta vs `FP32` KV | Passkey Needle (`N=40`, `L=1024/2048`, `5` Depths) | `GSM8K` (`K=3`) NLL (Delta) | `Countdown` (`K=3`) NLL (Delta) | `ARC-Easy` (`N=64`, `acc_norm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32` Exact KV (Baseline) | `32.0` (`0.50x`) | `2.0759` / `7.971` | `+0.0000` | `100.00%` (`10/10` @ `1K`) | `1.4427` (`+0.0000`) | `2.2252` (`+0.0000`) | `87.50%` (`56/64`) |
| **`H_8 x Had.16.3` `3bK/3bV` (Default)** | **`3.0625`** (`5.2245x`) | **`2.0883` / `8.071`** | **`+0.0124`** (`<= +0.15`) | **`100.00%` (`40/40`)** | `1.4685` (`+0.0258`) | **`2.2261`** (`+0.0009 <= +0.02`) | `84.38%` (`54/64`) |
| **`H_8 x Had.16.3` `3bK/2bV` (Compact)** | **`2.5625`** (`6.2439x`) | **`2.1193` / `8.325`** | **`+0.0434`** (`<= +0.15`) | **`100.00%` (`40/40`)** | `1.5102` (`+0.0675`) | **`2.2444`** (`+0.0191 <= +0.02`) | **`87.50%` (`56/64`)** |

### **2. `FP32` Reference Parity, Safety Traps & `T = 32,768` Arena Fit**

| Verification Check | Measured Result | Target / Bound | Status |
| :--- | :---: | :---: | :--- |
| **`B=1` Logit Parity vs. `FP32` `Inkling2LoopForCausalLM`** | **`1.371e-05`** (`cos = 1.0000000`, `1/1` top-1) | `<= 5.0e-5` | **`PASS`** |
| **`B=2 (pos=0..259)` Split-KV Parity Cure (`b_split_cnt=4`)** | **`3.529e-05`** (`cos_min = 1.0000000`, `29.9x` cut vs `1.055e-3`) | `<= 1.0e-3` | **`PASS`** |
| **`B=1 (pos=0..1030, dist>=1024)` Rel-Bias Mask Parity** | **`8.392e-05`** (`cos = 1.0000000`, `1/1` top-1) | `<= 1.0e-3` | **`PASS`** |
| **`B=16 (pos=0)` & `(pos=0..7)` Logit Parity** | **`2.131e-04`** (`16/16` `100%` top-1) · **`4.864e-05`** (`pos=0..7`) | `<= 1.0e-3` & `100%` | **`PASS`** |
| **Compiler & `sm_86` SASS Zero-Spill Audit** | `40` main / `141` bench / `141` shared, `max_regs=48`, `0 B` stack/spill, `0` `LDL`/`STL` | `<= 48` regs, `0` spill/`LDL`/`STL` | **`PASS`** |
| **GPU SECDED, IRIS, Tree Reduce & Rotated-KV Self-Test** | `0/0` clean, `3/3` SEC (`0.0` diff), `3/3` DED halt, `1/1` IRIS, `3/3` runtime traps, `0`-ULP tree, `H_8 x Had.16.3` GPU rt `5.364e-07`, `FP8` `126/126` & `123/123` | All exact / fail-closed | **`PASS`** |
| **C11 `AVX-512` / `AVX2` Hardening & `ASan`/`UBSan`** | `u=129` guard `rc = -2`, `64/64` `GF(2^61-1)` Freivalds, `16x16` AVX2 transpose exact, `0 B` `ASan`/`UBSan` stderr | Fail-closed & clean | **`PASS`** |
| **`T = 32,768` (`K=3`) Live Arena Fit (`3bK/2bV` / `3bK/3bV`)** | `189.62 MiB` / `226.62 MiB` KV, **`6.122 GiB`** VRAM (`1,584` / `1,571` hot slots), `pos=32767` OK, `pos=32768` rejected, `0 B` dyn alloc, `0` Kirchhoff imbalance | `<= 6.20 GiB`, `0 B` alloc | **`PASS`** |

### **3. Uncontrolled Laptop Throughput & Cache Observations (Matched `t_max_per_b = 64`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`)**

> [!NOTE]
> The throughput numbers below are hardware observations from a single uncontrolled `RTX 3080 Laptop` + `i9-11900H` machine and are **not** controlled efficiency or product claims. Provisional `100 Hz` NVML telemetry (with thermal-variance disclaimer) is archived in [`docs/V2_0_BENCHMARK_RECEIPT.json`](docs/V2_0_BENCHMARK_RECEIPT.json); controlled thermal/power benchmarking is pending.

| Benchmark Regime (`RTX 3080 Laptop` + `i9-11900H`) | Throughput (`tok/s`) | Static VRAM (`GiB`) | Active Hot Slots | `HYST_2` Hit Rate | Chatter Cut (Filtered / 1-Hit LRU) | Prefetch Recall | Cold Stall Ratio | Dyn Alloc (`1K` Steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B=16 K=3` (`had163_3b3b`, `64` steps / `1,024` tok)** | **`134.07`** (**`+11.0%`** vs `FP32` KV) | `6.122` | `1,614` | `93.36%` | `98.42%` / `98.45%` | `91.49%` | `0.6214` | `0 B` |
| `B=16 K=3` (`fp32_kv`, `64` steps / `1,024` tok) | `120.74` | `6.122` | `1,505` | `91.94%` | `98.64%` / `98.66%` | `90.96%` | `0.6419` | `0 B` |
| **`B=1 K=3` (`had163_3b3b`, `1,000` steps)** | `36.47` | `6.122` | `1,614` | `94.40%` | `95.49%` / `96.54%` | `87.79%` | `0.3439` | `0 B` |
| `B=1 K=3` (`fp32_kv`, `1,000` steps) | **`39.34`** | `6.122` | `1,505` | `93.12%` | `96.38%` / `97.18%` | `87.00%` | `0.3566` | `0 B` |
| **`B=1 K=1` (`had163_3b3b`, `300` steps)** | `81.41` | `6.122` | `1,614` | `89.90%` | `87.24%` / `89.95%` | `88.56%` | `0.3341` | `0 B` |

### **4. Honest Ceilings & Trade-Offs**

* **`GSM8K` Delta (`+0.0258` nats):** Under `K=3` (`3bK/3bV`), `GSM8K` NLL measures `1.4685` vs. `1.4427` (`+0.0258`, `0.0058` above the `+0.02` target), while `WikiText-2` (`+0.0124`), `Countdown` (`+0.0009`), and `Passkey Needle` (`100.00%` `40/40`) clear all targets.
* **`B=1` vs. `B=16` Quantized-KV Throughput:** On short `B=1 K=3` serving (`1,000` steps, `t_max_per_b = 64`), quantized-KV rotation/packing overhead yields `36.47 tok/s` (`cold_stall = 0.3439`) vs. `39.34 tok/s` (`cold_stall = 0.3566`) in `FP32`-KV mode; at `B=16 K=3`, quantized KV reaches `134.07 tok/s` (`+11.0%` over `120.74 tok/s` `FP32` KV, freeing `+109` hot slots: `1,614` vs. `1,505`), while remaining below the `155 tok/s` laptop target.

---

## **Getting Started & Reproducible Verification**

All build targets write strictly into `/tmp/silqing_build` so the repository stays free of ELF binaries, weights, and `__pycache__`.

```bash
# 1. Pure-CPU build & 3-mode isolated test parity (no GPU required)
make test-cpu
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error tests/test_silqing_cpu.py

# 2. Reproducible verification script (CPU hygiene + README/receipt binding + negative controls)
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_silqing.py --cpu-selftest
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_silqing.py --check

# 3. Download full Hugging Face release (incl. root config.json & SHA256SUMS)
hf download ahrazzle/Silqing-2.0 --local-dir ./Silqing-2.0
sha256sum -c ./Silqing-2.0/SHA256SUMS

# 4. Compile sm_86 CUDA kernels & verify <= 48 regs, 0 B stack/spill, 0 LDL/STL in SASS (requires CUDA toolkit)
make compile-cuda compile-shared audit-sass
python3 -I -B verify_silqing.py --audit-cuda

# 5. Run live GPU self-test or benchmark against the Hugging Face .slqi bundle
python3 -I -B verify_silqing.py --selftest-gpu
python3 -I -B verify_silqing.py --run-slqi ./Silqing-2.0/inkling2_formb.slqi --batch 1 --tokens 128

# 6. Remove build artifacts in /tmp/silqing_build
make clean
```

---

## **Custom Infrastructure Stack & Public Repositories**

| Stack Layer | Component | Role in Silqing 2.0 | Public Repository |
| :--- | :--- | :--- | :--- |
| **Silqing Engine** | **Silqing** | Bare-metal `sm_86` + `AVX-512`/`AVX2` `Inkling-2-Mini` engine & quantized KV ring | [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing) |
| **Gemma-4 Reference** | **SiliGemma** | Bare-metal `sm_86` Gemma-4 engine & `[16, 11, 4]` toolkit | [`Moissanite-Labs/siligemma`](https://github.com/Moissanite-Labs/siligemma) |
| **Lattice Quantization & ECC** | **SiliQuant** | `[16, 11, 4]` Extended Hamming `A_16` + `Block-H4` / `Had.16.3` quantization | [`Moissanite-Labs/siliquant`](https://github.com/Moissanite-Labs/siliquant) |
| **Bare-Metal Silicon Kernels** | **SiliKernels** | Zero-spill Ampere `sm_86` & Intel `AVX-512`/`AVX2` primitives | [`Moissanite-Labs/silikernels`](https://github.com/Moissanite-Labs/silikernels) |
| **Compiler Provenance** | **HoloEmit** | Cross-repo verified zero-spill kernel-emitter reference (separate repository; Silqing 2.0 itself is verified via `verify_silqing.py`, C11/`ASan`/`UBSan`, and `sm_86` SASS audits, not Lean-certified here) | [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) |
| **Metrology & Telemetry** | **SiliSense** | Pure-stdlib silicon physics metrology & canary telemetry | [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) |
| **Verification Harness** | **Aletheia** | Isolated execution parity, mutation auditing, & safety scanning | [`Foundation-0/aletheia`](https://github.com/Foundation-0/aletheia) |
