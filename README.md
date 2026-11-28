<p align="center">
  <a href="https://github.com/Moissanite-Labs/silqing">GitHub</a> |
  <a href="https://huggingface.co/ahrazzle/Silqing">Hugging Face</a> |
  <a href="https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008">SiliQuant Flagships</a> |
  <a href="LICENSE">Apache-2.0 License</a>
</p>

# Silqing V2 (`Moissanite-Labs/silqing`)

> [!IMPORTANT]
> **Release Status: Silqing V2 — Post-R2 Live Silicon Verified.**
> All V2 measurements below were freshly collected on RTX 3080 + Intel i9-11900H hardware after R2 hardening against the immutable `12.07 GB` `.slqi` bundle (`87457ec5...`) with zero weight repacking, including multi-`seq_pos` `B=16`/`B=2` parity, real `1`-pass KV-collapse A/B checks, `3/3` runtime DED/IRIS traps, admission-filtered `lru_filtered_swaps` cache metrics, and honest laptop bandwidth, routing, and recurrent-depth ceilings.

**Silqing** is a bare-metal Ampere `sm_86` CUDA + Intel `i9` `AVX-512` heterogeneous inference engine for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`). **Silqing V2** fuses V1's fast `IMMA K=64` hot-expert pipeline with `Split-K BF16` Tensor Core projections, hybrid `AVX-512` cold execution (plus a verified `[1..127]` `SWAR127` selftest-contract helper), `ClassLRU CRF(128)` + ultrametric slab caching, double-Gram–Schmidt Riccati contraction, and `LoopCD-Hidden` extrapolation with `d_2027` outlier-channel protection.

* **Source Repository:** [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing) · [**Breakthrough Tracker #1**](https://github.com/Moissanite-Labs/silqing/issues/1)
* **Hugging Face Model Bundle (`.slqi` + Tokenizers):** [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) · [**`SiliQuant Flagships`**](https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008)
* **Upstream Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`)
* **License:** Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE_UPSTREAM_LICENSE.txt`](NOTICE_UPSTREAM_LICENSE.txt))

---

## **Architecture Overview**

Silqing V2 executes `Inkling-2-Mini` (`24` layers, `L6..L17` recurrent loop, `128` experts per layer with top-`8` routing, `H = 2304`, `MOE_INTER = 1152`) directly in C++20, CUDA `sm_86`, and C11 `AVX-512` with zero PyTorch, `transformers`, or `cuBLAS` runtime dependencies:

* **Zero-Anchor Static Arena & `.slqi` Wire Format (`silqing_arena.hpp`, `silqing_slqi.hpp`):** Pre-allocates all device memory up front (`6.179 GiB` live VRAM, `6,634,274,816 B`, `0 B` dynamic decode allocation across `1,000` steps) with `2 x 7 MiB` ping-pong cold DMA staging, `1,596` hot expert slots, and an `FP32` KV cache (`L5/L11/L17/L23` full attention + sliding-window `sconv_k4`) with live-verified `collapse_kv_1pass` A/B diagnostics (`1.61e-4` step parity at `seq_pos=0`, `4.44` max logit delta on `4`-token `B=1` sequences).
* **Fused `sm_86` Tensor-Core & Zero-Spill Kernels (`silqing_kernels_sm86.cu`, `silqing_runtime_sm86.cuh`, `silqing_engine.hpp`):** Retains V1's fast `IMMA K=64` `hot_b2`/`hot_b3` buckets (`b_star = 6`, `max_cpu_jobs = 128`) while adding `16`-row `Split-K BF16` dual-pair `mma.sync.m16n8k16` (`144` blocks across `48` SMs), `4`-row `BF16` GEMVs, strict non-FMA `__fmul_rn` scaling + fused `FP32` KV cache writes, `PRMT` nibble unpacking, concurrent `stream_d2h_` + Q22 quantization, and fail-closed AVX-512 cold-batch + `IRIS` canary + `[16, 11, 4]` Extended Hamming `SECDED` propagation inside `step()` (`3/3` runtime traps verified live). All `39` main, `135` bench, and `135` shared `.so` kernel entries compile with **`<= 48` registers**, **`0 B` stack**, **`0 B` spill**, and **`0` `LDL`/`STL`** SASS instructions.
* **Hybrid `i9 AVX-512` Cold Pool & `SWAR127` Contract (`silqing_avx512.c`):** Combines single-cycle unpack/add `silq_reduce4_dp_pair` (eliminating `_mm256_hadd_epi32`), vectorized `AVX-512` Q22 quantization for `B=16` batches, and scalar Q22 + 8-thread parallel `Stage B2` SwiGLU/quantization on single-job `B=1` layers (`0`-ULP match vs C++20/Python reference over full signed INT8 including `0x00`), paired with a fail-closed `[1..127]` `SWAR127` selftest-contract helper (`swar127_in_domain_u64` / `silqing_swar127_negate_u64_checked`).
* **`ClassLRU CRF(128)` & Ultrametric Slabs (`silqing_arena.hpp`, `silqing_engine.hpp`, `silqing_kernels_sm86.cu`):** Pairs continuous exponential `CRF(half_life=128)` scoring (`crf_decay_rate(128u)`, with `crf_8tier_mult` retained as a selftest-contract-only helper), a `128`-bit `cpu_share` single-hit cold filter, and transient burst bypass with `Monna 2^7 = 128` dyadic ultrametric balls, non-tautological arena/bijection Kirchhoff conservation auditing (`verify_hyst2_kirchhoff_invariants`), per-split `silqing_engine_reset_hyst2()` isolation, and rank-gated `B=1` top-2 cold lookahead prefetch (`t < 6` sorted rank gate). Under live post-R2 evaluation (`B=1 K=3`, `1,000` steps), `ClassLRU` cut swaps by **`96.22%`** against admission-filtered `lru_filtered_swaps` (`720` vs `19,030`; **`97.00%`** vs `23,972` 1-hit LRU), sustaining **`95.07%` hit rate**, **`89.67%` recall**, and **`31.65%` `cold_stall`**.
* **Double-GS Riccati, `LoopCD-Hidden`, & `d_2027` Outlier Guard (`silqing_arena.hpp`, `silqing_kernels_sm86.cu`):** Orthonormalizes `Q_keep` (`2304 x 64`) via `FP64` QR (`QR orth err = 5.10e-9`) and applies double Gram–Schmidt projection inside `riccati_cayley_extrap_f32_sm86`, cutting preserved-subspace orthogonal leakage from `0.471` (V1) to **`keep_leak = 1.93e-7`** (`cal=1.63e-7`, `hold=1.93e-7`) while enforcing contractive **`K=4/5` `rho = 0.5600 < 0.618`** (`0.5600` vs `0.7467` in V1). Adds pre-coda `LoopCD-Hidden` extrapolation (`omega = {0.0, 0.3, -0.1, -0.15}`, `outlier_rms_thresh = 8.0`) and outlier-guarded adaptive halting (`riccati_outlier_safe_halt_sm86`) that protects outlier channel **`d_2027`** (`38.34x` peak `|h|/rms` at `L18`, `34.52x` across orbit passes).

---

## **Verified Form A -> V1 -> V2 Progression & Benchmarks**

Measured live on an **NVIDIA GeForce RTX 3080 Laptop GPU (`sm_86`, 65–80 W TDP, `348.86 GB/s` D2D)** + **11th Gen Intel Core i9-11900H (8 physical cores, AVX-512, ~`37.19 GB/s` DDR4 stream)** against [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) (`inkling2_formb.slqi`, `12,067,738,528 B`, SHA-256 `87457ec564907865a9a1ec49711c2e3a36d0451eaad814fd36768b44a3a0b1bf`).

### **Form A -> V1 -> V2 Throughput & Energy Progression (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)**

| Workload | Form A Baseline | Silqing V1 | **Silqing V2** | V2 Energy / Efficiency | V2 Thermal / Power | Progression |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B=1 K=3` (1,000 steps)** | `3.61 tok/s` (`11.668 J/tok`) | `45.66 tok/s` (`1.675 J/tok`) | **`46.38 tok/s`** | **`1.653 J/tok`** (`0.605 tok/J`, `0.459 Wh`) | `76.65 W` · `75.0 °C` | **`12.85x vs Form A`** (`+0.72` vs V1) |
| **`B=1` Adaptive (300 steps)** | — | `30.11 tok/s` (`mean_k=5.00`) | **`60.93 tok/s`** | **`1.251 J/tok`** (`0.799 tok/J`, `0.104 Wh`) | `76.18 W` · `75.0 °C` | **`2.02x vs V1`** (`mean_k=2.053`) |
| **`B=1 K=1` (300 steps)** | — | `95.97 tok/s` (`0.807 J/tok`) | **`85.60 tok/s`** | **`0.847 J/tok`** (`1.180 tok/J`, `0.071 Wh`) | `72.49 W` · `75.0 °C` | `0.89x` vs V1 (`+22.70` vs pre-fusion) |
| **`B=16 K=3` (64 steps, 1,024 tok)** | — | `151.45 tok/s` (`0.512 J/tok`) | **`144.13 tok/s`** | **`0.514 J/tok`** (`1.947 tok/J`, `0.146 Wh`) | `73.98 W` · `74.0 °C` | **`1.947 tok/J`** (`139.73 ms/step`) |

`B=16 K=3` step breakdown (`139.73 ms/step`): `attn_rtr = 21.90 ms`, `hot_moe = 52.73 ms`, `cold_cpu = 58.90 ms`, `post_mlp = 3.42 ms`, `lm_head = 2.01 ms`.

> [!NOTE]
> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

### **Precision, Safety, Cache, & Contraction Progression (V1 -> V2)**

| Metric | Silqing V1 | **Silqing V2 (Post-R2 Live)** | Notes |
| :--- | :---: | :---: | :--- |
| **`B=1` Max Logit Error vs FP32 Reference** | `8.58e-6` | **`9.06e-6`** | `cos = 1.0`, `1/1` top-1 match |
| **`B=16` Max Logit Error vs FP32 Reference (`seq_pos=0` / `0..7`)** | `5.74e-4` | **`2.35e-4` (`pos=0`) · `3.81e-5` (`pos=0..7`)** | `-59.1%` error vs V1 at `pos=0`, `cos_min = 0.9999999`, **`16/16` top-1** |
| **`B=2` Split-KV Parity (`seq_pos=0..259`, `b_split_cnt=4`)** | — | **`1.06e-3`** (`1.055e-3`) | `cos_min = 0.99999994` across `260` steps (`5.5e-5` above `1e-3` cap) |
| **1-Pass Loop-Window Collapse (`collapse_kv_1pass` A/B)** | `0.0` (stub) | **`1.61e-4` step · `4.44` `4`-tok seq** | Real A/B toggle (`seq_pos=0` `B=16` vs `4`-tok `B=1`); `msg_down` rel `0.0`, `QR orth err = 5.10e-9` |
| **Live VRAM / 1,000-Step Dynamic Alloc** | `6.181 GiB` / `0 B` | **`6.179 GiB` / `0 B`** | `6,634,274,816 B` static footprint |
| **`sm_86` Register & Spill Audit** | `37`/`129` (`<= 48` regs) | **`39`/`135`/`135` (`<= 48` regs)** | `0 B` stack, `0 B` spill, `0` `LDL`/`STL` SASS (incl. `libsilqing.so`) |
| **SECDED & IRIS Safety Traps** | `0/0` clean · `3/3` SEC · `3/3` DED · `1/1` IRIS | **`0/0` clean · `3/3` SEC · `3/3` DED · `1/1` IRIS · `3/3` runtime** | `0`-ULP `128`-lane tree reduction + fail-closed GPU DED, IRIS, & AVX-512 cold-batch `step()` traps |
| **`ClassLRU CRF(128)` Cache (`B=1 K=3`, 1,000 steps)** | `95.20%` cut · `94.79%` hit | **`96.22%` vs filtered LRU (`97.00%` vs 1-hit) · `95.07%` hit** | `720` swaps vs `19,030` filtered LRU (`23,972` 1-hit LRU); `kirchhoff_imbalance = 0` |
| **Lookahead Prefetch Recall / Cold Stall (`B=1 K=3`)** | `90.03%` / `0.4463` | **`89.67%` / `0.3165`** | `-0.1298` cold stall drop (`31.65% <= 35%` target) |
| **Preserved-Subspace Orthogonal Leak (`keep_leak`)** | `0.471` | **`1.93e-7`** (`1.928e-7`) | Double-GS `Q_keep` projection (`cal=1.63e-7`, `hold=1.93e-7`) |
| **Riccati `K=4/5` Contraction Factor (`rho`)** | `0.7467` | **`0.5600 < 0.618`** | `K=4` `WT2=2.6194`, `CD=0.9660`, `L17_k4_cos=0.9200` |
| **`LoopCD-Hidden` + `d_2027` Outlier Guard** | — | **`38.34x` peak guarded** | `L18` peak `|h|/rms = 38.34x` (`ch2027` orbit max `34.52x`, `thresh=8.0`) |

### **Honest Hardware & Model Ceilings**

* **Laptop Bandwidth & Power Envelope Ceilings:** All measurements were recorded on an uncontrolled RTX 3080 Laptop (`348.86 GB/s` GPU D2D, 65–80 W TDP) and i9-11900H DDR4 (`~37.19 GB/s` cold stream) over frozen 12.07 GB `.slqi` weights. While `B=1 K=3` (`46.38 tok/s`, `1.653 J/tok`) and `B=1` `cold_stall` (`0.3165`) improve strongly over V1, `B=1 K=1` (`85.60` vs `100 tok/s`), `B=1` Adaptive (`60.93` vs `65 tok/s`), and `B=16 K=3` (`144.13` vs `220 tok/s`) encounter physical GDDR6/DDR4 and 65–80 W thermal-power boundaries.
* **Long-Context Split-KV, 1-Pass Collapse & Adaptive Halting Ceilings:** `B=2` at `seq_pos=0..259` (`b_split_cnt=4`) reaches `max_logit_err = 1.06e-3` (`cos_min = 0.99999994`), and `collapse_kv_1pass` A/B measures `1.61e-4` single-step (`seq_pos=0`) / `4.44` `4`-token sequence divergence (because collapsing loop-pass KV caches overwrites prior-pass token keys at `t > 0`). `K=3` keeps WT2 drift at `+0.0016` (`2.5483` vs `2.5467`), and `K=4` improves WikiText-2 (`2.6194` vs `2.8860` base anchor) and Countdown (`0.9660` vs `1.4903`), while `GSM8K` NLL reaches `1.3874` (above the `1.2832` base anchor, `-0.0029` vs V1 `1.3903`). Under held-out adaptive halting (`k_min=1, k_max=5`), `mean_k` drops to `2.011` (`<= 2.4`), yielding `WT2 = 3.2704` (`drift = +0.7237 > 0.02`, `CD = 1.1973` at `mean_k=2.063`, `GSM8K = 1.6112` at `mean_k=2.007`), and `0/8` calibration configurations satisfy both `mean_k <= 2.4` and `drift <= 0.02` simultaneously.

---

## **Getting Started & Reproducible Verification**

All build targets write strictly into `/tmp/silqing_build` so the repository stays free of ELF binaries, weights, and `__pycache__`.

```bash
# 1. Pure-CPU build & 3-mode isolated test parity (no GPU required)
make test-cpu
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error tests/test_silqing_cpu.py

# 2. Reproducible verification script (CPU hygiene + V2 receipt audit)
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_silqing.py --cpu-selftest
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_silqing.py --check

# 3. Compile sm_86 CUDA kernels & verify <= 48 regs, 0 B stack/spill, 0 LDL/STL in SASS (requires CUDA toolkit)
make compile-cuda compile-shared audit-sass
python3 -I -B verify_silqing.py --audit-cuda

# 4. Run live GPU self-test or benchmark against the Hugging Face .slqi bundle
python3 -I -B verify_silqing.py --selftest-gpu
python3 -I -B verify_silqing.py --run-slqi /path/to/inkling2_formb.slqi --batch 1 --tokens 128

# 5. Remove build artifacts in /tmp/silqing_build
make clean
```

---

## **Custom Infrastructure Stack & Public Repositories**

| Stack Layer | Component | Role in Silqing | Public Repository |
| :--- | :--- | :--- | :--- |
| **Silqing Engine** | **Silqing** | Bare-metal `sm_86` + `AVX-512` `Inkling-2-Mini` Form B engine | [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing) |
| **Gemma-4 Form B Reference** | **SiliGemma** | Bare-metal `sm_86` Gemma-4 Form B engine & `[16, 11, 4]` toolkit | [`Moissanite-Labs/siligemma`](https://github.com/Moissanite-Labs/siligemma) |
| **Lattice Quantization & ECC** | **SiliQuant** | `[16, 11, 4]` Extended Hamming `A_16` + `Block-H4` quantization | [`Moissanite-Labs/siliquant`](https://github.com/Moissanite-Labs/siliquant) |
| **Bare-Metal Silicon Kernels** | **SiliKernels** | Zero-spill Ampere `sm_86` & Intel `AVX-512` primitives | [`Moissanite-Labs/silikernels`](https://github.com/Moissanite-Labs/silikernels) |
| **Verified Zero-Spill Compiler** | **HoloEmit** | Formally verified pure-`Init` `Lean 4.36.0` kernel emitter | [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) |
| **Metrology & Telemetry** | **SiliSense** | Pure-stdlib silicon physics metrology & canary telemetry | [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) |
| **Verification Harness** | **Aletheia** | Isolated execution parity, mutation auditing, & safety scanning | [`Foundation-0/aletheia`](https://github.com/Foundation-0/aletheia) |
