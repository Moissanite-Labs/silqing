<p align="center">
  <a href="https://github.com/Moissanite-Labs/silqing">GitHub</a> |
  <a href="https://huggingface.co/ahrazzle/Silqing">Hugging Face</a> |
  <a href="https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008">SiliQuant Flagships</a> |
  <a href="LICENSE">Apache-2.0 License</a>
</p>

# Silqing (`Moissanite-Labs/silqing`)

> [!IMPORTANT]
> **Release Status: V1 Pre-Audit Release — V2 & Independent 2-CLI Audit Pending.**
> All V1 measurements below were collected directly on hardware under locked verification contracts, including honest hardware bandwidth, routing, and recurrent-depth ceilings. A V2 upgrade and full independent multi-architecture 2-CLI audit are queued next.

**Silqing** is a bare-metal Ampere `sm_86` CUDA + Intel `i9` `AVX-512` heterogeneous inference engine for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`), pairing a zero-anchor `.slqi` static VRAM arena with `[16, 11, 4]` Extended Hamming SECDED integrity, canonical `0`-ULP reductions, ultrametric `HYST_2` expert caching, and contractive Riccati–Cayley recurrent loop execution.

* **Source Repository:** [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing)
* **Hugging Face Model Bundle (`.slqi` + Tokenizers):** [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) · [**`SiliQuant Flagships`**](https://huggingface.co/collections/ahrazzle/siliquant-flagships-6b09fd348ec8b911eb469008)
* **Upstream Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`)
* **License:** Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE_UPSTREAM_LICENSE.txt`](NOTICE_UPSTREAM_LICENSE.txt))

---

## **Architecture Overview**

Silqing V1 executes `Inkling-2-Mini` (`24` layers, `L6..L17` recurrent loop, `128` experts per layer with top-`8` routing, `H = 2304`, `MOE_INTER = 1152`) directly in C++20, CUDA `sm_86`, and C11 `AVX-512` with zero PyTorch, `transformers`, or `cuBLAS` runtime dependencies:

* **Zero-Anchor Static Arena & `.slqi` Wire Format (`silqing_arena.hpp`, `silqing_slqi.hpp`):** Pre-allocates all device memory up front (`6.181 GiB` live VRAM, `0 B` dynamic decode allocation across `1,000` steps) while preserving an `FP32` KV cache (`L5/L11/L17/L23` full attention + sliding-window `sconv_k4`) and collapsing the `L6..L17` recurrent loop window in one pass (`0.0` parity drift).
* **Exact `sm_86` Quantized & Tensor-Core Kernels (`silqing_kernels_sm86.cu`, `silqing_runtime_sm86.cuh`, `silqing_engine.hpp`):** Combines `uint4`-vectorized 2-row ILP `dp4a22` GEMVs (`4.5 bpw g=32` and `3.125 bpw g=128` `A_16` Block-`H_4`), dual-split `BF16`-pair `mma.sync.m16n8k16` projections (`wo_ud`), bucketed batched MoE dispatch (`cnt == 1` coalesced `dp4a22`, `cnt in [2..8]` and `[9..16]` Tensor Core gathers), CUDA Graph capture, and `[16, 11, 4]` Extended Hamming SECDED + `IRIS` fault traps. All `37` main / `129` benchmark kernel entries compile with **`<= 48` registers**, **`0 B` stack**, **`0 B` spill**, and **`0` `LDL`/`STL`** SASS instructions.
* **Heterogeneous `i9 AVX-512` Cold Expert Pool (`silqing_avx512.c`):** Persistent 8-core lock-free hybrid spin/condvar `AVX-512` thread pool (`dpbusd22` / `VBMI` / `VPOPCNTDQ`) executing un-prefetched cold experts asynchronously in parallel with GPU hot-expert execution (`0`-ULP match against C++20/CPU reference).
* **Ultrametric `HYST_2` Cache & Lookahead Prefetch (`silqing_arena.hpp`, `silqing_kernels_sm86.cu`):** Maps expert IDs via 7-bit bit-reversal (`monna7`) into `16` dyadic ultrametric balls of `8` experts each, applying hysteresis (`min_ontime=24`, `theta_hi=3.5`, `decay=0.992`, margin `5`, `3.0x` loop weight, `0` Kirchhoff imbalance) and normed-residual router lookahead unioned with previous-pass active experts.
* **Contractive Riccati–Cayley Extrapolation (`silqing_arena.hpp`, `silqing_kernels_sm86.cu`):** Preserves `K <= 3` passes identically (`+0.0000` WikiText-2 drift) while applying rank-`64` subspace-projected Cayley–Woodbury damping (`256 B` constant-memory `8x8` inverse, `1.808%` overhead, `2.384e-7` diff) on passes `p >= 3`.

---

## **Verified V1 Benchmarks & Honest Ceilings**

Measured on an **NVIDIA GeForce RTX 3080 Laptop GPU (`sm_86`, 65–80 W TDP, `340.45 GB/s` D2D)** + **11th Gen Intel Core i9-11900H (8 physical cores, AVX-512, ~`37.19 GB/s` DDR4 stream)** against [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) (`inkling2_formb.slqi`, `12,067,738,528 B`, SHA-256 `87457ec564907865a9a1ec49711c2e3a36d0451eaad814fd36768b44a3a0b1bf`).

### **Precision, Memory, Cache, & Compiler Hygiene**

| Metric | Measured V1 Result | Notes |
| :--- | :---: | :--- |
| **`B=1` Max Logit Error vs FP32 Reference** | **`8.58e-6`** (`8.583e-6`) | `cos = 0.9999999`, `1/1` top-1 match |
| **`B=16` Max Logit Error vs FP32 Reference** | **`5.74e-4`** (`5.739e-4`) | `cos_min = 0.9999999`, `16/16` top-1 match |
| **1-Pass Loop-Window Collapse Diff** | **`0.0`** | Exact match against uncollapsed trace |
| **Live VRAM / 1,000-Step Dynamic Alloc** | **`6.181 GiB` / `0 B`** | `6,636,371,968 B` static footprint |
| **`sm_86` Register & Spill Audit** | **`<= 48` regs / `0 B` spill** | `37` main / `129` bench entries, `0 B` stack, `0` `LDL`/`STL` SASS |
| **SECDED & IRIS Safety Traps** | **`0/0` clean · `3/3` SEC · `3/3` DED · `1/1` IRIS** | `0`-ULP `128`-lane tree reduction (`0` mismatches) |
| **`HYST_2` Cache (`B=1 K=3`, 1,000 steps)** | **`94.79%` hit · `95.20%` chatter cut** | `1,154` swaps vs `24,019` LRU, `0` Kirchhoff imbalance |
| **`HYST_2` Cache (`B=16 K=3`, 64 steps)** | **`93.20%` hit · `99.76%` chatter cut** | `95` swaps vs `38,983` LRU, `90.30%` lookahead recall |
| **Lookahead Prefetch Recall / Cold Stall (`B=1 K=3`)** | **`90.03%` recall / `44.63%` stall** | Cold stall exceeds `35%` target (PCIe/DDR4 ceiling) |

### **Throughput & Energy Efficiency (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)**

| Workload | Throughput | Speedup vs V1 Baseline | Avg Power (`W`) | Energy / Token (`J/tok`) | Efficiency (`tok/J`) | Run Energy (`Wh`) | Peak Temp (`°C`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B=1 K=3` (1,000 steps)** | **`45.66 tok/s`** | `2.14x` (vs `21.39`) | `76.44 W` | `1.6746 J/tok` | `0.5972 tok/J` | `0.465154 Wh` | `75.0 °C` |
| **`B=1 K=1` (300 steps)** | **`95.97 tok/s`** | — | `77.26 W` | `0.8067 J/tok` | `1.2396 tok/J` | `0.067224 Wh` | `75.0 °C` |
| **`B=1` Adaptive (`mean_k=5.0`, 300 steps)** | **`30.11 tok/s`** | — | `76.94 W` | `2.5570 J/tok` | `0.3911 tok/J` | `0.213087 Wh` | `75.0 °C` |
| **`B=16 K=3` (64 steps, 1,024 tok)** | **`151.45 tok/s`** | `3.50x` (vs `43.27`) | `77.41 W` | `0.5115 J/tok` | `1.9551 tok/J` | `0.145488 Wh` | `75.0 °C` |

`B=16 K=3` step breakdown (`125.53 ms/step`): `attn_rtr = 26.34 ms`, `hot_moe = 50.16 ms`, `cold_cpu = 42.91 ms`, `post_mlp = 3.40 ms`, `lm_head = 2.00 ms`.

> [!NOTE]
> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

### **Honest Hardware & Model Ceilings**

* **Memory Bandwidth & Laptop TDP Ceilings:** On the RTX 3080 Laptop (`340.45 GB/s` D2D, 65–80 W TDP) and i9-11900H DDR4 (`~37.19 GB/s` cold stream), `B=1 K=3` clears `45.66 tok/s` (`2.14x`) and `B=16 K=3` hits `151.45 tok/s` (`3.50x`), while `B=1 K=1` (`95.97` vs `100 tok/s`), `B=16 K=3` (`151.45` vs `220 tok/s`), `B=1` Adaptive (`30.11` vs `65 tok/s`), and `B=1` cold stall (`44.63%` vs `<= 35%`) encounter physical PCIe/DDR4/VRAM bandwidth boundaries without slab weight repacking.
* **Recurrent Contraction & Adaptive Halting Ceilings:** `K=3` preserves exact `0.0000` WT2 drift (`2.5467` NLL), and `K=4` (`eta_p3=0.2`, `eta_p4=0.25`, `alpha_cay=0.25`, `0` backprop bytes, `0` bulk experts modified) improves WikiText-2 (`2.6438` vs `2.8860`) and Countdown (`0.9671` vs `1.4903`) with `p3_sr=0.4524`, `p3_cos=0.8983`, and `L17_k4_cos=0.9179`. However, `GSM8K` NLL reaches `1.3903` (above the `1.2832` baseline), `K=5` raises `p3_rho` to `0.7467` (`K=4` alone is `0.3485`), preserved-subspace orthogonal leakage reaches `0.471`, and `0/8` calibration adaptive-halting candidates satisfy both `mean_k <= 2.4` and `drift <= 0.02` simultaneously (held-out `mean_k = 5.000`, `WT2 = 2.7118`, `drift = +0.1651`).

---

## **Getting Started & Reproducible Verification**

All build targets write strictly into `/tmp/silqing_build` so the repository stays free of ELF binaries, weights, and `__pycache__`.

```bash
# 1. Pure-CPU build & 3-mode isolated test parity (no GPU required)
make test-cpu
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B tests/test_silqing_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error tests/test_silqing_cpu.py

# 2. Reproducible verification script (CPU hygiene + receipt audit)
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

---

## **V2 Architectural Roadmap**

Tracked in [Breakthrough Tracker Issue #1](https://github.com/Moissanite-Labs/silqing/issues/1):
1. **`LoopCD-Hidden` & Contractive Loop Trajectory:** Hidden-state loop coordinate stabilization eliminating `K >= 4` GSM8K/subspace drift while keeping `K <= 3` bit-exact.
2. **Outlier / Norm-Gate Adaptive Halting:** Replace entropy-threshold early exit with outlier-aware norm-gate halting to break the `mean_k <= 2.4` vs `drift <= 0.02` Pareto wall.
3. **`ClassLRU` / `cpu_share` + Ultrametric Slabs:** Co-located ultrametric disk/RAM expert slabs with dual `ClassLRU` / `cpu_share` residency to eliminate the `44.63%` `B=1` cold stall bottleneck and overlap DDR4/PCIe transfers.
4. **Small-`M` `dp4a22` / SWAR / `S_TILE=8` Kernels:** Fine-grained small-batch `sm_86` kernels accelerating `cnt = 1..8` expert buckets and dense projections under 65–80 W laptop power envelopes.
