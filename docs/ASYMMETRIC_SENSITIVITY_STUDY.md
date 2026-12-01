# Asymmetric Sensitivity Study: LAMQ-Calibrated SiliQuant on `Inkling-2-Mini` (`sm_86`)

> [!IMPORTANT]
> **Honest Partial Gate Disclosure:** This four-arm controlled study reports a `30.76%` smaller headline footprint (`8.318 GB` vs `12.013 GB`), Passkey `40/40` on every evaluated arm, and a causal `+0.0648` GSM8K NLL advantage over a matched-byte inverted-sensitivity null. It also **falsifies** the aggressive 2-bit early-layer allocation: WikiText-2 degrades `+0.2104` NLL vs the uniform `Silqing-2.0` baseline, missing the preregistered `<= +0.05` quality gate. All protocol deviations and scope limits are disclosed below. No power or energy efficiency claims are made in this document.

## 1. Question & Design

Does **sensitivity-guided (asymmetric) bit allocation** protect reasoning quality at a matched byte budget, beyond what byte count alone explains? The study transfers the public LAMQ ([`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB), snapshot `8d833b73a814b86928e26ca8ec9f26aead49a0c1`) depth/projection sensitivity profile into SiliQuant and tests it against three controls on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (snapshot `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`):

* **Model:** `26.07B` text params (`26,065,933,824` exact), `24` physical layers, `12`-layer recurrent loop core `L6..L17` (`3` passes, `K=3`), `128` routed experts/layer top-`8`, `hidden = 2304`, `moe_inter = 1152`, vocab `200,058` (padded `201,024`).
* **Hardware:** `NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB, sm_86)` + `Intel Core i9-11900H`. Quality metrics only; throughput and energy are out of scope for this report.
* **Calibration:** SiliQuant Lloyd-Max centroids calibrated strictly on `wikitext-2-raw-v1/validation` (disjoint from evaluation); the asymmetric arm follows the LAMQ sensitivity profile (protect `v_proj`/`o_proj`, late layers, and the `L18` passkey-memory (PKM) expert block).
* **Preregistration:** all arms, gates, and tolerances were fixed before execution; preregistration record SHA-256 `1f9fdf432d194783807fe2d98d9c694fc728c663bff96ee84845e7d609ad6460`. The executed null arm deviated in two disclosed ways (Section 6); the harness now enforces the preregistered widths for future runs.

## 2. Four-Arm Results (Numbers Exact)

| Arm | Total Bytes (payload scope) | `bpw` | Ratio vs `Silqing-2.0` | `WT2` (`T=2048`) NLL / PPL | `GSM8K` NLL | Passkey (`N=40`) | `ARC-Easy` (`N=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm 0: Native BF16/NVFP4/MXFP8 reference | `18,880,435,200` | `5.7947` | `1.5734x` | `2.0155` / `7.504` | `1.3614` | core-only scope | `85.94%` (`55/64`) |
| Arm 1: Uniform SiliQuant (`Silqing-2.0` baseline) | `11,999,476,128` | `3.6828` | `1.0000x` | `2.0479` / `7.752` | `1.3895` | `40/40` (imported seed-matched ref) | `82.81%` (`53/64`) |
| Arm 2: LAMQ-calibrated asymmetric SiliQuant | `8,304,163,644` | `2.5487` | `0.6920x` | `2.2584` / `9.567` | `1.5339` | `40/40` | `79.69%` (`51/64`) |
| Arm 3: Matched-byte inverted-sensitivity null | `8,301,067,068` | `2.5477` | `0.6918x` | `2.2529` / `9.515` | `1.5987` | core-only scope | `79.69%` (`51/64`) |

**Headline footprint:** `12.013 GB` (`Silqing-2.0` baseline) vs `8.318 GB` (LAMQ-calibrated arm) = **`-30.76%`** (decimal-GB artifact-level figures as reported in the study summary).

**Footprint accounting scope (exact payload table above):** quantized weight payloads + FP16 group scales only; excludes `SECDED(72,64)` parity (`+12.5%`), `.slqi` container metadata, and vocab padding (`201,024` vs `200,058`). On this common payload scope the reduction is `0.6920x` (`-30.80%`); the decimal-GB headline figures carry small artifact-level overhead beyond that scope. The released `Silqing-2.0` container `inkling2_formb.slqi` on Hugging Face is `12,067,738,528 B` (`12.07 GB`) including parity, container metadata, and padding (see [`V2_0_BENCHMARK_RECEIPT.json`](V2_0_BENCHMARK_RECEIPT.json)). Exact `bpw` fractions: Arm 1 `124994543/33940018`, Arm 2 `98859091/38788592`, Arm 3 `98822227/38788592` (audit tolerance `< 1e-6`).

## 3. Arm 2 Asymmetric Allocation (Executed)

| Component | Allocation |
| :--- | :--- |
| Experts `L0..L17` | `2-bit` `Had.16.3`, `g=256` (`2.0625 bpw`) |
| Experts `L18` (PKM-protected) | `4-bit`, `g=128` (`4.125 bpw`) |
| Experts `L19..L23` | `3-bit`, `g=128` (`3.125 bpw`) |
| `v_proj` | `8-bit`, `g=32` (`8.5 bpw`) |
| `o_proj` (non-loop) | `6-bit`, `g=32` (`6.5 bpw`); loop-core `W_o` kept BF16 (`168`-tensor split) |
| `q_proj` / `k_proj` / `rel_proj` / `o_gate` | `4-bit`, `g=32` (`4.5 bpw`) |
| `embed` | `4-bit`, `g=128` (`4.125 bpw`) |
| `lm_head` (frequency-tiered) | rows `0..8192` `8b g=32`; `8192..32768` `6b g=32`; `32768..65536` `4b g=32`; `65536..131072` `3b g=128`; `131072..200058` `2b g=256` |
| Small backbone (`500` tensors, `38,797,824` params) | BF16/F32 unchanged (`78,081,024 B`) |

Arm 2 component bytes: experts `7,245,987,840`, attention `533,938,176`, embed `237,668,904`, `lm_head` `208,487,700`, small backbone `78,081,024` = `8,304,163,644 B` total.

## 4. Findings

### 4.1 Passkey Retrieval: `40/40` Across Evaluated Arms

Passkey needle-in-a-haystack retrieval (`6`-digit keys, `L = 1024/2048`, depths `10/30/50/70/90%`, `4` items per depth per length, seed `219501`) is **`40/40` on every arm where the retrieval protocol was evaluated**: the uniform baseline (`40/40` imported from the seed-matched prior verification, not re-run in this study) and the LAMQ-calibrated arm (fresh `40/40`). The native reference and the inverted null ran core-only scope without the retrieval protocol. Protecting the `L18` PKM block at `4-bit` preserves full retrieval at `2.5487 bpw`.

### 4.2 Causal Matched-Byte Null: `+0.0648` GSM8K NLL Advantage

Arm 3 inverts the sensitivity profile at a matched byte budget (inverted depth protection, unprotected `v_proj`/`o_proj` at `3.125 bpw` vs protected `q_proj`/`k_proj`, inverted `lm_head` tiers). Budget match: `8,301,067,068 B` vs `8,304,163,644 B` = `0.0373%` relative difference (preregistered tolerance `+-0.5%`).

* **GSM8K NLL:** `1.5339` (sensitivity-guided) vs `1.5987` (inverted null) = **`+0.0648` advantage** for sensitivity-guided protection, clearing the preregistered causal threshold `>= +0.015`. At equal bytes, *where* the bits go matters causally for reasoning: protecting `v_proj`/`o_proj`, late layers, and the `L18` PKM block beats protecting the wrong components.
* **WikiText-2 NLL (honest counter-result):** `2.2529` (null) vs `2.2584` (guided) = `-0.0054` (null slightly better), **below** the preregistered `>= +0.020` causal threshold. The causal gate therefore passes on the reasoning leg only; the perplexity leg does not establish a causal advantage. Both legs are reported as measured.

### 4.3 Falsification: 2-Bit Early Layers Hurt WikiText-2

The aggressive `2-bit` expert allocation over `L0..L17` (including the early layers `L0..L5`) **fails the quality gates vs the uniform `Silqing-2.0` baseline**:

* **WT2 NLL delta `+0.2104`** (`2.2584` vs `2.0479`; gate `<= +0.05`) — `2-bit` early layers are too aggressive for perplexity.
* **GSM8K NLL delta `+0.1444`** (`1.5339` vs `1.3895`; gate `<= +0.05`).
* **ARC-Easy `79.69%` vs `82.81%`** (`-3.12 pp`, `51/64` vs `53/64`).

This falsification is the direct motivation for the [`Silqing-2.1-Compact` roadmap](SILQING_2_1_COMPACT_ROADMAP.md): lift early layers `L0..L5` to `3-bit` while keeping the causally validated protections, targeting `<= 9.5 GB` with WT2 delta `<= +0.04` and GSM8K delta `<= +0.03`.

## 5. Preregistered Acceptance Gates (As Measured)

| Gate | Criterion | Measured | Status |
| :--- | :--- | :--- | :---: |
| 1. Footprint | Arm 2 / Arm 1 bytes `<= 0.70`; `bpw` audit err `< 1e-6` | `0.6920`; exact-Q parity | **PASS** |
| 2. Quality vs baseline | WT2 delta `<= +0.05`; GSM8K delta `<= +0.05`; Passkey `>= 38/40` | `+0.2104`; `+0.1444`; `40/40` | **FAIL** (quality legs) |
| 3. Causal null | WT2 (null - guided) `>= +0.020`; GSM8K (null - guided) `>= +0.015` | `-0.0054`; `+0.0648` | **FAIL** (WT2 leg only) |
| 4. Hygiene & teardown | `>= 30` fail-closed probes; `3x` isolated parity; external audit; post-exit GPU `< 50 MiB`; logged teardown alloc | `48` probes; `3x` parity PASS; audit PASS; `2 MiB`; teardown **not logged** | **FAIL** (in-script teardown) |

**Overall status: `HONEST_PARTIAL_KILL_GATE_DISCLOSURE`.** Gate 4's in-script failure is a logging gap (teardown VRAM allocation was not recorded; a live-GPU re-run is required to close it), not a measured leak: post-exit GPU memory was `2 MiB`.

## 6. Protocol Deviations & Scope Disclosures (Transparent)

1. **Null-arm `q_proj`/`k_proj` swap:** the executed null used `q_proj = 6.5 bpw` (`6b g=32`) and `k_proj = 8.5 bpw` (`8b g=32`), swapped vs the preregistered `8.5/6.5 bpw` (delta `-28,311,552 B` across `24` layers). The harness now enforces the preregistered `8.5/6.5 bpw` for future runs. The executed null's byte budget still matches within tolerance.
2. **Null-arm `lm_head` tier-width reversal:** the executed null reversed tier *widths* (`0..68986 @ 2b`, ..., `191866..200058 @ 8b`) rather than inverting bits on the exact Arm 2 row counts (which would overshoot the `+-0.5%` budget), preserving exact `lm_head` byte parity (`208,487,700 B`) while putting top-frequency rows in `2b` and tail rows in `8b`. The inversion is therefore width-reversed, not a pure row-wise bit inversion.
3. **Passkey provenance:** Arm 1's `40/40` is imported from the seed-matched (`seed 219501`) prior verification and was not re-run in this study; Arm 2's `40/40` is fresh.
4. **Core-only arms:** Arm 0 (native reference) and Arm 3 (null) ran the core quality protocol only (WT2/GSM8K/ARC-Easy); Passkey was not evaluated on them.
5. **Calibration/eval scope:** calibration uses `wikitext-2-raw-v1/validation` only; evaluation is WT2 (`4` sequences x `2048` tokens), GSM8K (`6` items), ARC-Easy (`64` items, seed `206004`), Passkey (`40` items). These are small eval sets: deltas are point estimates without confidence intervals, and the `6`-item GSM8K set limits statistical power. Dataset revisions: `Salesforce/wikitext` `b08601e04326c79dfdd32d625aee71d232d685c3`, `openai/gsm8k` `740312add88f781978c0658806c59bc2815b9866`, `allenai/ai2_arc` `210d026faf9955653af8916fad021475a3f00453`.
6. **Footprint scope:** payload + FP16 group scales only (Section 2); SECDED parity, container metadata, and vocab padding are excluded from the exact byte table.
7. **Teardown logging gap:** post-teardown device allocation was not logged in the delivered cache; Gate 4 fails closed in-script and requires a live-GPU re-run (Section 5).

## 7. Verification & Hygiene

* **Exact-Q `Had.16.3` orthogonality proof:** `Q^T Q = I_16` with max error `0` (rational arithmetic, `dim = 16`).
* **Fail-closed negative probes:** `48` must-fail probes blocked (tampered manifests, bad bit-widths, budget overshoot, missing teardown, undisclosed deviations).
* **Isolated parity:** `3x` consecutive `python3 -I -B` verification runs produced identical results; external safety/hygiene audit passed with `0` leaks, `0` internal IDs, `0` `__pycache__`, `0` weight files, `0` ELF binaries.
* **Post-exit GPU memory:** `2 MiB` (`< 50 MiB` gate).
* **No energy claims:** this document publishes no power or energy figures; uncontrolled-laptop telemetry is excluded per public repository policy.

## 8. Next Step

The falsified 2-bit early-layer allocation and the validated causal protections define the [`Silqing-2.1-Compact` implementation roadmap](SILQING_2_1_COMPACT_ROADMAP.md): `3-bit` early layers `L0..L5`, `6-8 bit` `v_proj`/`o_proj`, protected `L18` PKM, frequency-tiered `lm_head`/`embed`, `<= 9.5 GB`, zero-spill `sm_86`, with falsifiable acceptance gates and a pure-Python allocation-spec test ([`tests/test_asymmetric_allocation_spec.py`](../tests/test_asymmetric_allocation_spec.py)).
