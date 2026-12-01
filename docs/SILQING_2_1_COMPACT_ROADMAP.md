# Silqing-2.1-Compact: Implementation Roadmap

> [!IMPORTANT]
> This is a **falsifiable engineering plan**, not a result. It converts the findings of the [asymmetric sensitivity study](ASYMMETRIC_SENSITIVITY_STUDY.md) into an exact bit-allocation specification, a byte budget, an integration plan for the existing engine, and pre-registered acceptance gates. If any gate in Section 5 fails, the configuration does not ship under the `Silqing-2.1-Compact` name and the negative result is published instead. No power or energy efficiency claims are made in this document.

## 1. Motivation (Measured, Not Assumed)

The four-arm controlled study in [`ASYMMETRIC_SENSITIVITY_STUDY.md`](ASYMMETRIC_SENSITIVITY_STUDY.md) established three facts this plan is built on:

1. **Sensitivity-guided placement is causal for reasoning.** At a matched byte budget (`0.0373%` relative difference), protecting `v_proj`/`o_proj`, late layers, and the `L18` passkey-memory (PKM) block beat an inverted-sensitivity null on GSM8K NLL by `+0.0648` (`1.5339` vs `1.5987`), clearing the pre-registered `>= +0.015` threshold.
2. **2-bit early layers are falsified.** Allocating `2-bit` experts over `L0..L17` degraded WikiText-2 by `+0.2104` NLL (`2.2584` vs `2.0479` uniform baseline; gate `<= +0.05`) and GSM8K by `+0.1444` NLL. The study arm reached only `8,304,163,644 B` (`2.5487 bpw`) by spending too little exactly where perplexity is most sensitive.
3. **Retrieval survives aggressive compression when `L18` is protected.** Passkey scored `40/40` on the asymmetric arm at `2.5487 bpw` with the `L18` PKM block held at `4-bit`.

`Silqing-2.1-Compact` therefore keeps every causally validated protection, repairs the one falsified choice (early layers), and spends the recovered bytes against a hard `<= 9.5 GB` ceiling.

## 2. Layer-Wise Bit-Allocation Specification (Normative)

Model geometry (from [`silqing_arena.hpp`](../silqing_arena.hpp)): `24` layers, recurrent loop core `L6..L17` (`K=3`), `128` routed experts/layer top-`8`, `hidden = 2304`, `moe_inter = 1152`, `Q_DIM = 3072`, `KV_DIM = 1024`, `REL_DIM = 384`, vocab `200,058`, `26,065,933,824` text parameters. Effective rate for a quantized tensor is `bpw = bits + 16 / group` (one FP16 scale per group); bytes are `params * bpw / 8`, required to be exact integers.

### 2.1 Experts (`7,962,624` params/expert, `1,019,215,872` params/layer)

| Layers | Bits / Group | `bpw` | Bytes/layer | Layers total |
| :--- | :--- | :---: | :---: | :---: |
| `L0..L5` (early, repaired) | `3-bit`, `g=128` | `25/8` | `398,131,200` | `2,388,787,200` |
| `L6..L17` (loop core) | `2-bit`, `g=256` | `33/16` | `262,766,592` | `3,153,199,104` |
| `L18` (PKM, protected) | `4-bit`, `g=128` | `33/8` | `525,533,184` | `525,533,184` |
| `L19..L23` (late) | `3-bit`, `g=128` | `25/8` | `398,131,200` | `1,990,656,000` |

Expert subtotal: **`8,058,175,488 B`**. The single change vs the falsified study arm is `L0..L5`: `2-bit g=256` -> `3-bit g=128`, costing `+135,364,608 B/layer` (`+812,187,648 B` total). This is the direct, single-variable cure for the 2-bit WikiText-2 wall.

### 2.2 Attention Projections (per layer, `24` layers)

| Projection | Shape (params) | Bits / Group | `bpw` |
| :--- | :--- | :--- | :---: |
| `v_proj` (`WV_DV`) | `1024 x 2304` (`2,359,296`) | `8-bit`, `g=32` | `17/2` |
| `o_proj` (`WO_UD`), non-loop `L0..L5`, `L18..L23` | `2304 x 3072` (`7,077,888`) | `6-bit`, `g=32` | `13/2` |
| `o_proj` (`WO_UD`), loop core `L6..L17` | `2304 x 3072` (`7,077,888`) | BF16, unquantized | `16` |
| `q_proj` (`WQ_DU`), `o_gate` (`GATE_ATTN`) | `3072 x 2304` (`7,077,888` each) | `4-bit`, `g=32` | `9/2` |
| `k_proj` (`WK_DV`) | `1024 x 2304` (`2,359,296`) | `4-bit`, `g=32` | `9/2` |
| `rel_proj` (`WR_DU`) | `384 x 2304` (`884,736`) | `4-bit`, `g=32` | `9/2` |

Attention subtotal: `18,044,928 B` per non-loop layer, `26,449,920 B` per loop layer, **`533,938,176 B`** total (identical to the validated study arm; the loop-core `W_o` BF16 retention preserves the split-KV parity cure).

### 2.3 Embedding and `lm_head` (frequency-tiered, shared tiers)

Both matrices (`200,058 x 2304 = 460,933,632` params each) use the identical five frequency tiers, so a token row receives the same width in `embed` and `lm_head`:

| Rows | Width | Bits / Group | `bpw` | Bytes (per matrix) |
| :--- | ---: | :--- | :---: | :---: |
| `0..8192` | `8,192` | `8-bit`, `g=32` | `17/2` | `20,054,016` |
| `8192..32768` | `24,576` | `6-bit`, `g=32` | `13/2` | `46,006,272` |
| `32768..65536` | `32,768` | `4-bit`, `g=32` | `9/2` | `42,467,328` |
| `65536..131072` | `65,536` | `3-bit`, `g=128` | `25/8` | `58,982,400` |
| `131072..200058` | `68,986` | `2-bit`, `g=256` | `33/16` | `40,977,684` |

Per-matrix subtotal: **`208,487,700 B`**; combined `embed` + `lm_head`: **`416,975,400 B`**. Tier bits are non-increasing in row index (highest-frequency rows widest). For `lm_head` these tiers are exactly the study-validated ones; applying them to `embed` is the one new, explicitly gated hypothesis in this plan (pre-registered fallback in Section 4).

### 2.4 Small Backbone

`500` small tensors (`38,797,824` params) stay BF16/F32 unchanged: **`78,081,024 B`** on the study accounting scope. Implementation must first reconcile this against the `SMALL_BACKBONE_EXACT_BYTES` constant (`78,076,416 B`) already in [`silqing_arena.hpp`](../silqing_arena.hpp); until reconciled, budgeting uses the larger value.

## 3. Footprint Budget

Accounting scope is identical to the study: quantized weight payloads + FP16 group scales, excluding `SECDED(72,64)` parity, container metadata, and vocab padding. All figures are exact integers, machine-checked by [`tests/test_asymmetric_allocation_spec.py`](../tests/test_asymmetric_allocation_spec.py).

| Component | Bytes |
| :--- | ---: |
| Experts (Section 2.1) | `8,058,175,488` |
| Attention (Section 2.2) | `533,938,176` |
| `embed` + `lm_head` (Section 2.3) | `416,975,400` |
| Small backbone (Section 2.4) | `78,081,024` |
| **Total** | **`9,087,170,088 B` (`9.087 GB`, `378632087/135760072 = 2.7890 bpw`)** |

The total is `412,829,912 B` under the `9,500,000,000 B` ceiling and `0.7573x` the uniform baseline payload (`11,999,476,128 B`). Two scope rules are normative:

* The `<= 9.5 GB` gate applies to this payload scope. The full on-disk container byte count (parity, metadata, padding included) must additionally be computed exactly by the packer, frozen in the build record **before** any quality evaluation, and reported alongside the payload figure; silently changing scope between budgeting and reporting fails the release.
* Runtime residency is **not** full-model residency on an `8 GiB` card: the existing hot/cold expert arena keeps pinned hot slots in VRAM (static cap `MAX_TOTAL_VRAM_CAP_BYTES = 6.200 GiB`) and cold experts in host RAM on the AVX-512 path. The `<= 9.5 GB` payload keeps the cold bank and total working set inside `8-12 GB sm_86` laptop configurations without exceeding the arena VRAM cap; the arena validator must re-derive hot-slot counts for the new per-layer expert sizes and reject any layout over cap.

## 4. Pre-Registered Fallback Ladder (Single-Variable Steps)

If the primary specification fails a quality gate, exactly one variable changes per retry, in this order, with the full gate suite re-run each time. No other tuning is permitted between retries.

1. **Embed fallback:** `embed` reverts to flat `4-bit g=128` (`237,668,904 B`). New total `9,116,351,292 B` (`2.7979 bpw`), still `383,648,708 B` under the ceiling.
2. **Loop-entry fallback:** `L6..L8` experts join the early tier at `3-bit g=128` (`+406,093,824 B`). Combined with fallback 1 the total is `9,522,445,116 B`, which **exceeds** the ceiling; this step is therefore only admissible together with a compensating, separately justified reduction, and otherwise terminates the ladder as a published negative result.

## 5. Falsifiable Acceptance Gates

All quality gates use the study protocol unchanged (same calibration split `wikitext-2-raw-v1/validation`, same eval sets, sizes, and seeds) against the uniform `Silqing-2.0` baseline values (WikiText-2 NLL `2.0479`, GSM8K NLL `1.3895`). Every gate must pass; there is no partial-pass release.

| Gate | Criterion (exact) | Fails if |
| :--- | :--- | :--- |
| F1. Footprint | Payload total `== 9,087,170,088 B` and `<= 9,500,000,000 B`; spec test green in all 3 interpreter modes | Any byte mismatch or scope change |
| F2. WikiText-2 | NLL delta vs baseline `<= +0.04` (NLL `<= 2.0879`) | Delta `> +0.04` |
| F3. GSM8K | NLL delta vs baseline `<= +0.03` (NLL `<= 1.4195`) | Delta `> +0.03` |
| F4. Passkey | `40/40`, freshly run on the packed artifact (no imported results) | Any miss, or imported provenance |
| F5. Dequant parity | Bit-exact dequantization vs the CPU reference dequantizer: `0` differing elements over every tensor, CPU and CUDA paths | Any differing element |
| F6. Causal null | Matched-byte inverted-sensitivity null (budget match within `+-0.5%`, pre-registered widths enforced, no tier-width substitution): GSM8K advantage `>= +0.015` **and** WikiText-2 advantage `>= +0.020` | Either leg below threshold |
| F7. Zero spill | `make audit-sass`: `<= 48` registers, `0 B` stack, `0 B` spill stores/loads, `0` SASS `LDL`/`STL` on every `sm_86` kernel | Any spill, stack frame, or local-memory instruction |
| F8. Arena fit | Static VRAM layout `<= 6.200 GiB` cap at `T = 32,768`; out-of-range position rejected; `0 B` dynamic allocation | Cap exceeded or dynamic allocation observed |
| F9. Hygiene | Repository audit clean: `0` internal identifiers, `0` local machine paths, `0` bytecode caches, `0` weight/ELF artifacts; teardown device allocation logged | Any finding, or missing teardown record |

Gate F6 deliberately requires **both** causal legs: the study passed only the GSM8K leg (`+0.0648`) and failed the WikiText-2 leg (`-0.0054`), so a Compact claim of causal sensitivity benefit must clear the leg the study missed. Gates F2/F3 are strictly tighter than the study gates (`+0.05`/`+0.05`) that the falsified arm missed by `+0.2104`/`+0.1444`.

## 6. Integration Plan

### 6.1 Arena and descriptors ([`silqing_arena.hpp`](../silqing_arena.hpp))

1. Add `WireVariant::ASYM_COMPACT_21` alongside the existing variants; existing variants and their `static_assert` wire totals are untouched, so `Silqing-2.0` containers keep validating bit-for-bit.
2. Generalize expert sizing: replace the two-cost (`L0..19` / `L20..23`) selection in the descriptor builder with a per-layer cost lookup driven by the bit-width table (Section 6.2), covering the four expert tiers in Section 2.1. `SilqiExpertSlotDesc.bpw_mode` gains explicit codes for `2-bit g=256` (`33/16 bpw`) and `4-bit g=128` (`33/8 bpw`); unknown codes fail validation.
3. Add per-expert byte constants for the new tiers next to `EXPERT_30BPW_BYTES` / `EXPERT_3125BPW_SOA_BYTES` / `EXPERT_45BPW_G32_BYTES`, each guarded by a `static_assert` against `EXPERT_SINGLE_PARAMS * bpw / 8`.
4. Extend `validate_slqi_runtime_contract` to re-derive every expert bank offset from the table, check Kirchhoff byte balance over the whole container, and return a new fail-closed `ValidationError` on any table/descriptor disagreement. Hot-slot derivation (`SilqingArenaLayout`) must consume the per-layer costs so `L18` experts (largest per slot) cannot silently overrun the VRAM cap.

### 6.2 Bit-width table extension (`.slqw`)

The current `SilqiLinearDesc` encodes width only implicitly via `group_size` (`32` -> `4.5 bpw`, `128` -> `3.125 bpw`, `0` -> BF16), which cannot express this specification. The container therefore gains a `.slqw` bit-width table section:

* **Location/versioning:** appended after the expert slot descriptors; `SilqiHeader.version` increments and a header flag records the table offset and entry count. Readers that do not understand the new version fail closed on the existing version check; the table is covered by the header CRC discipline (table bytes included in a dedicated table CRC stored in the header).
* **Entry format (`16 B`, `alignas(16)`):** `tensor_id u32` (linear index, expert slot base, or reserved ids for `embed`/`lm_head` tiers), `bits u8`, `group_log2 u8`, `flags u16` (bit 0: BF16 unquantized; bit 1: tiered-vocab row range follows), `row_start u32`, `row_count u32`. One entry per (tensor, tier): `145` linears + `24` expert layer entries + `5 + 5` vocab tier entries for the Compact layout.
* **Validation:** bits restricted to `{2, 3, 4, 6, 8}` for quantized entries (`16` only with the BF16 flag and `group = 0`); group restricted to `{32, 128, 256}`; parameter counts must be divisible by the group; vocab tiers must partition `0..200,058` exactly with non-increasing bits; the table-derived total must equal the header wire byte counts exactly. Any violation is a hard validation error before any allocation.

### 6.3 Packer and kernels

* The packer emits quantized payloads, FP16 scales, and the `.slqw` table from a single declarative allocation description shared with [`tests/test_asymmetric_allocation_spec.py`](../tests/test_asymmetric_allocation_spec.py), so the Python spec test and the C++ builder cannot drift (the test pins every byte total in Section 3).
* CUDA dequantization kernels dispatch on table entries rather than on layer-index heuristics; the `2-bit g=256` and `4-bit g=128` expert paths and the `6-bit`/`8-bit g=32` projection paths must each pass the register/spill budget of Gate F7. The AVX-512/AVX2 cold-expert path gains the same table dispatch, preserving the existing saturation guard and SECDED behavior.

## 7. Test and Verification Plan

1. **Spec test (this change):** [`tests/test_asymmetric_allocation_spec.py`](../tests/test_asymmetric_allocation_spec.py) — pure-Python exact-rational accounting of Sections 2-4, sensitivity monotonicity, reproduction of the study arm total (`8,304,163,644 B`) as an independent oracle, and fail-closed negative controls. Must pass under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
2. **CPU regression:** extend [`tests/silqing_cpu_selftest.cpp`](../tests/silqing_cpu_selftest.cpp) with descriptor/table cases: valid Compact header accepted; each single-field corruption (bad bits, bad group, tier gap/overlap, byte-total mismatch, bad table CRC, unknown `bpw_mode`) rejected with the expected error. Existing `make test-cpu` and [`tests/test_silqing_cpu.py`](../tests/test_silqing_cpu.py) must stay green.
3. **Dequant parity harness:** a CPU reference dequantizer (exact integer unpack + FP16 scale application) compared element-for-element against the CUDA and AVX-512/AVX2 paths on every tensor class and tier, including boundary groups and the final partial vocab tier. Gate F5 requires `0` differences.
4. **CUDA audit:** `make compile-cuda compile-shared audit-sass` for Gate F7, plus the existing SASS/register checks in `verify_silqing.py --audit-cuda`.
5. **Quality evaluation:** pack the Compact artifact and its matched-byte inverted null, then run the unchanged study protocol (WikiText-2 `4 x 2048` tokens, GSM8K `6` items, ARC-Easy `64` items, Passkey `40` items; fixed seeds) for Gates F2-F4 and F6. The small eval sizes and absence of confidence intervals are disclosed limits carried over from the study; gates are point-estimate criteria and are reported as such.
6. **Hygiene and teardown:** full repository audit plus an explicitly logged post-teardown device allocation (closing the study's disclosed logging gap) for Gate F9.

## 8. Work Order

1. Reconcile the small-backbone byte constant (Section 2.4); land the `.slqw` table format and validator with CPU negative tests.
2. Table-driven packer + descriptor builder; reproduce the study arm and the uniform baseline byte totals exactly before packing anything new.
3. CUDA/AVX table dispatch; dequant parity (Gate F5); zero-spill audit (Gate F7); arena fit (Gate F8).
4. Pack Compact + inverted null; freeze container byte counts; run quality gates (F2-F4, F6) and hygiene (F9).
5. Ship only on a full pass. On any failure, walk the fallback ladder (Section 4) once per step, or publish the negative result with the same disclosure standard as the study.
