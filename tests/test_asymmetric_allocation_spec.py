#!/usr/bin/env python3
"""Pure-Python exact bit-budget specification test for Silqing-2.1-Compact.

Self-contained (stdlib only, int/Fraction arithmetic, zero GPU or tensor
libraries). Verifies the layer-wise allocation in
docs/SILQING_2_1_COMPACT_ROADMAP.md: exact byte accounting, the 9.5 GB
payload ceiling, sensitivity monotonicity, reproduction of the published
asymmetric study arm total as an independent oracle, and fail-closed
rejection of invalid or over-budget allocations.

Deterministic single-line JSON stdout, identical under:
  python3 -I -B tests/test_asymmetric_allocation_spec.py
  python3 -I -O -B tests/test_asymmetric_allocation_spec.py
  python3 -I -B -W error tests/test_asymmetric_allocation_spec.py
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction

sys.dont_write_bytecode = True

# Model geometry (mirrors the public engine constants).
HIDDEN = 2304
NUM_LAYERS = 24
LOOP_START = 6
LOOP_END = 18  # loop core is L6..L17
PKM_LAYER = 18
N_EXPERTS = 128
MOE_INTER = 1152
Q_DIM = 3072
KV_DIM = 1024
REL_DIM = 384
VOCAB = 200058
TOTAL_PARAMS = 26065933824

EXPERT_PARAMS = 2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER  # 7,962,624
EXPERT_LAYER_PARAMS = EXPERT_PARAMS * N_EXPERTS  # 1,019,215,872
VOCAB_MATRIX_PARAMS = VOCAB * HIDDEN  # 460,933,632
SMALL_BACKBONE_PARAMS = 38797824
SMALL_BACKBONE_BYTES = 78081024  # BF16/F32 mix, fixed on the study scope

PAYLOAD_CAP_BYTES = 9500000000
COMPACT_TOTAL_BYTES = 9087170088
FALLBACK_FLAT_EMBED_BYTES = 9116351292
STUDY_ARM_TOTAL_BYTES = 8304163644
UNIFORM_BASELINE_BYTES = 11999476128
ATTENTION_TOTAL_BYTES = 533938176
VOCAB_MATRIX_BYTES = 208487700

ALLOWED_BITS = (2, 3, 4, 6, 8)
ALLOWED_GROUPS = (32, 128, 256)
BF16_BITS = 16

# Frequency tiers shared by embed and lm_head: (row_start, row_count, bits, group).
VOCAB_TIERS = (
    (0, 8192, 8, 32),
    (8192, 24576, 6, 32),
    (32768, 32768, 4, 32),
    (65536, 65536, 3, 128),
    (131072, 68986, 2, 256),
)


def _is_int(value: object) -> bool:
    return type(value) is int


def effective_bpw(bits: int, group: int) -> Fraction:
    """Bits per weight including one FP16 scale per group; BF16 when group is 0."""
    if group == 0:
        return Fraction(BF16_BITS, 1)
    return Fraction(bits, 1) + Fraction(16, group)


def validate_entry(entry: dict[str, object]) -> None:
    name = entry.get("name")
    if type(name) is not str or not name:
        raise ValueError("entry name must be a non-empty string")
    params = entry.get("params")
    if not _is_int(params) or int(params) <= 0:  # type: ignore[arg-type]
        raise ValueError(f"{name}: params must be a positive int")
    if "fixed_bytes" in entry:
        fixed = entry.get("fixed_bytes")
        if not _is_int(fixed) or int(fixed) <= 0:  # type: ignore[arg-type]
            raise ValueError(f"{name}: fixed_bytes must be a positive int")
        return
    bits = entry.get("bits")
    group = entry.get("group")
    if not _is_int(bits) or not _is_int(group):
        raise ValueError(f"{name}: bits and group must be ints")
    bits_i = int(bits)  # type: ignore[arg-type]
    group_i = int(group)  # type: ignore[arg-type]
    if group_i == 0:
        if bits_i != BF16_BITS:
            raise ValueError(f"{name}: group 0 requires BF16 (16 bits)")
        return
    if bits_i not in ALLOWED_BITS:
        raise ValueError(f"{name}: bits {bits_i} not in {ALLOWED_BITS}")
    if group_i not in ALLOWED_GROUPS:
        raise ValueError(f"{name}: group {group_i} not in {ALLOWED_GROUPS}")
    if int(params) % group_i != 0:  # type: ignore[arg-type]
        raise ValueError(f"{name}: params not divisible by group")


def entry_bytes(entry: dict[str, object]) -> int:
    validate_entry(entry)
    if "fixed_bytes" in entry:
        return int(entry["fixed_bytes"])  # type: ignore[arg-type]
    total = Fraction(int(entry["params"]), 1) * effective_bpw(int(entry["bits"]), int(entry["group"])) / 8  # type: ignore[arg-type]
    if total.denominator != 1:
        raise ValueError(f"{entry['name']}: byte count is not an exact integer")
    return int(total)


def validate_spec(entries: list[dict[str, object]]) -> None:
    if not entries:
        raise ValueError("spec must not be empty")
    seen: set[str] = set()
    for entry in entries:
        validate_entry(entry)
        name = str(entry["name"])
        if name in seen:
            raise ValueError(f"duplicate entry name: {name}")
        seen.add(name)


def spec_bytes(entries: list[dict[str, object]]) -> int:
    validate_spec(entries)
    return sum(entry_bytes(e) for e in entries)


def spec_params(entries: list[dict[str, object]]) -> int:
    validate_spec(entries)
    return sum(int(e["params"]) for e in entries)  # type: ignore[arg-type]


def check_budget(entries: list[dict[str, object]], cap: int) -> int:
    total = spec_bytes(entries)
    if total > cap:
        raise ValueError(f"over budget: {total} > {cap}")
    return total


def validate_vocab_tiers(tiers: tuple[tuple[int, int, int, int], ...]) -> None:
    cursor = 0
    prev_bits: int | None = None
    for start, count, bits, group in tiers:
        if start != cursor:
            raise ValueError("vocab tiers must be contiguous from row 0")
        if count <= 0:
            raise ValueError("vocab tier row count must be positive")
        if prev_bits is not None and bits > prev_bits:
            raise ValueError("vocab tier bits must be non-increasing in row index")
        prev_bits = bits
        cursor += count
    if cursor != VOCAB:
        raise ValueError(f"vocab tiers cover {cursor} rows, expected {VOCAB}")


def _expert_entry(name: str, layers: int, bits: int, group: int) -> dict[str, object]:
    return {"name": name, "params": EXPERT_LAYER_PARAMS * layers, "bits": bits, "group": group}


def _attention_entries() -> list[dict[str, object]]:
    per_layer = {
        "q_proj": Q_DIM * HIDDEN,
        "k_proj": KV_DIM * HIDDEN,
        "v_proj": KV_DIM * HIDDEN,
        "rel_proj": REL_DIM * HIDDEN,
        "o_gate": Q_DIM * HIDDEN,
        "o_proj": HIDDEN * Q_DIM,
    }
    non_loop = NUM_LAYERS - (LOOP_END - LOOP_START)
    loop = LOOP_END - LOOP_START
    return [
        {"name": "attn_q_proj", "params": per_layer["q_proj"] * NUM_LAYERS, "bits": 4, "group": 32},
        {"name": "attn_k_proj", "params": per_layer["k_proj"] * NUM_LAYERS, "bits": 4, "group": 32},
        {"name": "attn_v_proj", "params": per_layer["v_proj"] * NUM_LAYERS, "bits": 8, "group": 32},
        {"name": "attn_rel_proj", "params": per_layer["rel_proj"] * NUM_LAYERS, "bits": 4, "group": 32},
        {"name": "attn_o_gate", "params": per_layer["o_gate"] * NUM_LAYERS, "bits": 4, "group": 32},
        {"name": "attn_o_proj_nonloop", "params": per_layer["o_proj"] * non_loop, "bits": 6, "group": 32},
        {"name": "attn_o_proj_loop_bf16", "params": per_layer["o_proj"] * loop, "bits": BF16_BITS, "group": 0},
    ]


def _vocab_entries(prefix: str) -> list[dict[str, object]]:
    validate_vocab_tiers(VOCAB_TIERS)
    return [
        {"name": f"{prefix}_tier{idx}", "params": count * HIDDEN, "bits": bits, "group": group}
        for idx, (_start, count, bits, group) in enumerate(VOCAB_TIERS)
    ]


def _small_backbone_entry() -> dict[str, object]:
    return {"name": "small_backbone", "params": SMALL_BACKBONE_PARAMS, "fixed_bytes": SMALL_BACKBONE_BYTES}


def compact_spec() -> list[dict[str, object]]:
    """Silqing-2.1-Compact primary allocation (roadmap Section 2)."""
    return [
        _expert_entry("experts_early_L0_L5", 6, 3, 128),
        _expert_entry("experts_loop_L6_L17", 12, 2, 256),
        _expert_entry("experts_pkm_L18", 1, 4, 128),
        _expert_entry("experts_late_L19_L23", 5, 3, 128),
        *_attention_entries(),
        *_vocab_entries("embed"),
        *_vocab_entries("lm_head"),
        _small_backbone_entry(),
    ]


def fallback_flat_embed_spec() -> list[dict[str, object]]:
    """Fallback ladder step 1: embed reverts to flat 4-bit g=128."""
    entries = [e for e in compact_spec() if not str(e["name"]).startswith("embed_")]
    entries.append({"name": "embed_flat", "params": VOCAB_MATRIX_PARAMS, "bits": 4, "group": 128})
    return entries


def study_arm_spec() -> list[dict[str, object]]:
    """Published asymmetric study arm (independent byte-total oracle)."""
    return [
        _expert_entry("experts_L0_L17", 18, 2, 256),
        _expert_entry("experts_pkm_L18", 1, 4, 128),
        _expert_entry("experts_late_L19_L23", 5, 3, 128),
        *_attention_entries(),
        {"name": "embed_flat", "params": VOCAB_MATRIX_PARAMS, "bits": 4, "group": 128},
        *_vocab_entries("lm_head"),
        _small_backbone_entry(),
    ]


def _bits_of(entries: list[dict[str, object]], name: str) -> int:
    for entry in entries:
        if entry["name"] == name:
            return int(entry["bits"])  # type: ignore[arg-type]
    raise ValueError(f"missing entry: {name}")


def check_sensitivity_monotonicity(entries: list[dict[str, object]]) -> None:
    early = _bits_of(entries, "experts_early_L0_L5")
    loop = _bits_of(entries, "experts_loop_L6_L17")
    pkm = _bits_of(entries, "experts_pkm_L18")
    v_proj = _bits_of(entries, "attn_v_proj")
    o_proj = _bits_of(entries, "attn_o_proj_nonloop")
    q_proj = _bits_of(entries, "attn_q_proj")
    if early <= 2:
        raise ValueError("early layers must exceed the falsified 2-bit allocation")
    if pkm <= loop:
        raise ValueError("protected PKM layer must exceed loop-core expert bits")
    if min(v_proj, o_proj, pkm) < early:
        raise ValueError("protected projections/PKM must be >= early-layer bits")
    if not (v_proj >= o_proj >= q_proj):
        raise ValueError("projection protection order v >= o >= q violated")


def _check(cond: bool, name: str, failures: list[str]) -> None:
    if not cond:
        failures.append(name)


def _expect_rejected(name: str, fn: object, failures: list[str], blocked: list[str]) -> None:
    try:
        fn()  # type: ignore[operator]
    except ValueError:
        blocked.append(name)
        return
    failures.append(f"negative_probe_not_rejected:{name}")


def _mutated(entry_name: str, **changes: object) -> list[dict[str, object]]:
    entries = compact_spec()
    for entry in entries:
        if entry["name"] == entry_name:
            entry.update(changes)
    return entries


def main() -> int:
    failures: list[str] = []
    blocked: list[str] = []

    compact = compact_spec()
    compact_bytes = spec_bytes(compact)
    _check(spec_params(compact) == TOTAL_PARAMS, "compact_total_params", failures)
    _check(compact_bytes == COMPACT_TOTAL_BYTES, "compact_total_bytes_exact", failures)
    _check(check_budget(compact, PAYLOAD_CAP_BYTES) == COMPACT_TOTAL_BYTES, "compact_within_cap", failures)
    _check(compact_bytes < UNIFORM_BASELINE_BYTES, "compact_below_uniform_baseline", failures)

    attn_bytes = sum(entry_bytes(e) for e in compact if str(e["name"]).startswith("attn_"))
    _check(attn_bytes == ATTENTION_TOTAL_BYTES, "attention_subtotal_exact", failures)
    for prefix in ("embed", "lm_head"):
        subtotal = sum(entry_bytes(e) for e in compact if str(e["name"]).startswith(prefix + "_tier"))
        _check(subtotal == VOCAB_MATRIX_BYTES, f"{prefix}_tiered_subtotal_exact", failures)
    expert_bytes = sum(entry_bytes(e) for e in compact if str(e["name"]).startswith("experts_"))
    _check(expert_bytes == 8058175488, "expert_subtotal_exact", failures)

    try:
        check_sensitivity_monotonicity(compact)
    except ValueError:
        failures.append("sensitivity_monotonicity")

    fallback = fallback_flat_embed_spec()
    _check(spec_bytes(fallback) == FALLBACK_FLAT_EMBED_BYTES, "fallback_total_bytes_exact", failures)
    _check(spec_bytes(fallback) <= PAYLOAD_CAP_BYTES, "fallback_within_cap", failures)
    _check(spec_params(fallback) == TOTAL_PARAMS, "fallback_total_params", failures)

    study = study_arm_spec()
    _check(spec_bytes(study) == STUDY_ARM_TOTAL_BYTES, "study_arm_oracle_total", failures)
    _check(spec_params(study) == TOTAL_PARAMS, "study_arm_total_params", failures)
    _check(compact_bytes - spec_bytes(study) == 812187648 - 29181204, "compact_vs_study_delta", failures)

    _expect_rejected("bits_5", lambda: spec_bytes(_mutated("experts_early_L0_L5", bits=5)), failures, blocked)
    _expect_rejected("bits_0", lambda: spec_bytes(_mutated("experts_early_L0_L5", bits=0)), failures, blocked)
    _expect_rejected("bits_negative", lambda: spec_bytes(_mutated("experts_early_L0_L5", bits=-2)), failures, blocked)
    _expect_rejected("bits_float", lambda: spec_bytes(_mutated("experts_early_L0_L5", bits=3.0)), failures, blocked)
    _expect_rejected("bits_bool", lambda: spec_bytes(_mutated("experts_early_L0_L5", bits=True)), failures, blocked)
    _expect_rejected("group_64", lambda: spec_bytes(_mutated("experts_early_L0_L5", group=64)), failures, blocked)
    _expect_rejected("group0_quantized", lambda: spec_bytes(_mutated("experts_early_L0_L5", group=0)), failures, blocked)
    _expect_rejected("bf16_with_group", lambda: spec_bytes(_mutated("attn_o_proj_loop_bf16", group=32)), failures, blocked)
    _expect_rejected("params_negative", lambda: spec_bytes(_mutated("experts_pkm_L18", params=-128)), failures, blocked)
    _expect_rejected("params_zero", lambda: spec_bytes(_mutated("experts_pkm_L18", params=0)), failures, blocked)
    _expect_rejected("params_not_divisible", lambda: spec_bytes(_mutated("experts_pkm_L18", params=1000)), failures, blocked)
    _expect_rejected("fixed_bytes_negative", lambda: spec_bytes(_mutated("small_backbone", fixed_bytes=-1)), failures, blocked)
    _expect_rejected("empty_name", lambda: spec_bytes(_mutated("experts_pkm_L18", name="")), failures, blocked)
    _expect_rejected(
        "duplicate_name",
        lambda: spec_bytes(compact_spec() + [dict(compact_spec()[0])]),
        failures,
        blocked,
    )
    _expect_rejected("empty_spec", lambda: spec_bytes([]), failures, blocked)
    _expect_rejected(
        "over_budget_all_8bit_experts",
        lambda: check_budget(
            [
                ({**e, "bits": 8, "group": 32} if str(e["name"]).startswith("experts_") else e)
                for e in compact_spec()
            ],
            PAYLOAD_CAP_BYTES,
        ),
        failures,
        blocked,
    )
    _expect_rejected(
        "monotonicity_early_back_to_2bit",
        lambda: check_sensitivity_monotonicity(_mutated("experts_early_L0_L5", bits=2, group=256)),
        failures,
        blocked,
    )
    _expect_rejected(
        "monotonicity_pkm_unprotected",
        lambda: check_sensitivity_monotonicity(_mutated("experts_pkm_L18", bits=2, group=256)),
        failures,
        blocked,
    )
    _expect_rejected(
        "vocab_tier_bits_increasing",
        lambda: validate_vocab_tiers(((0, 8192, 2, 256), (8192, 191866, 8, 32))),
        failures,
        blocked,
    )
    _expect_rejected(
        "vocab_tier_gap",
        lambda: validate_vocab_tiers(((0, 8192, 8, 32), (16384, 183674, 2, 256))),
        failures,
        blocked,
    )

    status = "PASS" if not failures else "FAIL"
    print(json.dumps({
        "mode": "test_asymmetric_allocation_spec",
        "status": status,
        "fails": len(failures),
        "failures": failures,
        "negative_probes_blocked": len(blocked),
        "compact_bytes": compact_bytes,
        "compact_bpw_exact": str(Fraction(compact_bytes * 8, TOTAL_PARAMS)),
        "cap_bytes": PAYLOAD_CAP_BYTES,
        "cap_slack_bytes": PAYLOAD_CAP_BYTES - compact_bytes,
    }, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
