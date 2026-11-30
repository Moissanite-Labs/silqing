// SPDX-License-Identifier: Apache-2.0
// Silqing 2.0: Bare-Metal sm_86 + i9 AVX-512 B*=2 Form B Static Arena,
// Zero-Anchor .slqi Wire Format, Canonical 0-ULP Reduction Trees, SECDED+IRIS Canary,
// HYST_2 3x Loop Cache, 1-Pass Loop-Window Collapse, & Riccati Contraction Guard.
//
// Pure C++20 header (compiles standalone under g++ -std=c++20 AND nvcc -arch=sm_86 -std=c++20).
// Zero Python, PyTorch, transformers, cuBLAS, or archival CSR anchors.

#ifndef SILQING_ARENA_HPP
#define SILQING_ARENA_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace silqing {

// ----------------------------------------------------------------------------
// 1. Pinned Inkling-2-Mini Architectural, Wire, & Arena Constants
// ----------------------------------------------------------------------------

static constexpr uint32_t SLQI_MAGIC                    = 0x534C5149u; // "SLQI"
static constexpr uint32_t SLQI_VERSION                  = 1u;

static constexpr uint32_t EOS_TOKEN_ID                  = 200006u;
static constexpr uint32_t DEFAULT_BOS_POLICY_DISABLED   = 0u;
static constexpr uint32_t UNPADDED_VOCAB_SIZE           = 200058u;
static constexpr uint32_t PADDED_VOCAB_SIZE             = 201024u;

static constexpr uint32_t HIDDEN_SIZE                   = 2304u;
static constexpr uint32_t NUM_LAYERS                    = 24u;
static constexpr uint32_t LOOP_START                    = 6u;
static constexpr uint32_t LOOP_END                      = 18u;
static constexpr uint32_t LOOP_NUM_LAYERS               = 12u;
static constexpr uint32_t LOOP_PASSES_BASE              = 3u;
static constexpr uint32_t MIN_LOOP_PASSES               = 1u;
static constexpr uint32_t MAX_LOOP_PASSES               = 5u;
static constexpr uint32_t LOOP_GATE_RANK                = 64u;
static constexpr uint32_t N_LAYERS_PER_BLOCK            = 6u;
static constexpr uint32_t FULL_ATTN_COUNT               = 4u; // L5, L11, L17, L23

static constexpr uint32_t N_Q_HEADS                     = 24u;
static constexpr uint32_t N_KV_HEADS                    = 8u;
static constexpr uint32_t GQA_GROUP                     = 3u;
static constexpr uint32_t HEAD_DIM                      = 128u;
static constexpr uint32_t Q_DIM                         = N_Q_HEADS * HEAD_DIM;   // 3072
static constexpr uint32_t KV_DIM                        = N_KV_HEADS * HEAD_DIM;  // 1024
static constexpr uint32_t D_REL                         = 16u;
static constexpr uint32_t REL_DIM                       = N_Q_HEADS * D_REL;      // 384
static constexpr uint32_t REL_EXTENT                    = 1024u;
static constexpr uint32_t SCONV_K                       = 4u;
static constexpr uint32_t SLIDING_WINDOW                = 1024u;

static constexpr uint32_t N_EXPERTS                     = 128u;
static constexpr uint32_t TOTAL_EXPERTS                 = NUM_LAYERS * N_EXPERTS; // 3072
static constexpr uint32_t TOP_K_EXPERTS                 = 8u;
static constexpr uint32_t MOE_INTER                     = 1152u;
static constexpr uint32_t GROUP_SIZE_G32                = 32u;
static constexpr uint32_t GROUP_SIZE_G128               = 128u;

static constexpr float    RMS_NORM_EPS                  = 1.0e-6f;
static constexpr float    QK_L2_CLIP_THRESH             = 22.627416997969522f;
static constexpr float    REL_L2_CLIP_THRESH            = 8.0f;
static constexpr float    LOG_SCALE_N_FLOOR             = 8192.0f;
static constexpr float    LOG_SCALE_ALPHA               = 0.1f;
static constexpr float    MLP_GATE_SOFTCAP              = 4.0f;
static constexpr float    MLP_UP_SOFTCAP                = 25.0f;
static constexpr float    FINAL_LOGIT_SOFTCAP           = 30.0f;
static constexpr float    ROUTE_SCALE                   = 8.0f;
static constexpr float    SCONV_STATIC_RES_INV          = 0.4472135954999579f;  // 1 / sqrt(5)
static constexpr float    SCONV_DYNAMIC_RES_INV         = 0.3333333333333333f;  // 1 / sqrt(9)

// 168 unquantized BF16 loop-core tensors in L6..L17
static constexpr uint32_t LOOP_168_BF16_TENSORS         = 168u;
static constexpr uint64_t LOOP_168_BF16_PARAMS          = 116785152ULL;
static constexpr uint64_t LOOP_168_BF16_BYTES           = 233570304ULL;

// Exact wire accounting constants (matching PREREG_W22_SILQING_FORMB.json)
static constexpr uint64_t EXPERT_SINGLE_PARAMS          = 7962624ULL;
static constexpr uint64_t EXPERT_30BPW_BYTES            = 2985984ULL;             // 48 B / 128 w
static constexpr uint64_t EXPERT_3125BPW_SOA_BYTES      = 3110400ULL;             // 50 B / 128 w (48 B 3-bit + 2 B fp16 scale)
static constexpr uint64_t EXPERT_45BPW_G32_BYTES        = 4478976ULL;             // 18 B / 32 w (16 B uint4 + 2 B fp16 scale)

static constexpr uint64_t SMALL_BACKBONE_EXACT_BYTES    = 78076416ULL;
static constexpr uint64_t ATTN_ALL_45BPW_BYTES          = 362299392ULL;
static constexpr uint64_t ATTN_FORMB_BYTES              = 484392960ULL;           // quant attn 4.5 bpw + 12x BF16 wo_ud
static constexpr uint64_t LM_HEAD_G32_BYTES             = 259275168ULL;           // 200058 x 2304 @ 4.5 bpw g=32
static constexpr uint64_t SHARED_BACKBONE_VRAM_BYTES    = 821744544ULL;           // P0..P3 exact bytes
static constexpr uint64_t EMBED_RAM_PINNED_BYTES        = 926323200ULL;           // (201024 * 2304 + 2304) * 2

static constexpr uint64_t CANONICAL_EXIT45_COMPUTE_WIRE_BYTES = 10759099296ULL;
static constexpr uint64_t CANONICAL_EXIT45_TEXT_WIRE_BYTES    = 11685422496ULL;
static constexpr uint64_t CANONICAL_H1_BASE_TEXT_WIRE_BYTES   = 10798917024ULL;
static constexpr uint64_t SOA_EXPLICIT_G128_COMPUTE_WIRE_BYTES = 11077604256ULL;
static constexpr uint64_t SOA_EXPLICIT_G128_TEXT_WIRE_BYTES    = 12003927456ULL;

static_assert(ATTN_FORMB_BYTES + SMALL_BACKBONE_EXACT_BYTES + LM_HEAD_G32_BYTES == SHARED_BACKBONE_VRAM_BYTES,
              "Shared backbone VRAM must match 821,744,544 B");
static_assert(SHARED_BACKBONE_VRAM_BYTES + 20ULL * N_EXPERTS * EXPERT_30BPW_BYTES + 4ULL * N_EXPERTS * EXPERT_45BPW_G32_BYTES == CANONICAL_EXIT45_COMPUTE_WIRE_BYTES,
              "Exit45 compute wire mismatch");
static_assert(CANONICAL_EXIT45_COMPUTE_WIRE_BYTES + EMBED_RAM_PINNED_BYTES == CANONICAL_EXIT45_TEXT_WIRE_BYTES,
              "Exit45 text wire mismatch");
static_assert(SHARED_BACKBONE_VRAM_BYTES + 20ULL * N_EXPERTS * EXPERT_3125BPW_SOA_BYTES + 4ULL * N_EXPERTS * EXPERT_45BPW_G32_BYTES == SOA_EXPLICIT_G128_COMPUTE_WIRE_BYTES,
              "SoA compute wire mismatch");
static_assert(SOA_EXPLICIT_G128_COMPUTE_WIRE_BYTES + EMBED_RAM_PINNED_BYTES == SOA_EXPLICIT_G128_TEXT_WIRE_BYTES,
              "SoA text wire mismatch");

// Static Arena & VRAM Budget Constants
static constexpr uint64_t KV_CONV_48L_T4096_BYTES       = 305823744ULL;
static constexpr uint64_t KV_CONV_48L_T1024_BYTES       = 205160448ULL;
static constexpr uint64_t KV_CONV_24L_COLLAPSED_T4096_BYTES = 154828800ULL;
static constexpr uint64_t KV_CONV_24L_COLLAPSED_T1024_BYTES = 104497152ULL;
static constexpr uint64_t P7_STATIC_SCRATCH_BYTES       = 20971520ULL;            // 20.00 MiB (~15.96 MiB used + 4 MiB headroom)
static constexpr uint64_t P8_CANARY_TELEMETRY_BYTES     = 65536ULL;               // 64 KiB
static constexpr uint64_t CUDA_DRIVER_MARGIN_BYTES      = 267386880ULL;           // 255 MiB
static constexpr uint64_t MAX_TOTAL_VRAM_CAP_BYTES      = 6657199308ULL;          // 6.200 GiB

// HYST_2 (Monna 2^7=128 + High-Margin Chatter Suppression), Crossover B*, Woodbury, & Riccati Contraction
static constexpr uint32_t HYST2_MIN_ONTIME_STEPS        = 24u;
static constexpr uint32_t HYST2_LOOP_WEIGHT             = 3u;
static constexpr uint32_t HYST2_EDGE_WEIGHT             = 1u;
static constexpr float    HYST2_THETA_HI_RATIO          = 3.5f;
static constexpr float    HYST2_EMA_DECAY               = 0.992f;
static constexpr float    HYST2_MONNA_BALL_BONUS        = 0.5f;
static constexpr uint32_t HYST2_MARGIN_HITS             = 5u;
static constexpr uint32_t HYST2_UNVISITED_EVICT_HITS    = 2u;
static constexpr uint32_t HYST2_MONNA_BALLS             = 16u;
static constexpr uint32_t HYST2_HOT_SLOTS_TARGET_MIN    = 1650u;
static constexpr uint32_t HYST2_HOT_SLOTS_CANONICAL     = 1850u;
static constexpr uint32_t B_STAR_COLD_L0_19_3BPW        = 2u;
static constexpr uint32_t B_STAR_COLD_L20_23_45BPW      = 3u;
static constexpr uint32_t WOODBURY_RANK                 = 8u;
static constexpr size_t   WOODBURY_CONST_BYTES          = 256u;
static constexpr double   RICCATI_RHO_STAR              = 0.6180339887498949;
static constexpr double   RICCATI_RHO_MAX               = 0.618034;
static constexpr float    S164_STEP_RATIO_MAX           = 1.5f;
static constexpr float    EXIT_COS_MIN                  = 0.75f;
static constexpr float    DUAL_AXIS_BETA_MIN            = 0.55f;                   // 11/20
static constexpr uint32_t PLC_SCAN_CYCLE_NS             = 33333u;
static constexpr uint32_t IRIS_WEYL_MIX                 = 0x9E3779B9u;
static constexpr uint32_t BATCH_ENVELOPE_MAX            = 16u;

// lookahead Pre-Gate Router Predictor Geometry
static constexpr uint32_t P223A_PRED_HIDDEN             = 128u;
static constexpr uint64_t P223A_PRED_PARAMS_ALL_24L     = 24ULL * (HIDDEN_SIZE * P223A_PRED_HIDDEN + P223A_PRED_HIDDEN * N_EXPERTS); // 7,471,104 params (~14.94 MB if full, or <1.2 MiB quantized/shared)

// ----------------------------------------------------------------------------
// 2. IRIS + [16, 11, 4] SECDED 64-Byte Canary, Enums, & CRC32
// ----------------------------------------------------------------------------

struct alignas(64) HoloSphereRazorCanary64 {
    uint32_t sec_count_u32;            // [0..3]
    uint32_t ded_count_u32;            // [4..7]
    uint32_t epoch_u32;                // [8..11]
    uint32_t rollback_token_u32;       // [12..15]
    uint32_t non_lsb_canary_u32;       // [16..19]
    uint32_t last_syndrome_u32;        // [20..23]
    uint32_t ewma_ber_q16_u32;         // [24..27]
    uint32_t clean_streak_u32;         // [28..31]
    uint32_t hold_remaining_u32;       // [32..35]
    uint32_t ded_latch_remaining_u32;  // [36..39]
    uint32_t iris_runtime_crc_u32;     // [40..43]
    uint32_t iris_mismatch_count_u32;  // [44..47]
    uint32_t poisoned_u32;             // [48..51]
    uint32_t adaptive_k_halted_u32;    // [52..55]
    uint32_t refusal_work_count_u32;   // [56..59]
    uint32_t reserved_u32;             // [60..63]
};
static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 must be 64 B");

enum class WatchdogAction : uint32_t {
    CONTINUE = 0u,
    RAMP_SLEW_CAPPED = 1u,
    SAFE_HALT_DED_ROLLBACK = 2u,
    SAFE_HALT_DEADLINE_OVERRUN = 3u,
    SAFE_HALT_BOS_CONTRACT = 4u,
    SAFE_HALT_RICCATI_INSTABILITY = 5u,
    REFUSAL_WORK_EXHAUSTED = 6u,
};

enum class WireVariant : uint32_t {
    EXIT45_PACKED_30BPW = 0u,
    ZERO_TABLE_SOA_3125BPW = 1u,
    UNIFORM_H1_30BPW = 2u,
};

enum class LinearRole : uint32_t {
    WQ_DU = 0u,
    WK_DV = 1u,
    WV_DV = 2u,
    WR_DU = 3u,
    GATE_ATTN = 4u,
    WO_UD = 5u,
    MLP_ROUTER = 6u,
    LM_HEAD_G32 = 7u,
};

enum class ValidationError : int32_t {
    OK = 0,
    ERR_BAD_MAGIC = -201,
    ERR_BAD_VERSION = -202,
    ERR_BAD_BOS_POLICY = -203,
    ERR_EMPTY_TOKENS = -204,
    ERR_BAD_TOPOLOGY = -205,
    ERR_BAD_GROUP_SIZE = -206,
    ERR_BAD_LINEAR_COUNT = -207,
    ERR_BAD_EXPERT_SLOTS = -208,
    ERR_BAD_WIRE_BYTES = -209,
    ERR_VRAM_EXCEEDS_CAP = -210,
    ERR_BAD_DIMS = -211,
    ERR_DED_SAFE_HALT = -212,
    ERR_IRIS_MISMATCH = -213,
    ERR_RICCATI_RHO_GE_LIMIT = -214,
    ERR_S164_STEP_DIVERGENCE = -215,
    ERR_LOOP_K_INVALID = -216,
    ERR_BAD_TOKEN_ID = -217,
    ERR_BAD_CRC32 = -218,
    ERR_BAD_FILE_SIZE = -219,
    ERR_KIRCHHOFF_IMBALANCE = -220,
    ERR_REFUSAL_WORK = -221,
    ERR_NONFINITE = -222,
};

constexpr uint32_t crc32_ieee_update(uint32_t crc, uint8_t byte) noexcept {
    crc ^= static_cast<uint32_t>(byte);
    for (int k = 0; k < 8; ++k) {
        const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
        crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
    return crc;
}

inline uint32_t crc32_ieee(const void* data, size_t len) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) crc = crc32_ieee_update(crc, p[i]);
    return crc ^ 0xFFFFFFFFu;
}

// ----------------------------------------------------------------------------
// 3. .slqi Binary Descriptors (128 B Header, 128 B Layer, 32 B Linear, 32 B Expert)
// ----------------------------------------------------------------------------

struct alignas(64) SilqiHeader {
    uint32_t magic;                  // 0x534C5149 "SLQI"
    uint32_t version;                // 1
    uint32_t eos_token_id;           // 200006
    uint32_t bos_token_id;           // 0 or tokenizer bos if present
    uint32_t bos_fail_closed;        // 1 if tokenizer defines bos
    uint32_t pad_token_id;
    uint32_t unpadded_vocab_size;    // 200058
    uint32_t padded_vocab_size;      // 201024
    uint16_t hidden_size;            // 2304
    uint16_t num_layers;             // 24
    uint16_t loop_start;             // 6
    uint16_t loop_end;               // 18
    uint16_t loop_passes_base;       // 3
    uint16_t max_loop_passes;        // 5
    uint16_t num_experts;            // 128
    uint16_t top_k_experts;          // 8
    uint16_t moe_inter;              // 1152
    uint16_t loop_168_bf16_kept;     // 168
    uint32_t wire_variant;           // WireVariant
    uint32_t num_linears;            // 145 (24*6 attn + 1 lm_head; BF16 wo_ud flagged)
    uint32_t num_expert_slots;       // 3072
    uint32_t hot_expert_slots;       // 1705..1850
    uint32_t cold_expert_slots;      // 3072 - hot_expert_slots
    uint64_t compute_wire_bytes;     // 10759099296 or 11077604256
    uint64_t text_wire_bytes;        // 11685422496 or 12003927456
    uint64_t shared_backbone_bytes;  // 821744544
    uint64_t hot_bank_vram_bytes;
    uint64_t cold_bank_ram_bytes;
    uint64_t small_backbone_bytes;   // 78076416
    uint32_t flags;
    uint32_t header_crc32;
};
static_assert(sizeof(SilqiHeader) == 128u, "SilqiHeader must be 128 B");

struct alignas(16) SilqiLinearDesc {
    uint64_t words_byte_offset;
    uint64_t scales_byte_offset; // 0 when BF16 unquantized (e.g. L6..17 wo_ud)
    uint32_t out_dim;
    uint16_t in_dim;
    uint16_t group_size;         // 32 (4.5 bpw), 128 (3.125 bpw), 0 (BF16)
    uint16_t layer_idx;          // 0..23 or 0xFFFF for lm_head
    uint16_t role_id;            // LinearRole
    uint16_t is_bf16;            // 1 for L6..17 wo_ud (part of 168 BF16 loop tensors)
    uint16_t flags;
};
static_assert(sizeof(SilqiLinearDesc) == 32u, "SilqiLinearDesc must be 32 B");

struct alignas(16) SilqiLayerDesc {
    uint32_t layer_idx;
    uint32_t is_full_attn;       // 1 for L5, L11, L17, L23
    uint32_t is_loop_layer;      // 1 for L6..L17
    uint32_t is_exit_45bpw;      // 1 for L20..L23 in Exit45 / SoA modes
    uint32_t sliding_window;     // 0 if full, 1024 if sliding
    uint32_t is_block_boundary;  // 1 if (layer_idx % 6 == 0)
    int32_t  linear_idx[6];      // WQ_DU, WK_DV, WV_DV, WR_DU, GATE_ATTN, WO_UD
    uint32_t expert_base_idx;    // layer_idx * 128
    uint32_t hot_expert_count;   // HYST_2 pinned slots on this layer
    uint64_t off_router_bf16;    // [128, 2304] BF16 offset
    uint64_t off_router_bias_f32;// [128] F32 offset
    uint64_t off_ctrl_bf16;      // 0 or L6..17 4x(down,forget,gain) BF16 offset
    uint64_t off_sconv_kv;       // static or dynamic sconv offset
    uint64_t off_sconv_post;     // post_attn + post_mlp sconv offset
    uint64_t off_norms_bf16;     // input/post norms + l2_clip scales + sink + rel_proj
    uint64_t off_attn_res_f32;   // attn_input / mlp_input / message_input F32 offsets
    uint32_t reserved[4];
};
static_assert(sizeof(SilqiLayerDesc) == 128u, "SilqiLayerDesc must be 128 B");

struct alignas(16) SilqiExpertSlotDesc {
    uint16_t layer_idx;
    uint16_t expert_id;
    uint16_t is_hot_vram;        // 1 = pinned in P4 VRAM, 0 = pinned in Host RAM cold bank
    uint16_t bpw_mode;           // 30, 3125, or 45
    uint32_t bank_slot_idx;      // slot index in VRAM hot bank or RAM cold bank
    uint32_t ontime_steps;       // HYST_2 dwell counter
    uint64_t w13_byte_offset;    // byte offset inside hot/cold expert bank
    uint64_t w2_byte_offset;     // byte offset inside hot/cold expert bank
};
static_assert(sizeof(SilqiExpertSlotDesc) == 32u, "SilqiExpertSlotDesc must be 32 B");

constexpr uint64_t align_up_n(uint64_t n, uint64_t align) noexcept {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

// ----------------------------------------------------------------------------
// 4. Static Heterogeneous Arena Layout (<= 6.2 GiB VRAM + ~4.13-4.66 GiB RAM)
// ----------------------------------------------------------------------------

struct SilqingArenaLayout {
    uint32_t    t_max;
    WireVariant wire_variant;
    bool        collapse_kv_1pass;
    bool        include_driver_margin;

    // P0..P3 Shared Backbone (821,744,544 B)
    uint64_t off_p0_quant_attn;
    uint64_t sz_p0_quant_attn;
    uint64_t off_p1_168_bf16_wo;
    uint64_t sz_p1_168_bf16_wo;
    uint64_t off_p2_small_backbone;
    uint64_t sz_p2_small_backbone;
    uint64_t off_p3_lm_head_g32;
    uint64_t sz_p3_lm_head_g32;

    // P4 HYST_2 3x Loop-Weighted Hot Expert Bank
    uint64_t off_p4_hot_experts;
    uint64_t sz_p4_hot_experts;
    uint32_t hot_slots_total;
    uint32_t hot_slots_prefix;    // L0..5 per layer
    uint32_t hot_slots_loop;      // L6..17 per layer (3x weighted)
    uint32_t hot_slots_exit18;    // L18..19 per layer
    uint32_t hot_slots_exit20;    // L20..23 per layer (4.5 bpw)

    // P5 Static KV + 4-Conv Ring
    uint64_t off_p5_kv_conv_ring;
    uint64_t sz_p5_kv_conv_ring;

    // P7 Static Scratch + Double-Buffered Cold IO + 1-Pass Collapse Slots (24 MiB)
    uint64_t off_p7_static_scratch;
    uint64_t sz_p7_static_scratch;
    uint64_t sub_h_cur_f32;
    uint64_t sub_h_tmp_f32;
    uint64_t sub_h_pre_loop_f32;       // 1-pass (H_pre)
    uint64_t sub_b_pre_loop_f32;       // 1-pass (B_pre, <= 4 block slots)
    uint64_t sub_prev_h_f32;           // 1-pass ping-pong (prev_h)
    uint64_t sub_prev_b_f32;           // 1-pass ping-pong (prev_block_states, <= 4 block slots)
    uint64_t sub_block_states_f32;     // <= 8 block slots * B * 2304
    uint64_t sub_q_f32;
    uint64_t sub_k_f32;
    uint64_t sub_v_f32;
    uint64_t sub_cold_io_slot0_f32;    // Async cold-expert lockstep ping
    uint64_t sub_cold_io_slot1_f32;    // Async cold-expert lockstep pong
    uint64_t sub_x_hm4_i32;
    uint64_t sub_x_lo2_i32;
    uint64_t sub_x_sc_f32;
    uint64_t sub_x_sumq_i32;
    uint64_t sub_x_hi_T_f16;
    uint64_t sub_x_lo_T_f16;
    uint64_t sub_logits_f32;
    uint64_t p7_used_bytes;

    // P8 64 KiB Canary + Telemetry
    uint64_t off_p8_canary;
    uint64_t sz_p8_canary;

    // Totals & Host Pinned RAM
    uint64_t total_vram_arena_bytes;
    uint64_t total_vram_with_driver_bytes;
    uint32_t cold_slots_total;
    uint64_t cold_ram_bank_bytes;
    uint64_t embed_ram_bytes;
    uint64_t total_pinned_ram_bytes;
};

constexpr SilqingArenaLayout compute_silqing_arena_layout(
    uint32_t t_max,
    WireVariant wire_variant,
    bool collapse_kv_1pass,
    bool include_driver_margin
) noexcept {
    SilqingArenaLayout lay{};
    lay.t_max = t_max;
    lay.wire_variant = wire_variant;
    lay.collapse_kv_1pass = collapse_kv_1pass;
    lay.include_driver_margin = include_driver_margin;

    uint64_t cur = 0ULL;
    lay.off_p0_quant_attn = cur;
    lay.sz_p0_quant_attn = 314523648ULL;
    cur += lay.sz_p0_quant_attn;

    lay.off_p1_168_bf16_wo = cur;
    lay.sz_p1_168_bf16_wo = 169869312ULL;
    cur += lay.sz_p1_168_bf16_wo;

    lay.off_p2_small_backbone = cur;
    lay.sz_p2_small_backbone = SMALL_BACKBONE_EXACT_BYTES;
    cur += lay.sz_p2_small_backbone;

    lay.off_p3_lm_head_g32 = cur;
    lay.sz_p3_lm_head_g32 = LM_HEAD_G32_BYTES;
    cur += lay.sz_p3_lm_head_g32;

    // P5 size (computed ahead so P4 maximizes remaining budget inside <= 6.2 GiB)
    const uint32_t n_full_kv = collapse_kv_1pass ? 4u : 8u;
    const uint32_t n_slid_kv = collapse_kv_1pass ? 20u : 40u;
    const uint64_t kv_per_tok = 2ULL * uint64_t(KV_DIM) * 2ULL; // BF16 K+V = 4096 B/tok
    const uint64_t sl_len = (t_max < SLIDING_WINDOW) ? uint64_t(t_max) : uint64_t(SLIDING_WINDOW);
    const uint64_t conv_bytes = 48ULL * (2ULL * KV_DIM + 2ULL * HIDDEN_SIZE) * (SCONV_K - 1u) * 4ULL;
    lay.sz_p5_kv_conv_ring = uint64_t(n_full_kv) * uint64_t(t_max) * kv_per_tok +
                             uint64_t(n_slid_kv) * sl_len * kv_per_tok + conv_bytes;

    lay.sz_p7_static_scratch = P7_STATIC_SCRATCH_BYTES;
    lay.sz_p8_canary = P8_CANARY_TELEMETRY_BYTES;

    const uint64_t drv = include_driver_margin ? CUDA_DRIVER_MARGIN_BYTES : 0ULL;
    const uint64_t fixed_vram = cur + lay.sz_p5_kv_conv_ring + lay.sz_p7_static_scratch + lay.sz_p8_canary + drv;
    const uint64_t p4_budget = (MAX_TOTAL_VRAM_CAP_BYTES > fixed_vram) ? (MAX_TOTAL_VRAM_CAP_BYTES - fixed_vram) : 0ULL;

    const uint64_t cost_l0_19 = (wire_variant == WireVariant::ZERO_TABLE_SOA_3125BPW)
        ? EXPERT_3125BPW_SOA_BYTES : EXPERT_30BPW_BYTES;
    const uint64_t cost_l20_23 = (wire_variant == WireVariant::UNIFORM_H1_30BPW)
        ? EXPERT_30BPW_BYTES : EXPERT_45BPW_G32_BYTES;

    // Deterministic HYST_2 3x-weighted Zipf-1 allocation (proportional to (mult / (rank * cost)))
    // Pre-rank candidates in O(3072) without dynamic allocation using fixed array
    struct Cand { uint32_t score_num; uint32_t layer; uint64_t cost; };
    Cand cands[TOTAL_EXPERTS]{};
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        const uint32_t mult = (l >= LOOP_START && l < LOOP_END) ? HYST2_LOOP_WEIGHT : HYST2_EDGE_WEIGHT;
        const uint64_t c = (l >= 20u) ? cost_l20_23 : cost_l0_19;
        // Scale to 64-bit integer proxy: (mult * 1e9) / ((e+1) * (c / 1024))
        const uint64_t c_kib = c / 1024ULL;
        for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
            const uint32_t idx = l * N_EXPERTS + e;
            cands[idx].score_num = static_cast<uint32_t>((uint64_t(mult) * 1000000000ULL) / (uint64_t(e + 1u) * c_kib));
            cands[idx].layer = l;
            cands[idx].cost = c;
        }
    }
    // Partial greedy threshold search via binary search on score threshold (O(3072 * 32), constexpr-safe!)
    uint32_t lo_s = 0u, hi_s = 2000000u;
    for (int it = 0; it < 26; ++it) {
        const uint32_t mid = lo_s + ((hi_s - lo_s) >> 1);
        uint64_t sum_c = 0ULL;
        for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
            if (cands[i].score_num >= mid) sum_c += cands[i].cost;
        }
        if (sum_c <= p4_budget) hi_s = mid;
        else lo_s = mid + 1u;
    }
    uint64_t used_p4 = 0ULL;
    uint32_t l_cnt[NUM_LAYERS]{};
    uint32_t tot_hot = 0u;
    for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
        if (cands[i].score_num >= hi_s && used_p4 + cands[i].cost <= p4_budget) {
            used_p4 += cands[i].cost;
            l_cnt[cands[i].layer] += 1u;
            tot_hot += 1u;
        }
    }
    // Top up boundary items greedily below hi_s while budget permits
    for (uint32_t d = 1u; d <= 64u && hi_s >= d; ++d) {
        const uint32_t thr_next = hi_s - d;
        for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
            if (cands[i].score_num == thr_next && used_p4 + cands[i].cost <= p4_budget) {
                used_p4 += cands[i].cost;
                l_cnt[cands[i].layer] += 1u;
                tot_hot += 1u;
            }
        }
    }

    lay.off_p4_hot_experts = cur;
    lay.sz_p4_hot_experts = used_p4;
    lay.hot_slots_total = tot_hot;
    lay.hot_slots_prefix = l_cnt[0];
    lay.hot_slots_loop = l_cnt[LOOP_START];
    lay.hot_slots_exit18 = l_cnt[18];
    lay.hot_slots_exit20 = l_cnt[20];
    cur += used_p4;

    lay.off_p5_kv_conv_ring = cur;
    cur += lay.sz_p5_kv_conv_ring;

    lay.off_p7_static_scratch = cur;
    uint64_t s = 0ULL;
    lay.sub_h_cur_f32        = s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_h_tmp_f32        = s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_h_pre_loop_f32   = s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_b_pre_loop_f32   = s; s += align_up_n(4ULL * 16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_prev_h_f32       = s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_prev_b_f32       = s; s += align_up_n(4ULL * 16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_block_states_f32 = s; s += align_up_n(8ULL * 16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_q_f32            = s; s += align_up_n(16ULL * Q_DIM * 4ULL, 256ULL);
    lay.sub_k_f32            = s; s += align_up_n(16ULL * KV_DIM * 4ULL, 256ULL);
    lay.sub_v_f32            = s; s += align_up_n(16ULL * KV_DIM * 4ULL, 256ULL);
    lay.sub_cold_io_slot0_f32= s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_cold_io_slot1_f32= s; s += align_up_n(16ULL * HIDDEN_SIZE * 4ULL, 256ULL);
    lay.sub_x_hm4_i32        = s; s += align_up_n(16ULL * (Q_DIM / 8ULL) * 16ULL, 256ULL);
    lay.sub_x_lo2_i32        = s; s += align_up_n(16ULL * (Q_DIM / 8ULL) * 8ULL, 256ULL);
    lay.sub_x_sc_f32         = s; s += align_up_n(16ULL * (Q_DIM / 32ULL) * 4ULL, 256ULL);
    lay.sub_x_sumq_i32       = s; s += align_up_n(16ULL * (Q_DIM / 32ULL) * 4ULL, 256ULL);
    lay.sub_x_hi_T_f16       = s; s += align_up_n(16ULL * Q_DIM * 2ULL, 256ULL);
    lay.sub_x_lo_T_f16       = s; s += align_up_n(16ULL * Q_DIM * 2ULL, 256ULL);
    lay.sub_logits_f32       = s; s += align_up_n(16ULL * uint64_t(UNPADDED_VOCAB_SIZE) * 4ULL, 256ULL);
    lay.p7_used_bytes        = s;
    cur += lay.sz_p7_static_scratch;

    lay.off_p8_canary = cur;
    cur += lay.sz_p8_canary;

    lay.total_vram_arena_bytes = cur;
    lay.total_vram_with_driver_bytes = cur + drv;
    lay.cold_slots_total = TOTAL_EXPERTS - tot_hot;

    const uint64_t total_exp_wire = 20ULL * N_EXPERTS * cost_l0_19 + 4ULL * N_EXPERTS * cost_l20_23;
    lay.cold_ram_bank_bytes = total_exp_wire - used_p4;
    lay.embed_ram_bytes = EMBED_RAM_PINNED_BYTES;
    lay.total_pinned_ram_bytes = lay.cold_ram_bank_bytes + lay.embed_ram_bytes;
    return lay;
}

// Compile-time verified Arena Configurations
static constexpr SilqingArenaLayout kArenaExit45_T4096 =
    compute_silqing_arena_layout(4096u, WireVariant::EXIT45_PACKED_30BPW, false, true);
static constexpr SilqingArenaLayout kArenaSoA_Collapsed_T1024 =
    compute_silqing_arena_layout(1024u, WireVariant::ZERO_TABLE_SOA_3125BPW, true, true);
static constexpr SilqingArenaLayout kArenaH1_Collapsed_T4096 =
    compute_silqing_arena_layout(4096u, WireVariant::UNIFORM_H1_30BPW, true, true);

static_assert(kArenaExit45_T4096.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Exit45 T=4096 must fit <= 6.2 GiB");
static_assert(kArenaExit45_T4096.hot_slots_total >= HYST2_HOT_SLOTS_TARGET_MIN, "Exit45 T=4096 hot slots >= 1705");
static_assert(kArenaSoA_Collapsed_T1024.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "SoA Collapsed T=1024 must fit <= 6.2 GiB");
static_assert(kArenaSoA_Collapsed_T1024.hot_slots_total >= HYST2_HOT_SLOTS_TARGET_MIN, "SoA Collapsed T=1024 hot slots >= 1705");
static_assert(kArenaH1_Collapsed_T4096.hot_slots_total >= 1800u, "H1 Collapsed T=4096 hot slots >= 1800");
static_assert(kArenaExit45_T4096.p7_used_bytes <= P7_STATIC_SCRATCH_BYTES, "P7 scratch must fit inside 24 MiB");

// ----------------------------------------------------------------------------
// 5. .slqi Descriptor Builder & Fail-Closed Validation
// ----------------------------------------------------------------------------

inline uint32_t compute_slqi_header_crc32(const SilqiHeader& hdr_in) noexcept {
    SilqiHeader hdr = hdr_in;
    hdr.header_crc32 = 0u;
    return crc32_ieee(&hdr, sizeof(hdr));
}

inline ValidationError build_silqi_descriptor_table(
    WireVariant variant,
    uint32_t t_max,
    bool collapse_kv,
    SilqiHeader& hdr,
    std::array<SilqiLayerDesc, NUM_LAYERS>& layers,
    std::vector<SilqiLinearDesc>& linears,
    std::vector<SilqiExpertSlotDesc>& experts,
    uint32_t bos_token_id = 0u,
    bool bos_fail_closed = false
) {
    const SilqingArenaLayout lay = compute_silqing_arena_layout(t_max, variant, collapse_kv, true);
    linears.clear();
    linears.reserve(145u);

    uint64_t w_off = 0ULL;
    uint64_t s_off = 0ULL;
    uint16_t bf16_wo_cnt = 0u;

    auto push_lin = [&](uint16_t l_idx, LinearRole role, uint32_t m, uint16_t k, bool is_bf16) -> int32_t {
        const int32_t idx = static_cast<int32_t>(linears.size());
        SilqiLinearDesc d{};
        d.out_dim = m;
        d.in_dim = k;
        d.layer_idx = l_idx;
        d.role_id = static_cast<uint16_t>(role);
        d.is_bf16 = is_bf16 ? 1u : 0u;
        if (is_bf16) {
            d.words_byte_offset = 0ULL; // Stored in P1 BF16 slab
            d.scales_byte_offset = 0ULL;
            d.group_size = 0u;
            ++bf16_wo_cnt;
        } else {
            d.group_size = static_cast<uint16_t>(GROUP_SIZE_G32);
            d.words_byte_offset = w_off;
            d.scales_byte_offset = s_off;
            w_off += (uint64_t(m) * uint64_t(k)) / 2ULL;
            s_off += (uint64_t(m) * uint64_t(k / GROUP_SIZE_G32)) * sizeof(uint16_t);
        }
        linears.push_back(d);
        return idx;
    };

    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        SilqiLayerDesc& ly = layers[l];
        std::memset(&ly, 0, sizeof(ly));
        ly.layer_idx = l;
        ly.is_full_attn = ((l % 6u) == 5u) ? 1u : 0u;
        ly.is_loop_layer = (l >= LOOP_START && l < LOOP_END) ? 1u : 0u;
        ly.is_exit_45bpw = (l >= 20u && variant != WireVariant::UNIFORM_H1_30BPW) ? 1u : 0u;
        ly.sliding_window = ly.is_full_attn ? 0u : SLIDING_WINDOW;
        ly.is_block_boundary = ((l % N_LAYERS_PER_BLOCK) == 0u) ? 1u : 0u;
        ly.expert_base_idx = l * N_EXPERTS;

        ly.linear_idx[0] = push_lin(static_cast<uint16_t>(l), LinearRole::WQ_DU, Q_DIM, HIDDEN_SIZE, false);
        ly.linear_idx[1] = push_lin(static_cast<uint16_t>(l), LinearRole::WK_DV, KV_DIM, HIDDEN_SIZE, false);
        ly.linear_idx[2] = push_lin(static_cast<uint16_t>(l), LinearRole::WV_DV, KV_DIM, HIDDEN_SIZE, false);
        ly.linear_idx[3] = push_lin(static_cast<uint16_t>(l), LinearRole::WR_DU, REL_DIM, HIDDEN_SIZE, false);
        ly.linear_idx[4] = push_lin(static_cast<uint16_t>(l), LinearRole::GATE_ATTN, Q_DIM, HIDDEN_SIZE, false);
        ly.linear_idx[5] = push_lin(static_cast<uint16_t>(l), LinearRole::WO_UD, HIDDEN_SIZE, Q_DIM, ly.is_loop_layer != 0u);
    }
    push_lin(0xFFFFu, LinearRole::LM_HEAD_G32, UNPADDED_VOCAB_SIZE, HIDDEN_SIZE, false);

    // Populate HYST_2 3x-weighted expert residency table
    experts.clear();
    experts.resize(TOTAL_EXPERTS);
    const uint64_t cost_l0_19 = (variant == WireVariant::ZERO_TABLE_SOA_3125BPW) ? EXPERT_3125BPW_SOA_BYTES : EXPERT_30BPW_BYTES;
    const uint64_t cost_l20_23 = (variant == WireVariant::UNIFORM_H1_30BPW) ? EXPERT_30BPW_BYTES : EXPERT_45BPW_G32_BYTES;
    const uint16_t bpw_l0_19 = (variant == WireVariant::ZERO_TABLE_SOA_3125BPW) ? 3125u : 30u;
    const uint16_t bpw_l20_23 = (variant == WireVariant::UNIFORM_H1_30BPW) ? 30u : 45u;

    struct ExpCand { double score; uint32_t lid; uint32_t eid; uint64_t cost; };
    std::vector<ExpCand> ec;
    ec.reserve(TOTAL_EXPERTS);
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        const double mult = (l >= LOOP_START && l < LOOP_END) ? double(HYST2_LOOP_WEIGHT) : double(HYST2_EDGE_WEIGHT);
        const uint64_t c = (l >= 20u) ? cost_l20_23 : cost_l0_19;
        for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
            ec.push_back({mult / (double(e + 1u) * double(c)), l, e, c});
        }
    }
    std::sort(ec.begin(), ec.end(), [](const ExpCand& a, const ExpCand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.lid != b.lid) return a.lid < b.lid;
        return a.eid < b.eid;
    });

    const uint64_t drv = CUDA_DRIVER_MARGIN_BYTES;
    const uint64_t fixed_vram = SHARED_BACKBONE_VRAM_BYTES + lay.sz_p5_kv_conv_ring + P7_STATIC_SCRATCH_BYTES + P8_CANARY_TELEMETRY_BYTES + drv;
    const uint64_t p4_budget = (MAX_TOTAL_VRAM_CAP_BYTES > fixed_vram) ? (MAX_TOTAL_VRAM_CAP_BYTES - fixed_vram) : 0ULL;

    uint64_t hot_off = 0ULL, cold_off = 0ULL;
    uint32_t hot_idx = 0u, cold_idx = 0u;
    for (const auto& c : ec) {
        SilqiExpertSlotDesc& sd = experts[c.lid * N_EXPERTS + c.eid];
        sd.layer_idx = static_cast<uint16_t>(c.lid);
        sd.expert_id = static_cast<uint16_t>(c.eid);
        sd.bpw_mode = (c.lid >= 20u) ? bpw_l20_23 : bpw_l0_19;
        const uint64_t w13_sz = (c.cost * 2ULL) / 3ULL;
        if (hot_off + c.cost <= p4_budget) {
            sd.is_hot_vram = 1u;
            sd.bank_slot_idx = hot_idx++;
            sd.ontime_steps = HYST2_MIN_ONTIME_STEPS;
            sd.w13_byte_offset = hot_off;
            sd.w2_byte_offset = hot_off + w13_sz;
            hot_off += c.cost;
            layers[c.lid].hot_expert_count += 1u;
        } else {
            sd.is_hot_vram = 0u;
            sd.bank_slot_idx = cold_idx++;
            sd.ontime_steps = 0u;
            sd.w13_byte_offset = cold_off;
            sd.w2_byte_offset = cold_off + w13_sz;
            cold_off += c.cost;
        }
    }

    const uint64_t comp_wire = (variant == WireVariant::ZERO_TABLE_SOA_3125BPW)
        ? SOA_EXPLICIT_G128_COMPUTE_WIRE_BYTES
        : ((variant == WireVariant::EXIT45_PACKED_30BPW)
            ? CANONICAL_EXIT45_COMPUTE_WIRE_BYTES
            : (CANONICAL_H1_BASE_TEXT_WIRE_BYTES - EMBED_RAM_PINNED_BYTES));

    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SLQI_MAGIC;
    hdr.version = SLQI_VERSION;
    hdr.eos_token_id = EOS_TOKEN_ID;
    hdr.bos_token_id = bos_token_id;
    hdr.bos_fail_closed = bos_fail_closed ? 1u : 0u;
    hdr.unpadded_vocab_size = UNPADDED_VOCAB_SIZE;
    hdr.padded_vocab_size = PADDED_VOCAB_SIZE;
    hdr.hidden_size = static_cast<uint16_t>(HIDDEN_SIZE);
    hdr.num_layers = static_cast<uint16_t>(NUM_LAYERS);
    hdr.loop_start = static_cast<uint16_t>(LOOP_START);
    hdr.loop_end = static_cast<uint16_t>(LOOP_END);
    hdr.loop_passes_base = static_cast<uint16_t>(LOOP_PASSES_BASE);
    hdr.max_loop_passes = static_cast<uint16_t>(MAX_LOOP_PASSES);
    hdr.num_experts = static_cast<uint16_t>(N_EXPERTS);
    hdr.top_k_experts = static_cast<uint16_t>(TOP_K_EXPERTS);
    hdr.moe_inter = static_cast<uint16_t>(MOE_INTER);
    hdr.loop_168_bf16_kept = LOOP_168_BF16_TENSORS;
    hdr.wire_variant = static_cast<uint32_t>(variant);
    hdr.num_linears = static_cast<uint32_t>(linears.size());
    hdr.num_expert_slots = TOTAL_EXPERTS;
    hdr.hot_expert_slots = hot_idx;
    hdr.cold_expert_slots = cold_idx;
    hdr.compute_wire_bytes = comp_wire;
    hdr.text_wire_bytes = comp_wire + EMBED_RAM_PINNED_BYTES;
    hdr.shared_backbone_bytes = SHARED_BACKBONE_VRAM_BYTES;
    hdr.hot_bank_vram_bytes = hot_off;
    hdr.cold_bank_ram_bytes = cold_off;
    hdr.small_backbone_bytes = SMALL_BACKBONE_EXACT_BYTES;
    hdr.flags = collapse_kv ? 1u : 0u;
    hdr.header_crc32 = compute_slqi_header_crc32(hdr);
    (void)bf16_wo_cnt;
    return ValidationError::OK;
}

inline ValidationError validate_slqi_runtime_contract(
    const SilqiHeader& hdr,
    const std::array<SilqiLayerDesc, NUM_LAYERS>& layers,
    const std::vector<SilqiLinearDesc>& linears,
    const std::vector<SilqiExpertSlotDesc>& experts,
    const uint32_t* tokens,
    size_t n_tokens,
    uint32_t t_max,
    bool require_crc32 = true
) noexcept {
    if (hdr.magic != SLQI_MAGIC) return ValidationError::ERR_BAD_MAGIC;
    if (hdr.version != SLQI_VERSION) return ValidationError::ERR_BAD_VERSION;
    if (hdr.eos_token_id != EOS_TOKEN_ID) return ValidationError::ERR_BAD_TOPOLOGY;
    if (tokens == nullptr || n_tokens == 0u) return ValidationError::ERR_EMPTY_TOKENS;
    if (hdr.bos_fail_closed != 0u && tokens[0] != hdr.bos_token_id) {
        return ValidationError::ERR_BAD_BOS_POLICY;
    }
    for (size_t i = 0u; i < n_tokens; ++i) {
        if (tokens[i] >= hdr.unpadded_vocab_size) return ValidationError::ERR_BAD_TOKEN_ID;
    }
    if (hdr.hidden_size != HIDDEN_SIZE || hdr.num_layers != NUM_LAYERS ||
        hdr.loop_start != LOOP_START || hdr.loop_end != LOOP_END ||
        hdr.num_experts != N_EXPERTS || hdr.top_k_experts != TOP_K_EXPERTS ||
        hdr.moe_inter != MOE_INTER || hdr.loop_168_bf16_kept != LOOP_168_BF16_TENSORS ||
        hdr.shared_backbone_bytes != SHARED_BACKBONE_VRAM_BYTES ||
        hdr.small_backbone_bytes != SMALL_BACKBONE_EXACT_BYTES) {
        return ValidationError::ERR_BAD_TOPOLOGY;
    }
    if (require_crc32 && hdr.header_crc32 == 0u) return ValidationError::ERR_BAD_CRC32;
    if (hdr.header_crc32 != 0u && hdr.header_crc32 != compute_slqi_header_crc32(hdr)) {
        return ValidationError::ERR_BAD_CRC32;
    }
    if (linears.size() != 145u || hdr.num_linears != 145u) return ValidationError::ERR_BAD_LINEAR_COUNT;
    if (experts.size() != TOTAL_EXPERTS || hdr.num_expert_slots != TOTAL_EXPERTS ||
        hdr.hot_expert_slots + hdr.cold_expert_slots != TOTAL_EXPERTS) {
        return ValidationError::ERR_BAD_EXPERT_SLOTS;
    }

    const bool collapse_kv = (hdr.flags & 1u) != 0u;
    const uint32_t n_full_kv = collapse_kv ? 4u : 8u;
    const uint32_t n_slid_kv = collapse_kv ? 20u : 40u;
    const uint64_t kv_per_tok = 2ULL * uint64_t(KV_DIM) * 2ULL; // .slqi pack header contract (4096 B/tok BF16; runtime trims P4 for FP32 KV)
    const uint64_t sl_len = (t_max < SLIDING_WINDOW) ? uint64_t(t_max) : uint64_t(SLIDING_WINDOW);
    const uint64_t conv_bytes = 48ULL * (2ULL * KV_DIM + 2ULL * HIDDEN_SIZE) * (SCONV_K - 1u) * 4ULL;
    const uint64_t sz_p5 = uint64_t(n_full_kv) * uint64_t(t_max) * kv_per_tok +
                           uint64_t(n_slid_kv) * sl_len * kv_per_tok + conv_bytes;
    const uint64_t total_vram = hdr.shared_backbone_bytes + hdr.hot_bank_vram_bytes +
                                sz_p5 + P7_STATIC_SCRATCH_BYTES + P8_CANARY_TELEMETRY_BYTES +
                                CUDA_DRIVER_MARGIN_BYTES;
    if (total_vram > MAX_TOTAL_VRAM_CAP_BYTES) return ValidationError::ERR_VRAM_EXCEEDS_CAP;

    uint32_t bf16_wo_seen = 0u;
    std::array<uint8_t, 145> lin_seen{};
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        const auto& ly = layers[l];
        if (ly.layer_idx != l) return ValidationError::ERR_BAD_TOPOLOGY;
        if ((ly.is_full_attn != 0u) != ((l % 6u) == 5u)) return ValidationError::ERR_BAD_TOPOLOGY;
        if ((ly.is_loop_layer != 0u) != (l >= LOOP_START && l < LOOP_END)) return ValidationError::ERR_BAD_TOPOLOGY;
        for (int r = 0; r < 6; ++r) {
            const int32_t idx = ly.linear_idx[r];
            if (idx < 0 || idx >= 144 || lin_seen[static_cast<size_t>(idx)] != 0u) {
                return ValidationError::ERR_BAD_LINEAR_COUNT;
            }
            lin_seen[static_cast<size_t>(idx)] = 1u;
            const auto& ld = linears[static_cast<size_t>(idx)];
            if (ld.layer_idx != l || ld.role_id != static_cast<uint16_t>(r)) return ValidationError::ERR_BAD_TOPOLOGY;
            if (r == 5 && ly.is_loop_layer != 0u) {
                if (ld.is_bf16 != 1u) return ValidationError::ERR_BAD_TOPOLOGY;
                ++bf16_wo_seen;
            }
        }
    }
    if (bf16_wo_seen != LOOP_NUM_LAYERS) return ValidationError::ERR_BAD_TOPOLOGY;

    // Check disjoint quantized linear spans
    if (linears[144].role_id != static_cast<uint16_t>(LinearRole::LM_HEAD_G32) ||
        linears[144].layer_idx != 0xFFFFu ||
        linears[144].out_dim != UNPADDED_VOCAB_SIZE ||
        linears[144].in_dim != HIDDEN_SIZE) {
        return ValidationError::ERR_BAD_TOPOLOGY;
    }
    std::vector<std::pair<uint64_t, uint64_t>> w_spans, s_spans;
    for (const auto& ld : linears) {
        if (ld.is_bf16 != 0u) continue;
        const uint64_t out_d = static_cast<uint64_t>(ld.out_dim);
        if (out_d == 0ULL || ld.in_dim == 0u || (ld.in_dim % 32u) != 0u || ld.group_size == 0u) {
            return ValidationError::ERR_BAD_DIMS;
        }
        const uint64_t wb = (out_d * ld.in_dim) / 2ULL;
        const uint64_t sb = (out_d * (ld.in_dim / ld.group_size)) * 2ULL;
        w_spans.push_back({ld.words_byte_offset, ld.words_byte_offset + wb});
        s_spans.push_back({ld.scales_byte_offset, ld.scales_byte_offset + sb});
    }
    auto check_disjoint = [](std::vector<std::pair<uint64_t, uint64_t>>& sp) {
        std::sort(sp.begin(), sp.end());
        for (size_t i = 1u; i < sp.size(); ++i) {
            if (sp[i].first < sp[i - 1u].second) return false;
        }
        return true;
    };
    if (!check_disjoint(w_spans) || !check_disjoint(s_spans)) return ValidationError::ERR_BAD_WIRE_BYTES;

    uint32_t hot_cnt = 0u, cold_cnt = 0u;
    for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
        const auto& ex = experts[i];
        if (ex.layer_idx != (i / N_EXPERTS) || ex.expert_id != (i % N_EXPERTS)) {
            return ValidationError::ERR_BAD_EXPERT_SLOTS;
        }
        if (ex.is_hot_vram) ++hot_cnt;
        else ++cold_cnt;
    }
    if (hot_cnt != hdr.hot_expert_slots || cold_cnt != hdr.cold_expert_slots) {
        return ValidationError::ERR_BAD_EXPERT_SLOTS;
    }
    return ValidationError::OK;
}

// ----------------------------------------------------------------------------
// 6. Pure-CPU 0-ULP Canonical Tree Reductions, SECDED, IRIS, & 3/4.5bpw Packing
// ----------------------------------------------------------------------------

inline float canonical_tree_reduce_128_cpu(const float* xs) noexcept {
    float warps[4]{};
    for (int w = 0; w < 4; ++w) {
        float lane[32]{};
        for (int i = 0; i < 32; ++i) lane[i] = xs[w * 32 + i];
        for (int stride = 1; stride <= 16; stride <<= 1) {
            float nxt[32]{};
            for (int i = 0; i < 32; ++i) nxt[i] = lane[i] + lane[i ^ stride];
            for (int i = 0; i < 32; ++i) lane[i] = nxt[i];
        }
        warps[w] = lane[0];
    }
    return (warps[0] + warps[1]) + (warps[2] + warps[3]);
}

inline float canonical_tree_sum_block128_f32(const float* data, size_t n) {
    if (n == 0u || data == nullptr) return 0.0f;
    const size_t n_blocks = (n + 127u) / 128u;
    if (n_blocks <= 128u) {
        float outer[128]{};
        for (size_t b = 0u; b < n_blocks; ++b) {
            float tile[128]{};
            const size_t base = b * 128u;
            const size_t lim = (base + 128u <= n) ? 128u : (n - base);
            for (size_t t = 0u; t < lim; ++t) tile[t] = data[base + t];
            outer[b] = canonical_tree_reduce_128_cpu(tile);
        }
        return canonical_tree_reduce_128_cpu(outer);
    }
    std::vector<float> outer_vec(n_blocks, 0.0f);
    for (size_t b = 0u; b < n_blocks; ++b) {
        float tile[128]{};
        const size_t base = b * 128u;
        const size_t lim = (base + 128u <= n) ? 128u : (n - base);
        for (size_t t = 0u; t < lim; ++t) tile[t] = data[base + t];
        outer_vec[b] = canonical_tree_reduce_128_cpu(tile);
    }
    return canonical_tree_sum_block128_f32(outer_vec.data(), n_blocks);
}

inline void canonical_tree_rmsnorm_f32(
    const float* x,
    const float* gamma,
    float* out,
    size_t d_model,
    float eps = RMS_NORM_EPS
) {
    if (d_model == 0u) return;
    std::vector<float> sq(d_model, 0.0f);
    for (size_t i = 0u; i < d_model; ++i) sq[i] = x[i] * x[i];
    const float sum_sq = canonical_tree_sum_block128_f32(sq.data(), d_model);
    const float inv_rms = float(1.0 / std::sqrt(double(sum_sq) / double(d_model) + double(eps)));
    for (size_t i = 0u; i < d_model; ++i) {
        out[i] = (x[i] * inv_rms) * (gamma != nullptr ? gamma[i] : 1.0f);
    }
}

inline uint32_t secded_syn_u16_cpu(uint16_t odd16) noexcept {
    const uint32_t x = static_cast<uint32_t>(odd16);
    const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(x & 0xFFFFu)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__builtin_popcount(x & 0xAAAAu)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__builtin_popcount(x & 0xCCCCu)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__builtin_popcount(x & 0xF0F0u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__builtin_popcount(x & 0xFF00u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

inline uint32_t secded_syn_w64_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    const uint32_t px = (w0 ^ w1) & 0x11111111u;
    const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(px)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__builtin_popcount(px & 0x10101010u)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__builtin_popcount(px & 0x11001100u)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__builtin_popcount(px & 0x11110000u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__builtin_popcount(w1 & 0x11111111u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

inline uint64_t encode_secded_w64_cpu(uint64_t w64) noexcept {
    uint32_t w0 = static_cast<uint32_t>(w64);
    uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    auto nib_bit0 = [](uint32_t word, int idx) -> uint32_t { return (word >> (4 * idx)) & 1u; };
    auto set_nib_bit0 = [](uint32_t& word, int idx, uint32_t b) {
        const uint32_t shift = static_cast<uint32_t>(4 * idx);
        if ((word & (1u << shift)) != (b << shift)) {
            int32_t nib = static_cast<int32_t>((word >> shift) & 0xFu);
            int32_t sv = (nib << 28) >> 28;
            sv = (sv < 7) ? (sv + 1) : (sv - 1);
            word = (word & ~(0xFu << shift)) | (static_cast<uint32_t>(sv & 0xF) << shift);
        }
    };
    uint32_t s3_rest = 0u;
    for (int i = 1; i < 8; ++i) s3_rest ^= nib_bit0(w1, i);
    set_nib_bit0(w1, 0, s3_rest);
    auto px_bit = [&](int i) -> uint32_t { return nib_bit0(w0, i) ^ nib_bit0(w1, i); };
    set_nib_bit0(w0, 4, nib_bit0(w1, 4) ^ px_bit(5) ^ px_bit(6) ^ px_bit(7));
    set_nib_bit0(w0, 2, nib_bit0(w1, 2) ^ px_bit(3) ^ px_bit(6) ^ px_bit(7));
    set_nib_bit0(w0, 1, nib_bit0(w1, 1) ^ px_bit(3) ^ px_bit(5) ^ px_bit(7));
    uint32_t target_b0 = nib_bit0(w1, 0);
    for (int i = 1; i < 8; ++i) target_b0 ^= px_bit(i);
    set_nib_bit0(w0, 0, target_b0);
    return static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
}

// Enforce [16, 11, 4] Extended Hamming SECDED on 16 signed 3-bit integers y in [-4, 3]
inline void encode_secded_i3_16_cpu(int8_t y16[16]) noexcept {
    auto flip_pos = [&](int idx) {
        int v = static_cast<int>(y16[idx]);
        v = (v < 3) ? (v + 1) : (v - 1);
        y16[idx] = static_cast<int8_t>(v);
    };
    static constexpr int kPPos[4] = {1, 2, 4, 8};
    static constexpr int kPIdx[4][7] = {
        {3, 5, 7, 9, 11, 13, 15},
        {3, 6, 7, 10, 11, 14, 15},
        {5, 6, 7, 12, 13, 14, 15},
        {9, 10, 11, 12, 13, 14, 15},
    };
    for (int p = 0; p < 4; ++p) {
        int req = 0;
        for (int k = 0; k < 7; ++k) req ^= (static_cast<int>(y16[kPIdx[p][k]]) & 1);
        if ((static_cast<int>(y16[kPPos[p]]) & 1) != req) flip_pos(kPPos[p]);
    }
    int req0 = 0;
    for (int j = 1; j < 16; ++j) req0 ^= (static_cast<int>(y16[j]) & 1);
    if ((static_cast<int>(y16[0]) & 1) != req0) flip_pos(0);
}

// Pack 128 signed 3-bit A_16 integers y[128] in [-4, 3] into 48 B bit-planed [p0(16B), p1(16B), p2(16B)]
inline void pack_3bit_128_planes(const int8_t y128[128], uint8_t out48[48]) noexcept {
    std::memset(out48, 0, 48u);
    for (int i = 0; i < 128; ++i) {
        const uint32_t bits = static_cast<uint32_t>(y128[i]) & 0x7u;
        const int byte_i = i >> 3;
        const int bit_i = i & 7;
        out48[0u + byte_i]  |= static_cast<uint8_t>((bits & 1u) << bit_i);
        out48[16u + byte_i] |= static_cast<uint8_t>(((bits >> 1) & 1u) << bit_i);
        out48[32u + byte_i] |= static_cast<uint8_t>(((bits >> 2) & 1u) << bit_i);
    }
}

inline uint32_t iris_mix_word_cpu(uint32_t state, uint32_t word) noexcept {
    uint32_t x = state ^ (word + IRIS_WEYL_MIX + (state << 6) + (state >> 2));
    x ^= (x >> 16);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16);
    return x;
}

inline WatchdogAction evaluate_canary_watchdog(
    const HoloSphereRazorCanary64& canary,
    uint32_t expected_iris_crc,
    bool check_iris
) noexcept {
    if (canary.poisoned_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (canary.ded_count_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (check_iris && canary.iris_runtime_crc_u32 != expected_iris_crc) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    if (canary.iris_mismatch_count_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (canary.refusal_work_count_u32 > 0u) return WatchdogAction::REFUSAL_WORK_EXHAUSTED;
    return WatchdogAction::CONTINUE;
}

inline uint32_t float_bits_u32(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float fp16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; --e; }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_cpu(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mant = bits & 0x007FFFFFu;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu);
    if (exp == 255) {
        return static_cast<uint16_t>(sign | (mant != 0u ? (0x7E00u | (mant >> 13)) : 0x7C00u));
    }
    int32_t ne = exp - 127 + 15;
    if (ne >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - ne);
        uint32_t hm = mant >> sh;
        const uint32_t rem = mant & ((1u << sh) - 1u);
        const uint32_t mid = 1u << (sh - 1u);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x0400u) { hm = 0u; ++ne; if (ne >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ne) << 10) | hm);
}

// ----------------------------------------------------------------------------
// 7. Woodbury 8x8, Cayley-Damped Loop Recurrence, Riccati Adaptive Halting, HYST_2
// ----------------------------------------------------------------------------

inline bool invert_8x8_cpu(const float M_in[64], float inv_out[64]) noexcept {
    double a[8][16]{};
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            a[r][c] = static_cast<double>(M_in[r * 8 + c]);
            a[r][c + 8] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double best = std::fabs(a[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double v = std::fabs(a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 16; ++c) std::swap(a[col][c], a[piv][c]);
        }
        const double inv_d = 1.0 / a[col][col];
        for (int c = 0; c < 16; ++c) a[col][c] *= inv_d;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = 0; c < 16; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            inv_out[r * 8 + c] = static_cast<float>(a[r][c + 8]);
    return true;
}

inline void cayley_woodbury_apply_cpu(
    float* h_io,
    const float* U8,
    const float* V8,
    const float c_wb_inv[64],
    float alpha,
    int dim
) {
    float z[8]{}, y[8]{};
    for (int r = 0; r < 8; ++r) {
        std::vector<float> prod(static_cast<size_t>(dim), 0.0f);
        for (int d = 0; d < dim; ++d) prod[static_cast<size_t>(d)] = V8[static_cast<size_t>(r) * dim + d] * h_io[d];
        z[r] = canonical_tree_sum_block128_f32(prod.data(), static_cast<size_t>(dim));
    }
    for (int r = 0; r < 8; ++r) {
        float s = 0.0f;
        for (int c = 0; c < 8; ++c) s += c_wb_inv[r * 8 + c] * z[c];
        y[r] = s;
    }
    for (int d = 0; d < dim; ++d) {
        float delta = 0.0f;
        for (int r = 0; r < 8; ++r) delta += U8[static_cast<size_t>(r) * dim + d] * y[r];
        h_io[d] += alpha * delta;
    }
}

inline float dual_axis_euler_beta(uint32_t pass_idx, float gamma_damp = 0.65f) noexcept {
    if (pass_idx <= 3u) return 1.0f;
    const float pow_g = std::pow(gamma_damp, static_cast<float>(pass_idx - 3u));
    return DUAL_AXIS_BETA_MIN + (1.0f - DUAL_AXIS_BETA_MIN) * pow_g;
}

inline float softcapped_swiglu_f32_cpu(float g, float u) noexcept {
    const float sg = MLP_GATE_SOFTCAP * std::tanh(g / MLP_GATE_SOFTCAP);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float su = MLP_UP_SOFTCAP * std::tanh(u / MLP_UP_SOFTCAP);
    return sg * sig * su;
}

inline ValidationError evaluate_riccati_adaptive_halt(
    const float* prev_exit,
    const float* cur_exit,
    const float* prev_delta,
    size_t dim,
    uint32_t pass_idx,
    float tau_halt,
    double& out_rho_hat,
    float& out_step_ratio,
    float& out_cos,
    bool& out_should_halt
) {
    out_should_halt = false;
    if (pass_idx < MIN_LOOP_PASSES || pass_idx > MAX_LOOP_PASSES) return ValidationError::ERR_LOOP_K_INVALID;
    if (prev_exit == nullptr || cur_exit == nullptr || dim == 0u) return ValidationError::ERR_BAD_DIMS;
    if (pass_idx >= 3u && prev_delta == nullptr) return ValidationError::ERR_BAD_DIMS;

    std::vector<float> sq_prev(dim), sq_cur(dim), sq_diff(dim), dot_pc(dim), sq_pdelta(dim);
    for (size_t i = 0u; i < dim; ++i) {
        const float a = prev_exit[i];
        const float b = cur_exit[i];
        if (!std::isfinite(a) || !std::isfinite(b)) return ValidationError::ERR_NONFINITE;
        const float d = b - a;
        sq_prev[i] = a * a;
        sq_cur[i] = b * b;
        sq_diff[i] = d * d;
        dot_pc[i] = a * b;
        if (prev_delta != nullptr) {
            if (!std::isfinite(prev_delta[i])) return ValidationError::ERR_NONFINITE;
            sq_pdelta[i] = prev_delta[i] * prev_delta[i];
        }
    }
    const float n_prev = std::sqrt(canonical_tree_sum_block128_f32(sq_prev.data(), dim));
    const float n_cur = std::sqrt(canonical_tree_sum_block128_f32(sq_cur.data(), dim));
    const float n_diff = std::sqrt(canonical_tree_sum_block128_f32(sq_diff.data(), dim));
    const float dot_val = canonical_tree_sum_block128_f32(dot_pc.data(), dim);

    out_step_ratio = n_diff / (n_prev + 1.0e-6f);
    if (n_prev > 0.0f && n_cur > 0.0f) {
        double raw = static_cast<double>(dot_val) / (static_cast<double>(n_prev) * static_cast<double>(n_cur));
        if (raw > 1.0) raw = 1.0;
        if (raw < -1.0) raw = -1.0;
        out_cos = static_cast<float>(raw);
    } else if (n_prev == 0.0f && n_cur == 0.0f) {
        out_cos = 1.0f;
    } else {
        out_cos = 0.0f;
    }

    out_rho_hat = 0.0;
    if (prev_delta != nullptr) {
        const float n_pd = std::sqrt(canonical_tree_sum_block128_f32(sq_pdelta.data(), dim));
        if (n_pd > 1.0e-12f) out_rho_hat = static_cast<double>(n_diff) / static_cast<double>(n_pd);
        else if (n_diff <= 1.0e-12f) out_rho_hat = 0.0;
        else return ValidationError::ERR_RICCATI_RHO_GE_LIMIT;

        if (!std::isfinite(out_rho_hat) || out_rho_hat >= RICCATI_RHO_MAX) {
            return ValidationError::ERR_RICCATI_RHO_GE_LIMIT;
        }
    }
    if (!std::isfinite(out_cos) || !std::isfinite(out_step_ratio) ||
        out_step_ratio >= S164_STEP_RATIO_MAX || out_cos < EXIT_COS_MIN) {
        return ValidationError::ERR_S164_STEP_DIVERGENCE;
    }
    if (pass_idx == MAX_LOOP_PASSES) {
        out_should_halt = true;
    } else if (pass_idx >= 2u && out_step_ratio < tau_halt && out_rho_hat < RICCATI_RHO_STAR && out_cos >= 0.92f) {
        out_should_halt = true;
    }
    return ValidationError::OK;
}

// Cold-expert batch crossover dispatch (B < B* -> AVX-512 CPU, B >= B* -> GPU MMA)
constexpr bool dispatch_cold_to_avx512(uint32_t batch_size, bool is_exit_45bpw) noexcept {
    const uint32_t b_star = is_exit_45bpw ? B_STAR_COLD_L20_23_45BPW : B_STAR_COLD_L0_19_3BPW;
    return batch_size < b_star;
}

// Monna 2^7 = 128 ultrametric 2-adic bit-reversal & dyadic ball index
constexpr uint32_t monna7_u32(uint32_t e) noexcept {
    uint32_t r = 0u;
    for (uint32_t b = 0u; b < 7u; ++b) {
        if (((e >> b) & 1u) != 0u) r |= (1u << (6u - b));
    }
    return r;
}

constexpr uint32_t monna_ball_idx(uint32_t e) noexcept {
    return monna7_u32(e & 127u) >> 3u;
}

// Stage-2 + V2 contractive Riccati-Cayley extrapolation damper on p >= 3
// At p == 3 (contract_keep_scale == 1.0, rho_total_guard == 0.0): preserves d_keep 1.0x and
// projects perpendicular Woodbury correction strictly out of Q_keep (S97 zero-leak <= 1e-6).
// At p >= 4: contracts keep+perp by contract_keep_scale and total-step rho_total_guard < 0.618.
inline void apply_riccati_cayley_extrapolation_f32(
    const float* h_prev,
    const float* f_raw,
    const float* prev_delta,
    const float* q_keep_col64, // [dim, rank_keep] row-major orthonormal basis (or nullptr => identity)
    const float* u8,           // [dim, 8] or nullptr
    const float* v8,           // [dim, 8] or nullptr
    const float* inv64,        // [8, 8] or nullptr
    float* h_next_out,
    size_t dim,
    uint32_t rank_keep,
    float eta_p,
    float alpha_cay,
    float rho_guard,
    float contract_keep_scale = 1.0f,
    float rho_total_guard = 0.0f
) noexcept {
    std::vector<float> delta(dim), proj(dim, 0.0f), d_keep(dim, 0.0f), cand_perp(dim, 0.0f), sq_proj(dim), sq_pd(dim);
    for (size_t i = 0u; i < dim; ++i) {
        delta[i] = f_raw[i] - h_prev[i];
        proj[i] = delta[i];
        sq_pd[i] = (prev_delta != nullptr) ? (prev_delta[i] * prev_delta[i]) : 0.0f;
    }
    auto project_out_qkeep = [&](std::vector<float>& vec) {
        if (q_keep_col64 == nullptr || rank_keep == 0u) return;
        for (int gs = 0; gs < 2; ++gs) {
            std::vector<double> coeffs(rank_keep, 0.0);
            for (uint32_t r = 0u; r < rank_keep; ++r) {
                double acc = 0.0;
                for (size_t i = 0u; i < dim; ++i) acc += double(q_keep_col64[i * rank_keep + r]) * double(vec[i]);
                coeffs[r] = acc;
            }
            for (size_t i = 0u; i < dim; ++i) {
                double sub = 0.0;
                for (uint32_t r = 0u; r < rank_keep; ++r) sub += double(q_keep_col64[i * rank_keep + r]) * coeffs[r];
                vec[i] = static_cast<float>(double(vec[i]) - sub);
            }
        }
    };
    project_out_qkeep(proj);
    for (size_t i = 0u; i < dim; ++i) d_keep[i] = delta[i] - proj[i];
    for (size_t i = 0u; i < dim; ++i) sq_proj[i] = proj[i] * proj[i];
    const float n_proj = std::sqrt(canonical_tree_sum_block128_f32(sq_proj.data(), dim));
    const float n_pd = (prev_delta != nullptr) ? std::sqrt(canonical_tree_sum_block128_f32(sq_pd.data(), dim)) : 0.0f;
    float scale = eta_p;
    if (prev_delta != nullptr && rho_guard > 0.0f) {
        const float max_step = rho_guard * n_pd;
        if (n_proj > 1.0e-12f && (scale * n_proj) > max_step) {
            scale = max_step / n_proj;
        }
    }
    if (u8 != nullptr && v8 != nullptr && inv64 != nullptr && alpha_cay != 0.0f) {
        double vTx[8]{};
        for (uint32_t j = 0u; j < WOODBURY_RANK; ++j) {
            for (size_t i = 0u; i < dim; ++i) vTx[j] += double(v8[i * WOODBURY_RANK + j]) * double(proj[i]);
        }
        double inv_vTx[8]{};
        for (uint32_t r = 0u; r < WOODBURY_RANK; ++r) {
            for (uint32_t c = 0u; c < WOODBURY_RANK; ++c) inv_vTx[r] += double(inv64[r * WOODBURY_RANK + c]) * vTx[c];
        }
        for (size_t i = 0u; i < dim; ++i) {
            double corr = 0.0;
            for (uint32_t j = 0u; j < WOODBURY_RANK; ++j) corr += double(u8[i * WOODBURY_RANK + j]) * inv_vTx[j];
            cand_perp[i] = static_cast<float>(double(scale) * (double(proj[i]) - double(alpha_cay) * corr));
        }
    } else {
        for (size_t i = 0u; i < dim; ++i) cand_perp[i] = scale * proj[i];
    }
    project_out_qkeep(cand_perp);
    std::vector<float> step_vec(dim, 0.0f), sq_step(dim, 0.0f);
    for (size_t i = 0u; i < dim; ++i) {
        step_vec[i] = contract_keep_scale * d_keep[i] + cand_perp[i];
        sq_step[i] = step_vec[i] * step_vec[i];
    }
    float total_sc = 1.0f;
    if (prev_delta != nullptr && rho_total_guard > 0.0f) {
        const float n_step = std::sqrt(canonical_tree_sum_block128_f32(sq_step.data(), dim));
        if (n_step > 1.0e-12f && n_step > rho_total_guard * n_pd) {
            total_sc = (rho_total_guard * n_pd) / n_step;
        }
    }
    for (size_t i = 0u; i < dim; ++i) h_next_out[i] = h_prev[i] + total_sc * step_vec[i];
}

// V2 Carry-free SWAR two's-complement negation for 8 packed bytes strictly in [1..127] (selftest-contract-only helper; runtime dpbusd handles full signed INT8 including 0x00)
constexpr bool swar127_in_domain_u64(uint64_t packed_bytes) noexcept {
    return ((packed_bytes & 0x8080808080808080ULL) == 0ULL) &&
           (((packed_bytes - 0x0101010101010101ULL) & (~packed_bytes) & 0x8080808080808080ULL) == 0ULL);
}

constexpr uint64_t swar_negate_u64_127(uint64_t packed_bytes) noexcept {
    if (!swar127_in_domain_u64(packed_bytes)) return 0ULL;
    return (~packed_bytes) + 0x0101010101010101ULL;
}

constexpr bool swar_negate_u64_127_checked(uint64_t packed_bytes, uint64_t& out) noexcept {
    if (!swar127_in_domain_u64(packed_bytes)) {
        out = 0ULL;
        return false;
    }
    out = (~packed_bytes) + 0x0101010101010101ULL;
    return true;
}

// V2 ClassLRU continuous exponential CRF(half_life=128) per-step decay used at runtime in begin_hyst2_layer()
inline double crf_decay_rate(uint32_t half_life = 128u) noexcept {
    return std::exp(-0.6931471805599453 / static_cast<double>(half_life > 0u ? half_life : 128u));
}

// Selftest-contract-only discrete 8-tier CRF curve (age_steps >> 6); runtime begin_hyst2_layer() applies crf_decay_rate(128u) directly
constexpr double crf_8tier_mult(uint32_t age_steps) noexcept {
    constexpr double kTiers[8] = {
        1.0, 0.7071067811865476, 0.5, 0.3535533905932738,
        0.25, 0.1767766952966369, 0.125, 0.08838834764831845
    };
    // 2^(-tier/2) steps: tier = age_steps >> 6 aligns half-life 128 with tier=2 (0.5)
    const uint32_t tier = (age_steps >> 6) < 7u ? (age_steps >> 6) : 7u;
    return kTiers[tier];
}

// Non-tautological physical HYST_2 Kirchhoff & arena conservation audit
template <size_t Layers, size_t Experts>
inline uint64_t verify_hyst2_kirchhoff_invariants(
    const bool (&is_hot)[Layers][Experts],
    const int32_t (&eid_to_slot)[Layers][Experts],
    const uint16_t (&hot_slot_eid)[Layers][Experts],
    const uint64_t (&hot_slot_vram_off)[Layers][Experts],
    const uint64_t (&host_exp_sz)[Layers][Experts],
    const uint32_t (&hot_cap)[Layers],
    uint32_t expected_total_hot,
    uint64_t p4_vram_budget
) noexcept {
    uint64_t violations = 0ULL;
    uint64_t counted_hot = 0ULL;
    struct VramSpan { uint64_t off; uint64_t end; };
    std::vector<VramSpan> spans;
    spans.reserve(expected_total_hot + 16u);
    for (size_t l = 0u; l < Layers; ++l) {
        const uint32_t cap = hot_cap[l];
        if (cap > Experts) {
            ++violations;
            continue;
        }
        uint32_t layer_hot = 0u;
        for (size_t e = 0u; e < Experts; ++e) {
            if (is_hot[l][e]) {
                ++layer_hot;
                const int32_t slot = eid_to_slot[l][e];
                if (slot < 0 || static_cast<uint32_t>(slot) >= cap ||
                    hot_slot_eid[l][slot] != static_cast<uint16_t>(e)) {
                    ++violations;
                }
            } else if (eid_to_slot[l][e] != -1) {
                ++violations;
            }
        }
        if (layer_hot != cap) ++violations;
        for (uint32_t s = 0u; s < cap; ++s) {
            const uint16_t eid = hot_slot_eid[l][s];
            if (eid >= Experts || !is_hot[l][eid] || eid_to_slot[l][eid] != static_cast<int32_t>(s)) {
                ++violations;
                continue;
            }
            const uint64_t sz = host_exp_sz[l][eid];
            const uint64_t off = hot_slot_vram_off[l][s];
            if (sz == 0ULL || off > p4_vram_budget || sz > p4_vram_budget - off) {
                ++violations;
            } else {
                spans.push_back({off, off + sz});
            }
        }
        counted_hot += layer_hot;
    }
    if (counted_hot != static_cast<uint64_t>(expected_total_hot)) {
        ++violations;
    }
    std::sort(spans.begin(), spans.end(), [](const VramSpan& a, const VramSpan& b) {
        if (a.off != b.off) return a.off < b.off;
        return a.end < b.end;
    });
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].off < spans[i - 1u].end) {
            ++violations;
        }
    }
    return violations;
}

// V2 LoopCD-Hidden pre-coda extrapolation with Goodfire outlier-channel FP32 guard
inline void loopcd_hidden_extrap_cpu(
    const float* h_prev,
    const float* h_cur,
    float* h_out,
    size_t dim,
    float omega,
    float outlier_rms_thresh = 8.0f
) {
    if (omega == 0.0f) {
        std::memcpy(h_out, h_cur, dim * sizeof(float));
        return;
    }
    std::vector<float> sq(dim);
    for (size_t i = 0u; i < dim; ++i) sq[i] = h_cur[i] * h_cur[i];
    const float rms = std::sqrt(canonical_tree_sum_block128_f32(sq.data(), dim) / static_cast<float>(dim) + RMS_NORM_EPS);
    const float lim = (outlier_rms_thresh > 0.0f) ? (outlier_rms_thresh * rms) : 1.0e30f;
    for (size_t i = 0u; i < dim; ++i) {
        const float d = (std::fabs(h_cur[i]) > lim) ? 0.0f : (h_cur[i] - h_prev[i]);
        h_out[i] = h_cur[i] + omega * d;
    }
}

// ----------------------------------------------------------------------------
// Silqing 2.0: Full-128D H_8 x Had.16.3 Quantized KV Ring Layout
// ----------------------------------------------------------------------------

enum class KVMode : uint32_t {
    FP32_EXACT     = 0u, // 8192 B/tok/pass-layer (exact Form-B parity anchor)
    HAD163_3BK_2BV = 1u, // 656 B/tok/pass-layer (41/16 = 2.5625 bpw, 6.2439x vs BF16)
    HAD163_3BK_3BV = 2u  // 784 B/tok/pass-layer (49/16 = 3.0625 bpw, 5.2245x vs BF16)
};

static constexpr uint16_t HAD163_ROW_NEG_MASKS[16] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x17E8u, 0x8B74u, 0x639Cu, 0x2DD2u, 0xC53Au, 0x59A6u, 0xB14Eu
};

static constexpr uint32_t KV_K3_HEAD_BYTES    = 49u;  // 48 B packed 3b + 1 B FP8 E4M3FN scale
static constexpr uint32_t KV_V2_HEAD_BYTES    = 33u;  // 32 B packed 2b + 1 B FP8 E5M2 scale
static constexpr uint32_t KV_V3_HEAD_BYTES    = 49u;  // 48 B packed 3b + 1 B FP8 E4M3FN scale
static constexpr uint32_t KV_3B2B_TOK_BYTES   = N_KV_HEADS * (KV_K3_HEAD_BYTES + KV_V2_HEAD_BYTES); // 656 B
static constexpr uint32_t KV_3B3B_TOK_BYTES   = N_KV_HEADS * (KV_K3_HEAD_BYTES + KV_V3_HEAD_BYTES); // 784 B
static constexpr uint32_t KV_BF16_TOK_BYTES   = 2u * KV_DIM * 2u;                                     // 4096 B
static constexpr uint32_t KV_FP32_TOK_BYTES   = 2u * KV_DIM * 4u;                                     // 8192 B
static constexpr uint32_t KV_RHT_D_SEED_BASE  = 232100u;
static constexpr uint32_t KV_RHT_S_SEED_BASE  = 232300u;

constexpr uint64_t kv_bytes_per_tok_layer(KVMode mode) noexcept {
    return (mode == KVMode::HAD163_3BK_2BV) ? uint64_t(KV_3B2B_TOK_BYTES)
         : ((mode == KVMode::HAD163_3BK_3BV) ? uint64_t(KV_3B3B_TOK_BYTES)
                                             : uint64_t(KV_FP32_TOK_BYTES));
}

constexpr uint32_t kv_pass_layer_to_phys(uint32_t cache_l) noexcept {
    return (cache_l < NUM_LAYERS) ? cache_l : (LOOP_START + ((cache_l - NUM_LAYERS) % 12u));
}

constexpr bool kv_pass_layer_is_full(uint32_t cache_l) noexcept {
    return (kv_pass_layer_to_phys(cache_l) % 6u) == 5u;
}

constexpr bool kv_pos_in_bounds(int64_t pos, uint32_t t_cap) noexcept {
    return (pos >= 0LL) && (static_cast<uint64_t>(pos) < static_cast<uint64_t>(t_cap));
}

constexpr SilqingArenaLayout compute_silqing_arena_layout_v2(
    uint32_t t_max,
    uint32_t batch_cap,
    KVMode kv_mode,
    WireVariant wire_variant,
    bool include_driver_margin
) noexcept {
    SilqingArenaLayout lay{};
    lay.t_max = t_max;
    lay.wire_variant = wire_variant;
    lay.collapse_kv_1pass = false;
    lay.include_driver_margin = include_driver_margin;

    uint64_t cur = 0ULL;
    lay.off_p0_quant_attn = cur;
    lay.sz_p0_quant_attn = 314523648ULL;
    cur += lay.sz_p0_quant_attn;

    lay.off_p1_168_bf16_wo = cur;
    lay.sz_p1_168_bf16_wo = 169869312ULL;
    cur += lay.sz_p1_168_bf16_wo;

    lay.off_p2_small_backbone = cur;
    lay.sz_p2_small_backbone = SMALL_BACKBONE_EXACT_BYTES;
    cur += lay.sz_p2_small_backbone;

    lay.off_p3_lm_head_g32 = cur;
    lay.sz_p3_lm_head_g32 = LM_HEAD_G32_BYTES;
    cur += lay.sz_p3_lm_head_g32;

    // Exact-pass K=3 heterogeneous full (8) + sliding (40) KV ring scaled by batch_cap
    const uint64_t b_cap = (batch_cap == 0u) ? 1ULL : uint64_t(batch_cap);
    const uint64_t kv_tok_b = kv_bytes_per_tok_layer(kv_mode);
    const uint64_t sl_len = (t_max < SLIDING_WINDOW) ? uint64_t(t_max) : uint64_t(SLIDING_WINDOW);
    const uint64_t one_layer_kv_tot = (8ULL * uint64_t(t_max) + 40ULL * sl_len) * kv_tok_b;
    const uint64_t conv_bytes = 48ULL * b_cap * (2ULL * KV_DIM + 2ULL * HIDDEN_SIZE) * (SCONV_K - 1u) * 4ULL;
    lay.sz_p5_kv_conv_ring = one_layer_kv_tot * b_cap + conv_bytes;

    lay.sz_p7_static_scratch = P7_STATIC_SCRATCH_BYTES;
    lay.sz_p8_canary = P8_CANARY_TELEMETRY_BYTES;

    const uint64_t drv = include_driver_margin ? CUDA_DRIVER_MARGIN_BYTES : 0ULL;
    const uint64_t fixed_vram = cur + lay.sz_p5_kv_conv_ring + lay.sz_p7_static_scratch + lay.sz_p8_canary + drv;
    const uint64_t p4_budget = (MAX_TOTAL_VRAM_CAP_BYTES > fixed_vram) ? (MAX_TOTAL_VRAM_CAP_BYTES - fixed_vram) : 0ULL;

    const uint64_t cost_l0_19 = (wire_variant == WireVariant::ZERO_TABLE_SOA_3125BPW)
        ? EXPERT_3125BPW_SOA_BYTES : EXPERT_30BPW_BYTES;
    const uint64_t cost_l20_23 = (wire_variant == WireVariant::UNIFORM_H1_30BPW)
        ? EXPERT_30BPW_BYTES : EXPERT_45BPW_G32_BYTES;

    struct Cand { uint32_t score_num; uint32_t layer; uint64_t cost; };
    Cand cands[TOTAL_EXPERTS]{};
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        const uint32_t mult = (l >= LOOP_START && l < LOOP_END) ? HYST2_LOOP_WEIGHT : HYST2_EDGE_WEIGHT;
        const uint64_t c = (l >= 20u) ? cost_l20_23 : cost_l0_19;
        const uint64_t c_kib = c / 1024ULL;
        for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
            const uint32_t idx = l * N_EXPERTS + e;
            cands[idx].score_num = static_cast<uint32_t>((uint64_t(mult) * 1000000000ULL) / (uint64_t(e + 1u) * c_kib));
            cands[idx].layer = l;
            cands[idx].cost = c;
        }
    }
    uint32_t lo_s = 0u, hi_s = 2000000u;
    for (int it = 0; it < 26; ++it) {
        const uint32_t mid = lo_s + ((hi_s - lo_s) >> 1);
        uint64_t sum_c = 0ULL;
        for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
            if (cands[i].score_num >= mid) sum_c += cands[i].cost;
        }
        if (sum_c <= p4_budget) hi_s = mid;
        else lo_s = mid + 1u;
    }
    uint64_t used_p4 = 0ULL;
    uint32_t l_cnt[NUM_LAYERS]{};
    uint32_t tot_hot = 0u;
    for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
        if (cands[i].score_num >= hi_s && used_p4 + cands[i].cost <= p4_budget) {
            used_p4 += cands[i].cost;
            l_cnt[cands[i].layer] += 1u;
            tot_hot += 1u;
        }
    }
    for (uint32_t d = 1u; d <= 64u && hi_s >= d; ++d) {
        const uint32_t thr_next = hi_s - d;
        for (uint32_t i = 0u; i < TOTAL_EXPERTS; ++i) {
            if (cands[i].score_num == thr_next && used_p4 + cands[i].cost <= p4_budget) {
                used_p4 += cands[i].cost;
                l_cnt[cands[i].layer] += 1u;
                tot_hot += 1u;
            }
        }
    }

    lay.off_p4_hot_experts = cur;
    lay.sz_p4_hot_experts = used_p4;
    lay.hot_slots_total = tot_hot;
    lay.hot_slots_prefix = l_cnt[0];
    lay.hot_slots_loop = l_cnt[LOOP_START];
    lay.hot_slots_exit18 = l_cnt[18];
    lay.hot_slots_exit20 = l_cnt[20];
    cur += used_p4;

    lay.off_p5_kv_conv_ring = cur;
    cur += lay.sz_p5_kv_conv_ring;
    lay.off_p7_static_scratch = cur;
    cur += lay.sz_p7_static_scratch;
    lay.off_p8_canary = cur;
    cur += lay.sz_p8_canary;

    lay.total_vram_arena_bytes = cur;
    lay.total_vram_with_driver_bytes = cur + drv;
    lay.cold_slots_total = TOTAL_EXPERTS - tot_hot;
    lay.cold_ram_bank_bytes = (20ULL * N_EXPERTS * cost_l0_19 + 4ULL * N_EXPERTS * cost_l20_23);
    lay.embed_ram_bytes = PADDED_VOCAB_SIZE * HIDDEN_SIZE * 2ULL;
    lay.total_pinned_ram_bytes = lay.cold_ram_bank_bytes + lay.embed_ram_bytes;
    return lay;
}

static constexpr SilqingArenaLayout kArenaBF16_T32K =
    compute_silqing_arena_layout(32768u, WireVariant::ZERO_TABLE_SOA_3125BPW, false, true);
static constexpr SilqingArenaLayout kArenaHad163_3b2b_T32K =
    compute_silqing_arena_layout_v2(32768u, 1u, KVMode::HAD163_3BK_2BV, WireVariant::ZERO_TABLE_SOA_3125BPW, true);
static constexpr SilqingArenaLayout kArenaHad163_3b3b_T32K =
    compute_silqing_arena_layout_v2(32768u, 1u, KVMode::HAD163_3BK_3BV, WireVariant::ZERO_TABLE_SOA_3125BPW, true);
static constexpr SilqingArenaLayout kArenaHad163_3b2b_T128K =
    compute_silqing_arena_layout_v2(131072u, 1u, KVMode::HAD163_3BK_2BV, WireVariant::ZERO_TABLE_SOA_3125BPW, true);

static_assert(kArenaHad163_3b2b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Silqing 2.0 3b/2b T=32K must fit <= 6.2 GiB");
static_assert(kArenaHad163_3b3b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Silqing 2.0 3b/3b T=32K must fit <= 6.2 GiB");
static_assert(kArenaHad163_3b2b_T128K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Silqing 2.0 3b/2b T=128K must fit <= 6.2 GiB");
static_assert(kArenaHad163_3b2b_T32K.hot_slots_total > kArenaBF16_T32K.hot_slots_total + 250u, "Silqing 2.0 3b/2b T=32K must free >= 250 hot experts vs BF16 KV");

} // namespace silqing

#endif // SILQING_ARENA_HPP
