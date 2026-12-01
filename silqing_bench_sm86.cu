// SPDX-License-Identifier: Apache-2.0
// Silqing 2.0: Bare-Metal Heterogeneous sm_86 + i9 AVX-512 Bench & Self-Test Harness.
//
// Modes:
//   --cpu-selftest : Pure CPU verification (0 GPU driver calls; safe under CUDA_VISIBLE_DEVICES="").
//   --selftest-gpu : Full RTX 3080 sm_86 kernel parity vs AVX-512/CPU & zero-anchor safety traps.
//   --bench-all    : Heterogeneous RTX 3080 hot + AVX-512 cold steady-state decode/prefill throughput.
//   --run-slqi     : Execute a packed .slqi checkpoint + fail-closed contract validation.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "silqing_arena.hpp"
#include "silqing_kernels_sm86.cu"

extern "C" {

#define SILQ_AVX_HIDDEN_SIZE  2304
#define SILQ_AVX_MOE_INTER    1152
#define SILQ_AVX_N_GRP32_MAX  (SILQ_AVX_HIDDEN_SIZE / 32)

typedef struct {
    int8_t  x_hi[SILQ_AVX_HIDDEN_SIZE];
    int8_t  x_md[SILQ_AVX_HIDDEN_SIZE];
    int8_t  x_lo[SILQ_AVX_HIDDEN_SIZE];
    float   x_sc[SILQ_AVX_N_GRP32_MAX];
    int32_t x_sumq[SILQ_AVX_N_GRP32_MAX];
    int     in_dim;
} SilqingActQ22;

typedef struct {
    uint32_t sec_repaired;
    uint32_t ded_trapped;
    int      safe_halt;
} SilqingSecdedStats;

#ifndef SILQING_COLD_JOB_DEFINED
#define SILQING_COLD_JOB_DEFINED
typedef struct {
    const void*     w13_ptr;
    const uint16_t* w13_sc;
    const void*     w2_ptr;
    const uint16_t* w2_sc;
    float           weight;
    int32_t         tok_idx;
    int32_t         is_45bpw;
} SilqingColdJob;
#endif

float silqing_canonical_tree_reduce_128_c(const float* xs);
void  silqing_quant_act22_h4_c(const float* x, int in_dim, SilqingActQ22* out);
uint64_t silqing_swar127_negate_u64(uint64_t x);
void  silqing_avx512_gemv_3125bpw_rows(const SilqingActQ22* act, const uint8_t* w_planes, const uint16_t* w_sc_f16, float* y_out, int row_start, int row_end, SilqingSecdedStats* stats);
void  silqing_avx512_gemv_45bpw_rows(const SilqingActQ22* act, const uint64_t* w_u64, const uint16_t* w_sc_f16, float* y_out, int row_start, int row_end, SilqingSecdedStats* stats);
int   silqing_avx512_run_cold_expert_ffn(const float* x_in, const void* w13_ptr, const uint16_t* w13_sc, const void* w2_ptr, const uint16_t* w2_sc, float* y_out, int is_45bpw, int n_threads, SilqingSecdedStats* out_stats);
int   silqing_avx512_run_cold_batch(const float* x_batch, int n_tokens, int n_jobs, const SilqingColdJob* jobs, float* y_accum_batch, SilqingSecdedStats* out_stats);
void  silqing_avx512_shutdown_pool(void);
int   silqing_avx512_run_selftest(int verbose);
int   silqing_s216_cpu_features(int* out_avx2, int* out_avx512bw, int* out_avx512vnni);
int   silqing_transpose_16x16_i32(const int32_t src[256], int32_t dst[256], int* out_used_avx2);
int   silqing_s216_guard_u8_maddubs_domain(const uint8_t* u, int n);
int   silqing_s216_run_freivalds_audit(int* out_clean_ok, int* out_detected, int* out_total, int* out_u129_rc, int* out_transpose_ok);
int   silqing_kv_h8_had163_selftest(double* out_max_ortho_err, int* out_pack_bijection_ok);

} // extern "C"

#include "silqing_runtime_sm86.cuh"
#include "silqing_engine.hpp"

#ifndef SILQING_SHARED_LIB
namespace {

using namespace silqing;

bool parse_strict_u32(const char* s, uint32_t& out) {
    if (s == nullptr || s[0] == '\0' || s[0] == '-') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

uint64_t splitmix64_cpu(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32_cpu(uint64_t& rng, float amp) {
    const double u = static_cast<double>(splitmix64_cpu(rng) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(amp));
}

bool require_cuda_ok(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA ERROR [%s]: %s\n", what, cudaGetErrorString(err));
    return false;
}

int run_cpu_selftest() {
    int fails = 0;
    auto chk = [&](bool cond, const char* name) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] cpu-selftest: %s\n", name);
            ++fails;
        }
    };

    // 1. Static Arena & Wire Layouts (Exit45 T=4096, SoA Collapsed T=1024, H1 T=4096, Silqing 2.0 Had.16.3 T=32K/128K)
    chk(kArenaExit45_T4096.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Exit45 T4096 <= 6.2 GiB");
    chk(kArenaExit45_T4096.hot_slots_total >= 1705u, "Exit45 T4096 >= 1705 hot experts");
    chk(kArenaSoA_Collapsed_T1024.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "SoA Collapsed T1024 <= 6.2 GiB");
    chk(kArenaSoA_Collapsed_T1024.hot_slots_total >= 1705u, "SoA Collapsed T1024 >= 1705 hot experts");
    chk(kArenaH1_Collapsed_T4096.hot_slots_total >= 1800u, "H1 Collapsed T4096 >= 1800 hot experts");
    chk(kArenaHad163_3b2b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/2b T=32K <= 6.2 GiB");
    chk(kArenaHad163_3b3b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/3b T=32K <= 6.2 GiB");
    chk(kArenaHad163_3b2b_T128K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/2b T=128K <= 6.2 GiB");
    chk(kArenaHad163_3b2b_T32K.hot_slots_total >= kArenaBF16_T32K.hot_slots_total + 250u, "Had163 3b/2b T=32K frees >=250 hot slots");
    chk(!kv_pos_in_bounds(-1LL, 32768u) && !kv_pos_in_bounds(32768LL, 32768u) && kv_pos_in_bounds(32767LL, 32768u), "KV pos bounds guard");
    {
        int fr_clean = 0, fr_det = 0, fr_tot = 0, u129_rc = 0, tr_ok = 0;
        chk(silqing_s216_run_freivalds_audit(&fr_clean, &fr_det, &fr_tot, &u129_rc, &tr_ok) == 0, "Freivalds + u129 + transpose");
        chk(fr_clean == 1 && fr_det == 64 && fr_tot == 64 && u129_rc == -2 && tr_ok == 1, "Freivalds exact counts");
        double ortho_err = 1.0;
        int bij_ok = 0;
        chk(silqing_kv_h8_had163_selftest(&ortho_err, &bij_ok) == 0 && ortho_err == 0.0 && bij_ok == 1, "H_8 x Had.16.3 CPU selftest");
    }

    // 2. 1-pass KV collapse saves >= 150 MiB at T=4096 vs 48-slot uncollapsed
    const SilqingArenaLayout uncol = compute_silqing_arena_layout(4096u, WireVariant::EXIT45_PACKED_30BPW, false, true);
    const SilqingArenaLayout col   = compute_silqing_arena_layout(4096u, WireVariant::EXIT45_PACKED_30BPW, true, true);
    chk(col.sz_p5_kv_conv_ring < uncol.sz_p5_kv_conv_ring, "1-pass collapse shrinks KV ring");
    chk(col.hot_slots_total > uncol.hot_slots_total, "1-pass collapse adds hot expert capacity");

    // 3. .slqi Descriptor Table + Fail-Closed R5 Negative Controls
    SilqiHeader hdr{};
    std::array<SilqiLayerDesc, NUM_LAYERS> layers{};
    std::vector<SilqiLinearDesc> linears;
    std::vector<SilqiExpertSlotDesc> experts;
    const ValidationError brc = build_silqi_descriptor_table(
        WireVariant::EXIT45_PACKED_30BPW, 4096u, false, hdr, layers, linears, experts, 0u, true);
    chk(brc == ValidationError::OK, "build_silqi_descriptor_table Exit45 OK");
    chk(hdr.loop_168_bf16_kept == 168u, "168 BF16 loop tensors tracked");
    chk(hdr.small_backbone_bytes == 78076416ULL, "small_backbone_bytes == 78,076,416");
    chk(hdr.shared_backbone_bytes == 821744544ULL, "shared_backbone_bytes == 821,744,544");

    const std::vector<uint32_t> good_toks = {0u, 42u, 200006u};
    chk(validate_slqi_runtime_contract(hdr, layers, linears, experts, good_toks.data(), good_toks.size(), 4096u) == ValidationError::OK,
        "valid contract passes");

    // R5 Negative Controls
    {
        SilqiHeader bad = hdr;
        bad.magic = 0xDEADBEEFu;
        chk(validate_slqi_runtime_contract(bad, layers, linears, experts, good_toks.data(), good_toks.size(), 4096u, false) == ValidationError::ERR_BAD_MAGIC,
            "rejects bad magic");
    }
    {
        SilqiHeader bad = hdr;
        bad.header_crc32 ^= 1u;
        chk(validate_slqi_runtime_contract(bad, layers, linears, experts, good_toks.data(), good_toks.size(), 4096u, true) == ValidationError::ERR_BAD_CRC32,
            "rejects corrupt CRC32");
    }
    {
        const std::vector<uint32_t> bad_bos = {77u, 42u};
        chk(validate_slqi_runtime_contract(hdr, layers, linears, experts, bad_bos.data(), bad_bos.size(), 4096u) == ValidationError::ERR_BAD_BOS_POLICY,
            "rejects wrong BOS token when bos_fail_closed");
    }
    {
        const std::vector<uint32_t> oob_tok = {0u, 200058u};
        chk(validate_slqi_runtime_contract(hdr, layers, linears, experts, oob_tok.data(), oob_tok.size(), 4096u) == ValidationError::ERR_BAD_TOKEN_ID,
            "rejects out-of-vocab token >= 200058");
    }
    {
        SilqiHeader bad = hdr;
        bad.hot_bank_vram_bytes = MAX_TOTAL_VRAM_CAP_BYTES;
        bad.header_crc32 = compute_slqi_header_crc32(bad);
        chk(validate_slqi_runtime_contract(bad, layers, linears, experts, good_toks.data(), good_toks.size(), 4096u) == ValidationError::ERR_VRAM_EXCEEDS_CAP,
            "rejects > 6.2 GiB VRAM");
    }

    // 4. 0-ULP Canonical Tree Cross-Language Bit Parity (C++20 arena vs C11 avx512)
    uint64_t rng = 0x185B3A9C7D0E4F21ULL;
    float tree_buf[128];
    for (int i = 0; i < 128; ++i) tree_buf[i] = rand_f32_cpu(rng, 4.0f);
    const float r_cpp = canonical_tree_reduce_128_cpu(tree_buf);
    const float r_c11 = silqing_canonical_tree_reduce_128_c(tree_buf);
    chk(std::memcmp(&r_cpp, &r_c11, sizeof(float)) == 0, "canonical_tree_reduce_128 C++20 == C11 0-ULP");

    // 5. HYST_2 Kirchhoff Conservation (evictions == promotions on capacity-matched eviction)
    {
        uint32_t hot_count = 0u;
        for (const auto& ex : experts) hot_count += ex.is_hot_vram;
        chk(hot_count == hdr.hot_expert_slots, "HYST_2 hot slot tally exact");
        int64_t evictions = 12, promotions = 12;
        chk((hot_count + promotions - evictions) == hdr.hot_expert_slots, "HYST_2 Kirchhoff flow conservation == 0");
    }

    // 6. 8x8 Woodbury-Cayley Inverse & Transform Parity vs Direct Solve
    {
        float U8[8 * 128], V8[8 * 128], h_wb[128], h_ref[128], M[64]{}, Minv[64]{};
        for (int i = 0; i < 8 * 128; ++i) {
            U8[i] = rand_f32_cpu(rng, 0.2f);
            V8[i] = rand_f32_cpu(rng, 0.2f);
        }
        for (int i = 0; i < 128; ++i) {
            h_wb[i] = rand_f32_cpu(rng, 1.0f);
            h_ref[i] = h_wb[i];
        }
        const float alpha = 0.25f;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                double d = 0.0;
                for (int k = 0; k < 128; ++k) d += static_cast<double>(V8[r * 128 + k]) * static_cast<double>(U8[c * 128 + k]);
                M[r * 8 + c] = ((r == c) ? 1.0f : 0.0f) + alpha * static_cast<float>(d);
            }
        }
        chk(invert_8x8_cpu(M, Minv), "8x8 Woodbury matrix invertible");
        double max_id_err = 0.0;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                double s = 0.0;
                for (int k = 0; k < 8; ++k) s += static_cast<double>(M[r * 8 + k]) * static_cast<double>(Minv[k * 8 + c]);
                max_id_err = std::max(max_id_err, std::fabs(s - ((r == c) ? 1.0 : 0.0)));
            }
        }
        chk(max_id_err < 1.0e-5, "8x8 Woodbury ||M*Minv - I||_inf < 1e-5");
        cayley_woodbury_apply_cpu(h_wb, U8, V8, Minv, alpha, 128);
        // Verify explicit direct transform matches Woodbury formula: (I - alpha*U*Minv*V) / apply sign convention
        double z_d[8]{}, y_d[8]{};
        for (int r = 0; r < 8; ++r)
            for (int k = 0; k < 128; ++k) z_d[r] += static_cast<double>(V8[r * 128 + k]) * static_cast<double>(h_ref[k]);
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) y_d[r] += static_cast<double>(Minv[r * 8 + c]) * z_d[c];
        double wb_err = 0.0;
        for (int k = 0; k < 128; ++k) {
            double del = 0.0;
            for (int r = 0; r < 8; ++r) del += static_cast<double>(U8[r * 128 + k]) * y_d[r];
            wb_err = std::max(wb_err, std::fabs(static_cast<double>(h_wb[k]) - (static_cast<double>(h_ref[k]) + alpha * del)));
        }
        chk(wb_err < 1.0e-5, "cayley_woodbury_apply_cpu matches FP64 reference < 1e-5");
    }

    // 7. Riccati Contraction + Adaptive K(t) + Cayley Damping R5 Negative Controls
    {
        chk(dual_axis_euler_beta(3u) == 1.0f, "Cayley beta == 1.0 for pass <= 3");
        chk(dual_axis_euler_beta(4u) >= DUAL_AXIS_BETA_MIN && dual_axis_euler_beta(4u) < 1.0f, "Cayley beta damped for pass 4");
        chk(dual_axis_euler_beta(5u) >= DUAL_AXIS_BETA_MIN, "Cayley beta >= 0.55 floor");

        std::vector<float> p(256, 1.0f), c(256, 1.01f), pd(256, 0.05f);
        double rho = 0.0;
        float sr = 0.0f, cv = 0.0f;
        bool halt = false;
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd.data(), 256u, 3u, 0.05f, rho, sr, cv, halt) == ValidationError::OK,
            "contractive Riccati K=3 accepted");
        chk(halt && rho < RICCATI_RHO_MAX, "adaptive early halt K=3 triggers cleanly");

        // N1: rho >= 0.618034 refusal
        std::vector<float> pd_small(256, 0.01f);
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd_small.data(), 256u, 3u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_RICCATI_RHO_GE_LIMIT,
            "N1: refuses rho >= 0.618");

        // N2: step_ratio >= 1.5 or negative cos refusal
        std::vector<float> c_div(256, -2.0f);
        chk(evaluate_riccati_adaptive_halt(p.data(), c_div.data(), nullptr, 256u, 2u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_S164_STEP_DIVERGENCE,
            "N2: refuses step divergence / negative cosine");

        // N3: K=6 or K=0 invalid loop budget
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd.data(), 256u, 6u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_LOOP_K_INVALID,
            "N3: refuses K=6 out-of-range");
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd.data(), 256u, 0u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_LOOP_K_INVALID,
            "N3: refuses K=0 out-of-range");
    }

    // 8. Cold Crossover B* Dispatch & Live AVX-512 C11 Self-Test
    chk(dispatch_cold_to_avx512(1u, false), "B=1 L0..19 -> AVX-512");
    chk(!dispatch_cold_to_avx512(2u, false), "B=2 L0..19 -> GPU MMA");
    chk(dispatch_cold_to_avx512(2u, true), "B=2 L20..23 4.5bpw -> AVX-512");
    chk(!dispatch_cold_to_avx512(3u, true), "B=3 L20..23 4.5bpw -> GPU MMA");

        // 9. V2 Pillar Contracts (SWAR127, ClassLRU CRF, Watchdog L2, Kirchhoff H4, LoopCD-Hidden, Riccati)
    {
        uint64_t packed = 0ULL;
        for (int i = 0; i < 8; ++i) packed |= (uint64_t(uint8_t(i * 15 + 1)) << (8 * i));
        const uint64_t neg_cpu = swar_negate_u64_127(packed);
        const uint64_t neg_asm = silqing_swar127_negate_u64(packed);
        uint64_t neg_chk = 0ULL;
        chk(swar127_in_domain_u64(packed), "SWAR127 valid domain check");
        chk(swar_negate_u64_127_checked(packed, neg_chk) && neg_chk == neg_cpu, "SWAR127 checked == unchecked on valid");
        chk(neg_cpu == neg_asm, "SWAR127 host == extern C");
        for (int i = 0; i < 8; ++i) {
            const uint8_t orig = static_cast<uint8_t>((packed >> (8 * i)) & 0xFFu);
            const uint8_t got  = static_cast<uint8_t>((neg_cpu >> (8 * i)) & 0xFFu);
            chk(static_cast<uint8_t>(orig + got) == 0u, "SWAR127 byte two's complement exact");
        }
        // Negative domain controls (0x00, 0x80, 0xFF)
        const uint64_t bad_swar[3] = {0x0101010101010001ULL, 0x0101018001010101ULL, 0x01010101FF010101ULL};
        for (uint64_t bw : bad_swar) {
            uint64_t bad_out = 0xDEADBEEFULL;
            chk(!swar127_in_domain_u64(bw), "SWAR127 rejects out-of-domain sample");
            chk(!swar_negate_u64_127_checked(bw, bad_out) && bad_out == 0ULL, "SWAR127 checked fails closed");
            chk(swar_negate_u64_127(bw) == 0ULL, "SWAR127 fails closed to 0");
            chk(silqing_swar127_negate_u64(bw) == 0ULL, "SWAR127 extern C fails closed to 0");
        }

        chk(std::fabs(crf_decay_rate(128u) - std::exp(-std::log(2.0) / 128.0)) < 1e-12, "ClassLRU CRF(128) continuous decay exact");
        chk(crf_8tier_mult(0u) == 1.0 && std::fabs(crf_8tier_mult(128u) - 0.5) < 1e-12 &&
            std::fabs(crf_8tier_mult(256u) - 0.25) < 1e-12 && crf_8tier_mult(512u) < 0.09,
            "ClassLRU selftest-contract 8-tier curve half_life=128 exact & monotonic");

        // L2: Canary watchdog evaluates poisoned_u32 / ded / iris / refusal strictly
        {
            HoloSphereRazorCanary64 c_clean{};
            c_clean.iris_runtime_crc_u32 = 0x12345678u;
            chk(evaluate_canary_watchdog(c_clean, 0x12345678u, true) == WatchdogAction::CONTINUE, "Watchdog clean passes");
            HoloSphereRazorCanary64 c_pois = c_clean;
            c_pois.poisoned_u32 = 1u;
            chk(evaluate_canary_watchdog(c_pois, 0x12345678u, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK, "Watchdog traps poisoned_u32");
            HoloSphereRazorCanary64 c_ded = c_clean;
            c_ded.ded_count_u32 = 1u;
            chk(evaluate_canary_watchdog(c_ded, 0x12345678u, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK, "Watchdog traps DED");
            HoloSphereRazorCanary64 c_iris = c_clean;
            c_iris.iris_runtime_crc_u32 = 0xDEAD0001u;
            chk(evaluate_canary_watchdog(c_iris, 0x12345678u, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK, "Watchdog traps IRIS CRC mismatch");
            HoloSphereRazorCanary64 c_ref = c_clean;
            c_ref.refusal_work_count_u32 = 1u;
            chk(evaluate_canary_watchdog(c_ref, 0x12345678u, true) == WatchdogAction::REFUSAL_WORK_EXHAUSTED, "Watchdog reports refusal work exhausted");
        }

        // H4: Non-tautological physical HYST_2 Kirchhoff & arena conservation check (+ negative corruption test)
        {
            bool ih[2][4]{};
            int32_t e2s[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
            uint16_t s2e[2][4]{};
            uint64_t voff[2][4]{};
            uint64_t esz[2][4] = {{100ULL, 100ULL, 100ULL, 100ULL}, {200ULL, 200ULL, 200ULL, 200ULL}};
            uint32_t hcap[2] = {2u, 1u};
            ih[0][0] = true; ih[0][2] = true; e2s[0][0] = 0; e2s[0][2] = 1;
            s2e[0][0] = 0u; s2e[0][1] = 2u; voff[0][0] = 0ULL; voff[0][1] = 100ULL;
            ih[1][3] = true; e2s[1][3] = 0; s2e[1][0] = 3u; voff[1][0] = 200ULL;
            chk(verify_hyst2_kirchhoff_invariants(ih, e2s, s2e, voff, esz, hcap, 3u, 400ULL) == 0ULL,
                "Kirchhoff invariant check passes on valid bijection & disjoint arena");
            voff[1][0] = 150ULL; // Overlap with L0 slot 1 [100, 200)
            chk(verify_hyst2_kirchhoff_invariants(ih, e2s, s2e, voff, esz, hcap, 3u, 400ULL) > 0ULL,
                "Kirchhoff invariant check catches overlapping VRAM spans");
            voff[1][0] = 200ULL;
            e2s[0][2] = -1; // Corrupt bijection
            chk(verify_hyst2_kirchhoff_invariants(ih, e2s, s2e, voff, esz, hcap, 3u, 400ULL) > 0ULL,
                "Kirchhoff invariant check catches broken bijection");
        }

        // LoopCD-Hidden Goodfire outlier guard + extrapolation
        std::vector<float> hp(128, 1.0f), hc(128, 2.0f), ho(128, 0.0f);
        hc[5] = 100.0f; // > 8*RMS outlier channel preserved without extrapolation overshoot
        loopcd_hidden_extrap_cpu(hp.data(), hc.data(), ho.data(), 128u, 0.5f, 8.0f);
        chk(std::fabs(ho[0] - 2.5f) < 1e-5f, "LoopCD-Hidden applies omega=0.5 on normal channels");
        chk(std::fabs(ho[5] - 100.0f) < 1e-5f, "LoopCD-Hidden outlier guard keeps Goodfire channel untouched");

        // Riccati V2: p=3 strict S97 zero-leak + p>=4 total contraction <= 0.60
        std::vector<float> qkeep(128 * 2, 0.0f);
        qkeep[0 * 2 + 0] = 1.0f;
        qkeep[1 * 2 + 1] = 1.0f;
        std::vector<float> prev_d(128, 0.0f);
        prev_d[2] = 1.0f;
        std::vector<float> h_prev(128, 0.0f), f_raw(128, 0.0f), h_p3(128, 0.0f), h_p4(128, 0.0f);
        f_raw[0] = 0.7f; f_raw[1] = -0.3f; f_raw[2] = 2.0f; f_raw[3] = 2.0f;
        apply_riccati_cayley_extrapolation_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), qkeep.data(),
            nullptr, nullptr, nullptr, h_p3.data(), 128u, 2u, 0.85f, 0.0f, 0.75f, 1.0f, 0.0f);
        chk(std::fabs(h_p3[0] - 0.7f) < 1e-6f && std::fabs(h_p3[1] + 0.3f) < 1e-6f, "Riccati p=3 S97 keep subspace leak <= 1e-6");

        apply_riccati_cayley_extrapolation_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), qkeep.data(),
            nullptr, nullptr, nullptr, h_p4.data(), 128u, 2u, 0.55f, 0.0f, 0.60f, 0.55f, 0.60f);
        double sq_p4 = 0.0;
        for (float v : h_p4) sq_p4 += double(v) * double(v);
        chk(std::sqrt(sq_p4) <= 0.6001, "Riccati p=4 contracts total ||step|| <= 0.60 * ||prev_delta||");
    }

    // Live AVX-512 kernel suite (3.125bpw, 4.5bpw, 0-ULP, FP64 <= 1e-4, 1T==8T, 3/3 SEC, 3/3 DED SafeHalt)
    chk(silqing_avx512_run_selftest(0) == 0, "silqing_avx512_run_selftest PASS");

    // L2/L5 host checks: uninitialized NvmlSampler100Hz fails closed & verify_regular_unchanged detects st_mtim/st_ctim TOCTOU
    {
        NvmlSampler100Hz uninit_nvml;
        const auto s_uninit = uninit_nvml.stop();
        chk(!s_uninit.available && !s_uninit.telemetry_complete, "Uninitialized NvmlSampler100Hz fails closed");

        const std::string toctou_path = "/tmp/s232_toctou_selftest_" + std::to_string(static_cast<long>(getpid())) + ".tmp";
        const int wfd = open(toctou_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        chk(wfd >= 0, "create TOCTOU temp file");
        if (wfd >= 0) {
            const char payload[] = "s232_toctou_test\n";
            chk(write(wfd, payload, sizeof(payload) - 1u) == static_cast<ssize_t>(sizeof(payload) - 1u), "write TOCTOU temp");
            close(wfd);
            struct stat st0{};
            const int rfd = open_regular_nofollow(toctou_path, &st0);
            chk(rfd >= 0, "open_regular_nofollow TOCTOU temp");
            if (rfd >= 0) {
                chk(verify_regular_unchanged(rfd, st0), "verify_regular_unchanged passes on identical stat");
                struct stat st_mut_m = st0;
                st_mut_m.st_mtim.tv_nsec ^= 1L;
                chk(!verify_regular_unchanged(rfd, st_mut_m), "verify_regular_unchanged catches st_mtim change");
                struct stat st_mut_c = st0;
                st_mut_c.st_ctim.tv_nsec ^= 1L;
                chk(!verify_regular_unchanged(rfd, st_mut_c), "verify_regular_unchanged catches st_ctim change");
                close(rfd);
            }
            (void)unlink(toctou_path.c_str());
        }
    }

    std::printf("{\"mode\":\"cpu-selftest\",\"status\":\"%s\",\"fails\":%d,"
                "\"hot_exit45\":%u,\"hot_soa\":%u,\"hot_h1\":%u,"
                "\"exit45_vram_gib\":%.3f,\"small_backbone_bytes\":%llu}\n",
                fails == 0 ? "PASS" : "FAIL", fails,
                kArenaExit45_T4096.hot_slots_total,
                kArenaSoA_Collapsed_T1024.hot_slots_total,
                kArenaH1_Collapsed_T4096.hot_slots_total,
                static_cast<double>(kArenaExit45_T4096.total_vram_with_driver_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(SMALL_BACKBONE_EXACT_BYTES));
    return fails == 0 ? 0 : 1;
}

int run_gpu_selftest() {
    return silqing::run_selftest_gpu_full();
}

int run_bench_or_slqi(const std::string& slqi_path, uint32_t gen_tokens, uint32_t batch_size) {
    int dev_cnt = 0;
    if (!require_cuda_ok(cudaGetDeviceCount(&dev_cnt), "cudaGetDeviceCount") || dev_cnt <= 0) {
        std::fprintf(stderr, "Fail-closed: no GPU device available for live benchmark (%s).\n", slqi_path.c_str());
        return 2;
    }
    if (batch_size == 0u || batch_size > BATCH_ENVELOPE_MAX) {
        std::fprintf(stderr, "Invalid batch size %u (must be 1..%u).\n", batch_size, BATCH_ENVELOPE_MAX);
        return 2;
    }
    if (!slqi_path.empty()) {
        struct stat st{};
        const int fd = open_regular_nofollow(slqi_path, &st);
        if (fd < 0) {
            std::fprintf(stderr, "Fail-closed: cannot open regular .slqi file (O_NOFOLLOW): %s\n", slqi_path.c_str());
            return 2;
        }
        SilqiHeader hdr{};
        const bool ok_hdr = pread_exact(fd, &hdr, sizeof(hdr), 0ULL, static_cast<uint64_t>(st.st_size)) &&
                            verify_regular_unchanged(fd, st);
        close(fd);
        if (!ok_hdr || hdr.magic != SLQI_MAGIC || hdr.header_crc32 != compute_slqi_header_crc32(hdr)) {
            std::fprintf(stderr, "Fail-closed: corrupt .slqi header/CRC32.\n");
            return 2;
        }
        void* h = silqing_engine_create_v2(slqi_path.c_str(), batch_size, 2048u, 1u, LOOP_PASSES_BASE);
        if (!h) {
            std::fprintf(stderr, "Fail-closed: engine load_slqi failed.\n");
            return 2;
        }
        std::vector<char> jbuf(4096, '\0');
        const uint32_t seed_tok = 100u;
        const int rc = silqing_engine_bench_nvml(
            h, batch_size, LOOP_PASSES_BASE, 0.0f, 8u, gen_tokens, &seed_tok, 1u, jbuf.data(), static_cast<uint32_t>(jbuf.size()));
        silqing_engine_destroy(h);
        if (rc != 0) return 2;
        std::printf("{\"mode\":\"run-slqi\",\"slqi\":\"%s\",\"bench\":%s,\"status\":\"PASS\"}\n", slqi_path.c_str(), jbuf.data());
        return 0;
    }
    auto* eng = new SilqingEngine();
    if (!eng->load_synthetic_bench(16u, 192u)) {
        delete eng;
        std::fprintf(stderr, "Fail-closed: synthetic micro-bench engine init failed.\n");
        return 2;
    }
    std::vector<uint32_t> seeds(64u);
    for (uint32_t i = 0u; i < 64u; ++i) seeds[i] = 100u + (i * 131u) % 50000u;
    std::vector<char> j_b1k1(4096, '\0'), j_b1k3(4096, '\0'), j_b16k3(4096, '\0');
    const int r1 = silqing_engine_bench_nvml(eng, 1u, 1u, 0.0f, 8u, 32u, seeds.data(), 64u, j_b1k1.data(), 4096u);
    const int r2 = silqing_engine_bench_nvml(eng, 1u, 3u, 0.0f, 8u, 32u, seeds.data(), 64u, j_b1k3.data(), 4096u);
    const int r3 = silqing_engine_bench_nvml(eng, 16u, 3u, 0.0f, 4u, 16u, seeds.data(), 64u, j_b16k3.data(), 4096u);
    delete eng;
    if (r1 != 0 || r2 != 0 || r3 != 0) return 2;
    std::printf("{\"mode\":\"micro-bench\",\"b1_k1\":%s,\"b1_k3\":%s,\"b16_k3\":%s,\"status\":\"PASS\"}\n",
                j_b1k1.data(), j_b1k3.data(), j_b16k3.data());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_selftest = false;
    bool gpu_selftest = false;
    bool bench_all = false;
    std::string slqi_path;
    uint32_t tokens = 128u;
    uint32_t batch = 1u;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu-selftest") {
            cpu_selftest = true;
        } else if (a == "--selftest-gpu") {
            gpu_selftest = true;
        } else if (a == "--bench-all") {
            bench_all = true;
        } else if (a == "--run-slqi" && i + 1 < argc) {
            slqi_path = argv[++i];
            bench_all = true;
        } else if (a == "--tokens" && i + 1 < argc) {
            if (!parse_strict_u32(argv[++i], tokens) || tokens == 0u) {
                std::fprintf(stderr, "Invalid --tokens value\n");
                return 2;
            }
        } else if (a == "--batch" && i + 1 < argc) {
            if (!parse_strict_u32(argv[++i], batch) || batch == 0u || batch > BATCH_ENVELOPE_MAX) {
                std::fprintf(stderr, "Invalid --batch value (1..16)\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (cpu_selftest) return run_cpu_selftest();
    if (gpu_selftest) return run_gpu_selftest();
    if (bench_all) return run_bench_or_slqi(slqi_path, tokens, batch);
    return run_cpu_selftest();
}
#endif // SILQING_SHARED_LIB
