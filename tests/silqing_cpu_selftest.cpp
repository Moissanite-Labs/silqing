// SPDX-License-Identifier: Apache-2.0
// Silqing V2: Pure Portable C++20 Static Arena, Wire Contract, & Numerical Self-Test.
// Compiles and executes on any CPU without CUDA toolkit or AVX-512 hardware.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "silqing_arena.hpp"
#include "silqing_slqi.hpp"

namespace {

using namespace silqing;

uint64_t splitmix64_cpu(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32_cpu(uint64_t& rng, float amp) noexcept {
    const double u = static_cast<double>(splitmix64_cpu(rng) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(amp));
}

} // namespace

int main() {
    int fails = 0;
    auto chk = [&](bool cond, const char* name) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] silqing_cpu_selftest: %s\n", name);
            ++fails;
        }
    };

    // 1. Static Arena & Wire Layouts
    chk(kArenaExit45_T4096.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Exit45 T4096 <= 6.2 GiB");
    chk(kArenaExit45_T4096.hot_slots_total >= 1705u, "Exit45 T4096 >= 1705 hot experts");
    chk(kArenaSoA_Collapsed_T1024.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "SoA Collapsed T1024 <= 6.2 GiB");
    chk(kArenaSoA_Collapsed_T1024.hot_slots_total >= 1705u, "SoA Collapsed T1024 >= 1705 hot experts");
    chk(kArenaH1_Collapsed_T4096.hot_slots_total >= 1800u, "H1 Collapsed T4096 >= 1800 hot experts");
    chk(kArenaHad163_3b2b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/2b T=32K <= 6.2 GiB");
    chk(kArenaHad163_3b3b_T32K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/3b T=32K <= 6.2 GiB");
    chk(kArenaHad163_3b2b_T128K.total_vram_with_driver_bytes <= MAX_TOTAL_VRAM_CAP_BYTES, "Had163 3b/2b T=128K <= 6.2 GiB");
    chk(kArenaHad163_3b2b_T32K.hot_slots_total >= kArenaBF16_T32K.hot_slots_total + 250u, "Had163 3b/2b T=32K frees >= 250 hot slots");
    chk(!kv_pos_in_bounds(-1LL, 32768u) && !kv_pos_in_bounds(32768LL, 32768u) && kv_pos_in_bounds(32767LL, 32768u), "KV pos bounds guard");

    // 2. 1-Pass Loop-Window KV Collapse
    const SilqingArenaLayout uncol = compute_silqing_arena_layout(4096u, WireVariant::EXIT45_PACKED_30BPW, false, true);
    const SilqingArenaLayout col   = compute_silqing_arena_layout(4096u, WireVariant::EXIT45_PACKED_30BPW, true, true);
    chk(col.sz_p5_kv_conv_ring < uncol.sz_p5_kv_conv_ring, "1-pass collapse shrinks KV ring");
    chk(col.hot_slots_total > uncol.hot_slots_total, "1-pass collapse adds hot expert capacity");

    // 3. .slqi Descriptor Table, Aux Directory, & Fail-Closed Negative Controls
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

    const SilqiAuxDirectory aux = compute_aux_directory(hdr, layers);
    chk(aux.p2_used_bytes <= SMALL_BACKBONE_EXACT_BYTES, "aux directory fits inside small backbone");
    chk(aux.total_file_bytes > aux.off_file_experts, "aux directory expert offset monotonic");

    const std::vector<uint32_t> good_toks = {0u, 42u, 200006u};
    chk(validate_slqi_runtime_contract(hdr, layers, linears, experts, good_toks.data(), good_toks.size(), 4096u) == ValidationError::OK,
        "valid contract passes");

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

    // 4. Canonical Tree Reduction & Monna 2^7 = 128 Ultrametric Bijection
    uint64_t rng = 0x185B3A9C7D0E4F21ULL;
    float tree_buf[128];
    for (int i = 0; i < 128; ++i) tree_buf[i] = rand_f32_cpu(rng, 4.0f);
    const float r_cpp = canonical_tree_reduce_128_cpu(tree_buf);
    chk(std::isfinite(r_cpp), "canonical_tree_reduce_128_cpu finite");

    std::array<uint32_t, 16> ball_counts{};
    std::array<uint8_t, 128> seen{};
    for (uint32_t e = 0u; e < 128u; ++e) {
        const uint32_t m = monna7_u32(e);
        chk(m < 128u && seen[m] == 0u, "monna7_u32 bijection");
        seen[m] = 1u;
        ball_counts[monna_ball_idx(e)] += 1u;
    }
    for (uint32_t b = 0u; b < 16u; ++b) {
        chk(ball_counts[b] == 8u, "monna_ball_idx 8 experts per dyadic ball");
    }

    // 5. Non-tautological ClassLRU / HYST_2 Kirchhoff & arena conservation check (+ negative corruption test)
    {
        uint32_t hot_count = 0u;
        for (const auto& ex : experts) hot_count += ex.is_hot_vram;
        chk(hot_count == hdr.hot_expert_slots, "HYST_2 hot slot tally exact");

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
            "HYST_2 Kirchhoff invariants valid bijection & disjoint arena");
        voff[1][0] = 150ULL;
        chk(verify_hyst2_kirchhoff_invariants(ih, e2s, s2e, voff, esz, hcap, 3u, 400ULL) > 0ULL,
            "HYST_2 Kirchhoff invariants catch overlapping VRAM spans");
        voff[1][0] = 200ULL;
        e2s[0][2] = -1;
        chk(verify_hyst2_kirchhoff_invariants(ih, e2s, s2e, voff, esz, hcap, 3u, 400ULL) > 0ULL,
            "HYST_2 Kirchhoff invariants catch broken bijection");
    }

    // 6. 8x8 Woodbury-Cayley Inverse & Transform Parity vs FP64 Reference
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

    // 7. Riccati Contraction, Adaptive K(t), & Negative Controls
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

        std::vector<float> pd_small(256, 0.01f);
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd_small.data(), 256u, 3u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_RICCATI_RHO_GE_LIMIT,
            "refuses rho >= 0.618");

        std::vector<float> c_div(256, -2.0f);
        chk(evaluate_riccati_adaptive_halt(p.data(), c_div.data(), nullptr, 256u, 2u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_S164_STEP_DIVERGENCE,
            "refuses step divergence / negative cosine");

        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd.data(), 256u, 6u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_LOOP_K_INVALID,
            "refuses K=6 out-of-range");
        chk(evaluate_riccati_adaptive_halt(p.data(), c.data(), pd.data(), 256u, 0u, 0.05f, rho, sr, cv, halt) == ValidationError::ERR_LOOP_K_INVALID,
            "refuses K=0 out-of-range");
    }

    // 8. Cold Crossover B* Dispatch
    chk(dispatch_cold_to_avx512(1u, false), "B=1 L0..19 -> AVX-512");
    chk(!dispatch_cold_to_avx512(2u, false), "B=2 L0..19 -> GPU MMA");
    chk(dispatch_cold_to_avx512(2u, true), "B=2 L20..23 4.5bpw -> AVX-512");
    chk(!dispatch_cold_to_avx512(3u, true), "B=3 L20..23 4.5bpw -> GPU MMA");

    // 9. V2 Contracts: SWAR127, ClassLRU CRF(128), Watchdog, LoopCD-Hidden d_2027 Guard, Double-GS Riccati
    {
        for (int sample = 0; sample < 64; ++sample) {
            uint64_t packed = 0ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t v = static_cast<uint8_t>(1u + (splitmix64_cpu(rng) % 127ULL));
                packed |= (static_cast<uint64_t>(v) << (8 * b));
            }
            uint64_t neg_chk = 0ULL;
            chk(swar127_in_domain_u64(packed), "SWAR127 valid domain check");
            chk(swar_negate_u64_127_checked(packed, neg_chk), "SWAR127 checked valid");
            const uint64_t neg = swar_negate_u64_127(packed);
            chk(neg == neg_chk, "SWAR127 checked == unchecked");
            for (int b = 0; b < 8; ++b) {
                const uint8_t orig = static_cast<uint8_t>((packed >> (8 * b)) & 0xFFu);
                const uint8_t got  = static_cast<uint8_t>((neg >> (8 * b)) & 0xFFu);
                chk(static_cast<uint8_t>(orig + got) == 0u, "SWAR127 byte two's complement exact");
            }
        }
        const uint64_t bad_swar[3] = {0x0101010101010001ULL, 0x0101018001010101ULL, 0x01010101FF010101ULL};
        for (uint64_t bw : bad_swar) {
            uint64_t bad_out = 0xDEADBEEFULL;
            chk(!swar127_in_domain_u64(bw), "SWAR127 rejects out-of-domain sample");
            chk(!swar_negate_u64_127_checked(bw, bad_out) && bad_out == 0ULL, "SWAR127 checked fails closed");
            chk(swar_negate_u64_127(bw) == 0ULL, "SWAR127 fails closed to 0");
        }
        chk(std::fabs(crf_decay_rate(128u) - std::exp(-std::log(2.0) / 128.0)) < 1.0e-12, "ClassLRU CRF(128) continuous decay exact");
        chk(crf_8tier_mult(0u) == 1.0 && std::fabs(crf_8tier_mult(128u) - 0.5) < 1.0e-12 &&
            std::fabs(crf_8tier_mult(256u) - 0.25) < 1.0e-12 && crf_8tier_mult(512u) < 0.09,
            "ClassLRU selftest-contract 8-tier curve half_life=128 exact & monotonic");

        // Watchdog traps poisoned_u32 / ded / iris / refusal strictly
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

        std::vector<float> hp(HIDDEN_SIZE, 1.0f), hc(HIDDEN_SIZE, 2.0f), ho(HIDDEN_SIZE, 0.0f);
        hc[2027] = 120.0f;
        loopcd_hidden_extrap_cpu(hp.data(), hc.data(), ho.data(), HIDDEN_SIZE, 0.5f, 8.0f);
        chk(std::fabs(ho[0] - 2.5f) < 1.0e-5f, "LoopCD-Hidden extrapolates normal channels");
        chk(std::fabs(ho[2027] - 120.0f) < 1.0e-5f, "LoopCD-Hidden outlier guard keeps d_2027 untouched");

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
        chk(std::fabs(h_p3[0] - 0.7f) < 1.0e-6f && std::fabs(h_p3[1] + 0.3f) < 1.0e-6f,
            "Riccati p=3 preserved-subspace leak <= 1e-6");

        apply_riccati_cayley_extrapolation_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), qkeep.data(),
            nullptr, nullptr, nullptr, h_p4.data(), 128u, 2u, 0.55f, 0.0f, 0.60f, 0.55f, 0.60f);
        double sq_p4 = 0.0;
        for (float v : h_p4) sq_p4 += static_cast<double>(v) * static_cast<double>(v);
        chk(std::sqrt(sq_p4) <= 0.6001, "Riccati p=4 contracts ||step|| <= 0.60 * ||prev_delta||");
    }

    uint32_t r_bits = 0u;
    std::memcpy(&r_bits, &r_cpp, sizeof(r_bits));
    std::printf("{\"mode\":\"cpu-selftest\",\"status\":\"%s\",\"fails\":%d,"
                "\"hot_exit45\":%u,\"hot_soa\":%u,\"hot_h1\":%u,"
                "\"exit45_vram_gib\":%.3f,\"tree_bits\":\"0x%08x\"}\n",
                fails == 0 ? "PASS" : "FAIL", fails,
                kArenaExit45_T4096.hot_slots_total,
                kArenaSoA_Collapsed_T1024.hot_slots_total,
                kArenaH1_Collapsed_T4096.hot_slots_total,
                static_cast<double>(kArenaExit45_T4096.total_vram_with_driver_bytes) / (1024.0 * 1024.0 * 1024.0),
                r_bits);
    return fails == 0 ? 0 : 1;
}
