#ifndef SILQING_ENGINE_HPP_INCLUDED
#define SILQING_ENGINE_HPP_INCLUDED

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "silqing_arena.hpp"
#include "silqing_slqi.hpp"

#ifndef SILQING_COLD_JOB_DEFINED
#define SILQING_COLD_JOB_DEFINED
extern "C" {
typedef struct {
    const void*     w13_ptr;
    const uint16_t* w13_sc;
    const void*     w2_ptr;
    const uint16_t* w2_sc;
    float           weight;
    int32_t         tok_idx;
    int32_t         is_45bpw;
} SilqingColdJob;

int silqing_avx512_run_cold_batch(
    const float* x_batch,
    int n_tokens,
    int n_jobs,
    const SilqingColdJob* jobs,
    float* y_accum_batch,
    SilqingSecdedStats* out_stats
);
}
#endif

namespace silqing {

struct LinearDeviceView {
    const uint64_t* w_u64;
    const uint16_t* w_sc;
    const uint16_t* w_bf16;
    uint32_t out_dim;
    uint32_t in_dim;
    bool is_bf16;
};

struct LayerDeviceView {
    const uint16_t* in_norm_or_q_bf16;
    const uint16_t* k_norm_bf16;
    const uint16_t* v_norm_bf16;
    const uint16_t* post_attn_norm_bf16;
    const uint16_t* q_norm_scale_bf16;
    const uint16_t* rel_norm_scale_bf16;
    const uint16_t* rel_proj_t_bf16;
    const uint16_t* sink_proj_bf16;
    const float* attn_input_q_f32;
    const float* mlp_input_q_f32;
    const uint16_t* k_sconv_a_bf16;
    const uint16_t* k_sconv_b_bf16;
    const uint16_t* v_sconv_a_bf16;
    const uint16_t* v_sconv_b_bf16;
    const uint16_t* post_attn_sconv_bf16;
    const uint16_t* post_mlp_sconv_bf16;
    const uint16_t* router_bf16;
    const float* router_bias_f32;
    const uint16_t* p223a_w1_bf16;
    const uint16_t* p223a_w2_bf16;
    const float* wb_u8_f32;
    const float* wb_v8_f32;
    float* wb_inv64_f32;
    float wb_alpha;
    float gamma_damp;
    const uint16_t* msg_down_bf16[4];
    const uint16_t* msg_fg_bf16[4];
    const uint16_t* msg_mg_bf16[4];
    LinearDeviceView lin[6];
};

inline uint64_t splitmix64_rht_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void fill_rht_mask4(uint32_t seed, uint32_t out_mask[4]) noexcept {
    uint64_t st = static_cast<uint64_t>(seed);
    out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = 0u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        // bit = 1 means sign -1, bit = 0 means sign +1 (matches Python splitmix64 helper)
        if ((splitmix64_rht_next(st) & 1ULL) != 0ULL) {
            out_mask[i >> 5] |= (1u << (i & 31u));
        }
    }
}

inline bool init_kv_rht_constant_tables(KVMode mode = KVMode::HAD163_3BK_2BV) {
    uint32_t kd[NUM_LAYERS][4]{}, ks[NUM_LAYERS][4]{}, vd[NUM_LAYERS][4]{}, vs[NUM_LAYERS][4]{};
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        fill_rht_mask4(KV_RHT_D_SEED_BASE + l * 2u + 0u, kd[l]);
        fill_rht_mask4(KV_RHT_S_SEED_BASE + l * 2u + 0u, ks[l]);
        fill_rht_mask4(KV_RHT_D_SEED_BASE + l * 2u + 1u, vd[l]);
        fill_rht_mask4(KV_RHT_S_SEED_BASE + l * 2u + 1u, vs[l]);
    }
    const float k3_init[8] = {
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
    };
    const float v2_init[8] = {
        -1.5104176f, -0.4527800f,  0.4527800f,  1.5104176f,
         0.0f,        0.0f,        0.0f,        0.0f
    };
    const float* v_init = (mode == KVMode::HAD163_3BK_3BV) ? k3_init : v2_init;
    return cudaMemcpyToSymbol(c_kv_k_dmask, kd, sizeof(kd)) == cudaSuccess &&
           cudaMemcpyToSymbol(c_kv_k_smask, ks, sizeof(ks)) == cudaSuccess &&
           cudaMemcpyToSymbol(c_kv_v_dmask, vd, sizeof(vd)) == cudaSuccess &&
           cudaMemcpyToSymbol(c_kv_v_smask, vs, sizeof(vs)) == cudaSuccess &&
           cudaMemcpyToSymbol(c_kv_k_cent, k3_init, sizeof(k3_init)) == cudaSuccess &&
           cudaMemcpyToSymbol(c_kv_v_cent, v_init, sizeof(v2_init)) == cudaSuccess;
}

// Static GPU selftest covering parity, safety, and Had.16.3 requirements (incl. H_8 x Had.16.3 + FP8 on sm_86)
inline int run_selftest_gpu_full() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::fprintf(stderr, "No CUDA GPU available for --selftest-gpu\n");
        return 1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    auto ck = [](cudaError_t e, const char* w) -> bool {
        if (e == cudaSuccess) return true;
        std::fprintf(stderr, "CUDA error at %s: %s\n", w, cudaGetErrorString(e));
        return false;
    };

    // 1. 0-ULP Canonical tree_reduce_128 probe vs CPU
    constexpr uint32_t N_RED = 4096u;
    std::vector<float> h_red(N_RED * 128u);
    for (uint32_t i = 0u; i < N_RED * 128u; ++i) {
        const float s = static_cast<float>(static_cast<int32_t>(i % 97u) - 48) * 0.03125f;
        h_red[i] = s * (1.0f + 0.001f * static_cast<float>(i & 7u));
    }
    float *d_red_in = nullptr, *d_red_out = nullptr;
    if (!ck(cudaMalloc(&d_red_in, h_red.size() * 4u), "malloc red_in")) return 1;
    if (!ck(cudaMalloc(&d_red_out, N_RED * 4u), "malloc red_out")) return 1;
    if (!ck(cudaMemcpy(d_red_in, h_red.data(), h_red.size() * 4u, cudaMemcpyHostToDevice), "h2d red")) return 1;
    tree_reduce_canonical128_sm86_kernel<<<N_RED, 128>>>(d_red_in, d_red_out, N_RED);
    if (!ck(cudaDeviceSynchronize(), "sync red")) return 1;
    std::vector<float> h_red_out(N_RED);
    if (!ck(cudaMemcpy(h_red_out.data(), d_red_out, N_RED * 4u, cudaMemcpyDeviceToHost), "d2h red")) return 1;
    uint64_t ulp_tree = 0ULL;
    for (uint32_t b = 0u; b < N_RED; ++b) {
        const float cpu_v = canonical_tree_reduce_128_cpu(&h_red[b * 128u]);
        uint32_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &cpu_v, 4u);
        std::memcpy(&bb, &h_red_out[b], 4u);
        if (ba != bb) ++ulp_tree;
    }
    cudaFree(d_red_in);
    cudaFree(d_red_out);

    // 2. Pack Form B 3.125 bpw & 4.5 bpw on GPU -> 0 SEC, 0 DED, 0-ULP parity vs AVX-512, 3/3 SEC + 3/3 DED + 1/1 IRIS
    constexpr uint32_t ROWS = 64u, DIM = 512u;
    std::vector<float> h_w(ROWS * DIM), h_x(DIM);
    for (uint32_t i = 0u; i < ROWS * DIM; ++i) {
        h_w[i] = std::sin(static_cast<float>(i) * 0.137f) * 0.45f;
    }
    for (uint32_t i = 0u; i < DIM; ++i) {
        h_x[i] = std::cos(static_cast<float>(i) * 0.091f) * 0.8f;
    }

    float *d_w = nullptr, *d_x = nullptr, *d_y = nullptr;
    uint8_t *d_p3 = nullptr;
    uint16_t *d_s3 = nullptr, *d_s4 = nullptr;
    uint64_t *d_w4 = nullptr;
    int8_t *d_xh = nullptr, *d_xm = nullptr, *d_xl = nullptr;
    float *d_xsc = nullptr;
    int32_t *d_xsum = nullptr;
    HoloSphereRazorCanary64 *d_can = nullptr;

    if (!ck(cudaMalloc(&d_w, h_w.size() * 4u), "malloc w")) return 1;
    if (!ck(cudaMalloc(&d_x, DIM * 4u), "malloc x")) return 1;
    if (!ck(cudaMalloc(&d_y, ROWS * 4u), "malloc y")) return 1;
    if (!ck(cudaMalloc(&d_p3, ROWS * (DIM / 128u) * 48u), "malloc p3")) return 1;
    if (!ck(cudaMalloc(&d_s3, ROWS * (DIM / 128u) * 2u), "malloc s3")) return 1;
    if (!ck(cudaMalloc(&d_w4, ROWS * (DIM / 32u) * 16u), "malloc w4")) return 1;
    if (!ck(cudaMalloc(&d_s4, ROWS * (DIM / 32u) * 2u), "malloc s4")) return 1;
    if (!ck(cudaMalloc(&d_xh, DIM), "malloc xh")) return 1;
    if (!ck(cudaMalloc(&d_xm, DIM), "malloc xm")) return 1;
    if (!ck(cudaMalloc(&d_xl, DIM), "malloc xl")) return 1;
    if (!ck(cudaMalloc(&d_xsc, (DIM / 32u) * 4u), "malloc xsc")) return 1;
    if (!ck(cudaMalloc(&d_xsum, (DIM / 32u) * 4u), "malloc xsum")) return 1;
    if (!ck(cudaMalloc(&d_can, sizeof(HoloSphereRazorCanary64)), "malloc can")) return 1;

    if (!ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4u, cudaMemcpyHostToDevice), "h2d w")) return 1;
    if (!ck(cudaMemcpy(d_x, h_x.data(), DIM * 4u, cudaMemcpyHostToDevice), "h2d x")) return 1;
    if (!ck(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)), "memset can")) return 1;

    pack_formb_3125bpw_g128_sm86<<<ROWS * (DIM / 128u), 128>>>(d_w, d_p3, d_s3, ROWS, DIM);
    pack_formb_45bpw_g32_sm86<<<(ROWS * (DIM / 32u) + 3u) / 4u, 128>>>(d_w, d_w4, d_s4, ROWS, DIM);
    stageB_parallel_h4_q22_sm86<<<((DIM / 32u) + 15u) / 16u, 128>>>(d_x, d_xh, d_xm, d_xl, d_xsc, d_xsum, DIM / 32u);
    gemv_b1_a16_3bpw_dp4a22_sm86<<<ROWS, 128>>>(d_p3, d_s3, d_xh, d_xm, d_xl, d_xsc, d_xsum, d_y, ROWS, DIM, d_can);
    if (!ck(cudaDeviceSynchronize(), "sync pack+gemv")) return 1;

    std::vector<uint8_t> h_p3(ROWS * (DIM / 128u) * 48u);
    std::vector<uint16_t> h_s3(ROWS * (DIM / 128u));
    std::vector<float> h_y_gpu(ROWS), h_y_avx(ROWS);
    SilqingActQ22 act_avx{};
    HoloSphereRazorCanary64 h_can{};

    if (!ck(cudaMemcpy(h_p3.data(), d_p3, h_p3.size(), cudaMemcpyDeviceToHost), "d2h p3")) return 1;
    if (!ck(cudaMemcpy(h_s3.data(), d_s3, h_s3.size() * 2u, cudaMemcpyDeviceToHost), "d2h s3")) return 1;
    if (!ck(cudaMemcpy(h_y_gpu.data(), d_y, ROWS * 4u, cudaMemcpyDeviceToHost), "d2h y3")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h can")) return 1;

    const uint32_t clean_sec = h_can.sec_count_u32;
    const uint32_t clean_ded = h_can.ded_count_u32;

    silqing_quant_act22_h4_c(h_x.data(), static_cast<int>(DIM), &act_avx);
    SilqingSecdedStats st3{};
    silqing_avx512_gemv_3125bpw_rows(&act_avx, h_p3.data(), h_s3.data(), h_y_avx.data(), 0, static_cast<int>(ROWS), &st3);
    uint64_t ulp_3bpw = 0ULL;
    double max_avx_gpu_diff = 0.0;
    for (uint32_t r = 0u; r < ROWS; ++r) {
        max_avx_gpu_diff = std::max<double>(max_avx_gpu_diff, std::fabs(double(h_y_gpu[r]) - double(h_y_avx[r])));
        uint32_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &h_y_gpu[r], 4u);
        std::memcpy(&bb, &h_y_avx[r], 4u);
        if (ba != bb) ++ulp_3bpw;
    }

    // Check 4.5bpw clean parity too
    std::vector<float> h_y4_gpu(ROWS), h_y4_avx(ROWS);
    std::vector<uint64_t> h_w4(ROWS * (DIM / 32u) * 2u);
    std::vector<uint16_t> h_s4(ROWS * (DIM / 32u));
    if (!ck(cudaMemcpy(h_w4.data(), d_w4, h_w4.size() * 8u, cudaMemcpyDeviceToHost), "d2h w4")) return 1;
    if (!ck(cudaMemcpy(h_s4.data(), d_s4, h_s4.size() * 2u, cudaMemcpyDeviceToHost), "d2h s4")) return 1;
    if (!ck(cudaMemset(d_can, 0, sizeof(h_can)), "reset can 45")) return 1;
    gemv_b1_dp4a22_sm86<<<ROWS, 128>>>(d_w4, d_s4, d_xh, d_xm, d_xl, d_xsc, d_xsum, d_y, ROWS, DIM, d_can);
    if (!ck(cudaDeviceSynchronize(), "sync gemv45")) return 1;
    if (!ck(cudaMemcpy(h_y4_gpu.data(), d_y, ROWS * 4u, cudaMemcpyDeviceToHost), "d2h y4")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h can4")) return 1;
    const uint32_t clean_sec45 = h_can.sec_count_u32;
    const uint32_t clean_ded45 = h_can.ded_count_u32;
    SilqingSecdedStats st4{};
    silqing_avx512_gemv_45bpw_rows(&act_avx, h_w4.data(), h_s4.data(), h_y4_avx.data(), 0, static_cast<int>(ROWS), &st4);
    double max_45_diff = 0.0;
    for (uint32_t r = 0u; r < ROWS; ++r) {
        max_45_diff = std::max<double>(max_45_diff, std::fabs(double(h_y4_gpu[r]) - double(h_y4_avx[r])));
    }

    // 3. Inject 3/3 single-bit errors (SEC) -> verify healed output & count == 3
    std::vector<uint64_t> h_w4_sec = h_w4;
    for (int k = 0; k < 3; ++k) h_w4_sec[k * 4] ^= (1ULL << 12);
    if (!ck(cudaMemset(d_can, 0, sizeof(h_can)), "reset can sec")) return 1;
    if (!ck(cudaMemcpy(d_w4, h_w4_sec.data(), h_w4_sec.size() * 8u, cudaMemcpyHostToDevice), "h2d sec")) return 1;
    gemv_b1_dp4a22_sm86<<<ROWS, 128>>>(d_w4, d_s4, d_xh, d_xm, d_xl, d_xsc, d_xsum, d_y, ROWS, DIM, d_can);
    if (!ck(cudaDeviceSynchronize(), "sync sec")) return 1;
    std::vector<float> h_y_sec(ROWS);
    if (!ck(cudaMemcpy(h_y_sec.data(), d_y, ROWS * 4u, cudaMemcpyDeviceToHost), "d2h ysec")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h can sec")) return 1;
    const uint32_t sec_hits = h_can.sec_count_u32;
    const uint32_t sec_ded = h_can.ded_count_u32;
    double sec_heal_diff = 0.0;
    for (uint32_t r = 0u; r < ROWS; ++r) {
        sec_heal_diff = std::max<double>(sec_heal_diff, std::fabs(double(h_y_sec[r]) - double(h_y4_gpu[r])));
    }

    // 4. Inject 3/3 double-bit errors (DED) -> verify DED count >= 3 & SafeHalt poisoned
    std::vector<uint64_t> h_w4_ded = h_w4;
    for (int k = 0; k < 3; ++k) h_w4_ded[k * 4] ^= ((1ULL << 12) | (1ULL << 20));
    if (!ck(cudaMemset(d_can, 0, sizeof(h_can)), "reset can ded")) return 1;
    if (!ck(cudaMemcpy(d_w4, h_w4_ded.data(), h_w4_ded.size() * 8u, cudaMemcpyHostToDevice), "h2d ded")) return 1;
    gemv_b1_dp4a22_sm86<<<ROWS, 128>>>(d_w4, d_s4, d_xh, d_xm, d_xl, d_xsc, d_xsum, d_y, ROWS, DIM, d_can);
    if (!ck(cudaDeviceSynchronize(), "sync ded")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h can ded")) return 1;
    const uint32_t ded_hits = h_can.ded_count_u32;
    const bool ded_poisoned = (h_can.poisoned_u32 != 0u);

    // 5. 1/1 IRIS Canary trap (compute expected signature on clean buffer, verify 0-mismatch, then poison)
    uint32_t *d_mem = nullptr, *d_rc = nullptr;
    if (!ck(cudaMalloc(&d_mem, 256u * 4u), "malloc iris_mem")) return 1;
    if (!ck(cudaMalloc(&d_rc, 4u), "malloc iris_rc")) return 1;
    std::vector<uint32_t> h_iris(256u, 0xA5A55A5Au);
    if (!ck(cudaMemcpy(d_mem, h_iris.data(), 256u * 4u, cudaMemcpyHostToDevice), "h2d iris clean")) return 1;
    uint32_t zero_sig = 0u;
    if (!ck(cudaMemcpyToSymbol(c_iris_expected_sig_u32, &zero_sig, sizeof(uint32_t)), "clear iris sig")) return 1;
    if (!ck(cudaMemset(d_can, 0, sizeof(h_can)), "reset can iris clean")) return 1;
    iris_canary_finalize_sm86<<<1, 128>>>(d_mem, 256u, 0u, d_can, d_rc);
    if (!ck(cudaDeviceSynchronize(), "sync iris clean")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h iris clean")) return 1;
    uint32_t clean_sig = (h_can.iris_runtime_crc_u32 != 0u) ? h_can.iris_runtime_crc_u32 : 1u;
    if (!ck(cudaMemcpyToSymbol(c_iris_expected_sig_u32, &clean_sig, sizeof(uint32_t)), "set iris sig")) return 1;
    h_iris[7] = 0xDEADBEEFu; // inject corruption
    if (!ck(cudaMemcpy(d_mem, h_iris.data(), 256u * 4u, cudaMemcpyHostToDevice), "h2d iris poison")) return 1;
    if (!ck(cudaMemset(d_can, 0, sizeof(h_can)), "reset can iris")) return 1;
    iris_canary_finalize_sm86<<<1, 128>>>(d_mem, 256u, 0u, d_can, d_rc);
    if (!ck(cudaDeviceSynchronize(), "sync iris")) return 1;
    uint32_t h_rc = 0u;
    if (!ck(cudaMemcpy(&h_rc, d_rc, 4u, cudaMemcpyDeviceToHost), "d2h iris rc")) return 1;
    if (!ck(cudaMemcpy(&h_can, d_can, sizeof(h_can), cudaMemcpyDeviceToHost), "d2h iris can")) return 1;
    const uint32_t iris_traps = (h_rc != 0u && h_can.poisoned_u32 != 0u && h_can.iris_mismatch_count_u32 == 1u) ? 1u : 0u;
    cudaFree(d_mem); cudaFree(d_rc);

    // 6. Hoisted 256 B Woodbury + Cayley orthogonality norm_drift & overhead <= 5%
    std::vector<float> h_u8(HIDDEN_SIZE * 8u), h_v8(HIDDEN_SIZE * 8u), h_inv_cpu(64u), h_inv_gpu(64u);
    for (uint32_t i = 0u; i < HIDDEN_SIZE * 8u; ++i) {
        h_u8[i] = 0.02f * std::sin(static_cast<float>(i) * 0.031f);
        h_v8[i] = 0.02f * std::cos(static_cast<float>(i) * 0.027f);
    }
    const float wb_alpha = 0.5f;
    std::vector<float> h_m(64u, 0.0f);
    for (uint32_t a = 0u; a < 8u; ++a) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            double s = (a == b) ? 1.0 : 0.0;
            for (uint32_t i = 0u; i < HIDDEN_SIZE; ++i) s += wb_alpha * double(h_v8[a * HIDDEN_SIZE + i]) * double(h_u8[b * HIDDEN_SIZE + i]);
            h_m[a * 8u + b] = static_cast<float>(s);
        }
    }
    invert_8x8_cpu(h_m.data(), h_inv_cpu.data());
    float *d_u8 = nullptr, *d_v8 = nullptr, *d_inv = nullptr, *d_hvec = nullptr;
    if (!ck(cudaMalloc(&d_u8, h_u8.size() * 4u), "malloc u8")) return 1;
    if (!ck(cudaMalloc(&d_v8, h_v8.size() * 4u), "malloc v8")) return 1;
    if (!ck(cudaMalloc(&d_inv, 64u * 4u), "malloc inv")) return 1;
    if (!ck(cudaMalloc(&d_hvec, HIDDEN_SIZE * 4u), "malloc hvec")) return 1;
    if (!ck(cudaMemcpy(d_u8, h_u8.data(), h_u8.size() * 4u, cudaMemcpyHostToDevice), "h2d u8")) return 1;
    if (!ck(cudaMemcpy(d_v8, h_v8.data(), h_v8.size() * 4u, cudaMemcpyHostToDevice), "h2d v8")) return 1;
    std::vector<float> h_vec(HIDDEN_SIZE);
    double n0_sq = 0.0;
    for (uint32_t i = 0u; i < HIDDEN_SIZE; ++i) {
        h_vec[i] = std::sin(static_cast<float>(i) * 0.019f);
        n0_sq += double(h_vec[i]) * double(h_vec[i]);
    }
    if (!ck(cudaMemcpy(d_hvec, h_vec.data(), HIDDEN_SIZE * 4u, cudaMemcpyHostToDevice), "h2d hvec")) return 1;
    woodbury_inv8_sm86<<<1, 128>>>(d_u8, d_v8, d_inv, HIDDEN_SIZE, wb_alpha);
    if (!ck(cudaDeviceSynchronize(), "sync wb_inv")) return 1;
    if (!ck(cudaMemcpy(h_inv_gpu.data(), d_inv, 64u * 4u, cudaMemcpyDeviceToHost), "d2h inv")) return 1;
    double wb_err = 0.0;
    for (int k = 0; k < 64; ++k) wb_err = std::max<double>(wb_err, std::fabs(double(h_inv_gpu[k]) - double(h_inv_cpu[k])));

    std::vector<float> h_skew_v(HIDDEN_SIZE * 8u);
    for (uint32_t i = 0u; i < HIDDEN_SIZE * 8u; ++i) h_skew_v[i] = -h_u8[i];
    if (!ck(cudaMemcpy(d_v8, h_skew_v.data(), h_skew_v.size() * 4u, cudaMemcpyHostToDevice), "h2d skew")) return 1;
    cayley_woodbury_apply_sm86<<<1, 128>>>(d_hvec, d_u8, d_v8, HIDDEN_SIZE, 0.5f);
    if (!ck(cudaDeviceSynchronize(), "sync cayley")) return 1;
    std::vector<float> h_vec_after(HIDDEN_SIZE);
    if (!ck(cudaMemcpy(h_vec_after.data(), d_hvec, HIDDEN_SIZE * 4u, cudaMemcpyDeviceToHost), "d2h hvec")) return 1;
    double n1_sq = 0.0;
    for (uint32_t i = 0u; i < HIDDEN_SIZE; ++i) n1_sq += double(h_vec_after[i]) * double(h_vec_after[i]);
    const double norm_drift = std::fabs(std::sqrt(n1_sq) - std::sqrt(n0_sq)) / (std::sqrt(n0_sq) + 1.0e-12);

    constexpr size_t D2D_SZ = 64ULL << 20;
    void *d_src = nullptr, *d_dst = nullptr;
    if (!ck(cudaMalloc(&d_src, D2D_SZ), "malloc d2d src")) return 1;
    if (!ck(cudaMalloc(&d_dst, D2D_SZ), "malloc d2d dst")) return 1;
    cudaEvent_t ev0{}, ev1{};
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < 8; ++it) cudaMemcpy(d_dst, d_src, D2D_SZ, cudaMemcpyDeviceToDevice);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float d2d_ms = 0.0f;
    cudaEventElapsedTime(&d2d_ms, ev0, ev1);
    const double d2d_gb_s = (double(8ULL * D2D_SZ) / 1.0e9) / std::max(1.0e-6, double(d2d_ms) * 1.0e-3);

    cudaEventRecord(ev0);
    for (int it = 0; it < 12; ++it) cayley_woodbury_apply_sm86<<<1, 128>>>(d_hvec, d_u8, d_v8, HIDDEN_SIZE, 0.5f);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float wb_12_ms = 0.0f;
    cudaEventElapsedTime(&wb_12_ms, ev0, ev1);
    const double wb_overhead_pct = (double(wb_12_ms) / 15.0) * 100.0;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_src); cudaFree(d_dst);
    cudaFree(d_u8); cudaFree(d_v8); cudaFree(d_inv); cudaFree(d_hvec);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_p3); cudaFree(d_s3);
    cudaFree(d_w4); cudaFree(d_s4); cudaFree(d_xh); cudaFree(d_xm); cudaFree(d_xl);
    cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_can);

    // 4. Silqing 2.0: H_8 x Had.16.3 sm_86 fwd->inv orthogonality + FP8 E4M3FN/E5M2 bit-exactness
    double h8_gpu_rt_err = 1.0;
    uint32_t fp8_e4_ok = 0u, fp8_e5_ok = 0u;
    if (init_kv_rht_constant_tables(KVMode::HAD163_3BK_2BV)) {
        float *d_hx = nullptr, *d_hy = nullptr, *d_hr = nullptr;
        uint8_t *d_fe4 = nullptr, *d_fe5 = nullptr;
        if (ck(cudaMalloc(&d_hx, 128u * 4u), "m hx") &&
            ck(cudaMalloc(&d_hy, 128u * 4u), "m hy") &&
            ck(cudaMalloc(&d_hr, 128u * 4u), "m hr") &&
            ck(cudaMalloc(&d_fe4, 128u), "m fe4") &&
            ck(cudaMalloc(&d_fe5, 128u), "m fe5")) {
            std::vector<float> h_hx(128u), h_hr(128u);
            for (uint32_t i = 0u; i < 128u; ++i) h_hx[i] = std::sin(static_cast<float>(i) * 0.271f) * 1.75f;
            std::vector<uint8_t> h_fe4(128u, 0u), h_fe5(128u, 0u);
            cudaMemcpy(d_hx, h_hx.data(), 128u * 4u, cudaMemcpyHostToDevice);
            cudaMemset(d_fe4, 0, 128u);
            cudaMemset(d_fe5, 0, 128u);
            selftest_h8had163_kv_roundtrip_sm86<<<1, 128>>>(d_hx, d_hy, d_hr, d_fe4, d_fe5, 5u);
            if (ck(cudaDeviceSynchronize(), "sync h8 rt")) {
                cudaMemcpy(h_hr.data(), d_hr, 128u * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_fe4.data(), d_fe4, 128u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_fe5.data(), d_fe5, 128u, cudaMemcpyDeviceToHost);
                h8_gpu_rt_err = 0.0;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    h8_gpu_rt_err = std::max<double>(h8_gpu_rt_err, std::fabs(double(h_hx[i]) - double(h_hr[i])));
                }
                for (uint32_t c = 1u; c <= 0x7Eu; ++c) if (h_fe4[c] == static_cast<uint8_t>(c)) ++fp8_e4_ok;
                for (uint32_t c = 1u; c <= 0x7Bu; ++c) if (h_fe5[c] == static_cast<uint8_t>(c)) ++fp8_e5_ok;
            }
        }
        if (d_hx) cudaFree(d_hx);
        if (d_hy) cudaFree(d_hy);
        if (d_hr) cudaFree(d_hr);
        if (d_fe4) cudaFree(d_fe4);
        if (d_fe5) cudaFree(d_fe5);
    }

    const bool ok = (ulp_tree == 0ULL && clean_sec == 0u && clean_ded == 0u &&
                     clean_sec45 == 0u && clean_ded45 == 0u &&
                     st3.sec_repaired == 0u && st3.ded_trapped == 0u &&
                     st4.sec_repaired == 0u && st4.ded_trapped == 0u &&
                     ulp_3bpw == 0ULL && max_avx_gpu_diff <= 1.0e-4 && max_45_diff <= 1.0e-4 &&
                     sec_hits == 3u && sec_ded == 0u && sec_heal_diff <= 1.0e-5 &&
                     ded_hits >= 3u && ded_poisoned && iris_traps == 1u &&
                     wb_err <= 1.0e-6 && norm_drift <= 1.0e-5 && wb_overhead_pct <= 5.0 &&
                     h8_gpu_rt_err <= 1.0e-5 && fp8_e4_ok == 126u && fp8_e5_ok == 123u);

    std::printf(
        "{\"mode\":\"selftest-gpu\",\"gpu\":\"%s\",\"sm\":\"%d.%d\","
        "\"tree_reduce_ulp_mismatches\":%llu,"
        "\"gpu_cpu_3bpw_mismatches\":%llu,"
        "\"avx_gpu_3bpw_max_diff\":%.3e,"
        "\"avx_gpu_45bpw_max_diff\":%.3e,"
        "\"clean_sec\":%u,\"clean_ded\":%u,"
        "\"sec_3of3_hits\":%u,\"sec_heal_max_diff\":%.3e,"
        "\"ded_3of3_hits\":%u,\"ded_safe_halt\":%s,"
        "\"iris_1of1_trap\":%u,"
        "\"woodbury_max_diff\":%.3e,\"cayley_norm_drift\":%.3e,\"woodbury_overhead_pct\":%.3f,"
        "\"h8_had163_gpu_rt_err\":%.3e,\"fp8_e4m3_exact\":%u,\"fp8_e5m2_exact\":%u,"
        "\"d2d_gb_per_s\":%.2f,\"status\":\"%s\"}\n",
        prop.name, prop.major, prop.minor,
        static_cast<unsigned long long>(ulp_tree),
        static_cast<unsigned long long>(ulp_3bpw),
        max_avx_gpu_diff, max_45_diff,
        clean_sec, clean_ded,
        sec_hits, sec_heal_diff,
        ded_hits, ded_poisoned ? "true" : "false",
        iris_traps,
        wb_err, norm_drift, wb_overhead_pct,
        h8_gpu_rt_err, fp8_e4_ok, fp8_e5_ok,
        d2d_gb_s, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

struct ForwardStats {
    uint64_t hyst_hits;
    uint64_t hyst_misses;
    uint64_t hyst_swaps;
    uint64_t lru_swaps;
    uint64_t lru_filtered_swaps;
    uint64_t kirchhoff_imbalance;
    uint64_t secded_sec;
    uint64_t secded_ded;
    uint64_t p223a_hits;
    uint64_t p223a_total;
    uint64_t dyn_vram_delta_bytes;
    double mean_k;
    double p223a_stall_ratio;
    double p223c_max_diff;
    uint64_t vram_used_bytes;
    uint32_t hot_slots_active;
};

struct StepBreakdown {
    double embed_ms = 0.0;
    double attn_rtr_ms = 0.0;
    double attn_msg_ms = 0.0;
    double attn_qkv_ms = 0.0;
    double attn_core_ms = 0.0;
    double attn_oproj_ms = 0.0;
    double hot_moe_ms = 0.0;
    double moe_sync_ms = 0.0;
    double moe_b1_ms = 0.0;
    double moe_b2_ms = 0.0;
    double moe_b2_w13_ms = 0.0;
    double moe_b2_sw_ms = 0.0;
    double moe_b2_w2_ms = 0.0;
    double moe_b3_ms = 0.0;
    double cold_cpu_ms = 0.0;
    double cold_pcie_ms = 0.0;
    double post_mlp_ms = 0.0;
    double cayley_riccati_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_ms = 0.0;
    uint64_t cold_layers = 0ULL;
    uint64_t cold_jobs = 0ULL;
    uint64_t gcold_unpref = 0ULL;
    uint64_t gcold_pref = 0ULL;
    uint64_t sum_nb1 = 0ULL;
    uint64_t sum_nb2 = 0ULL;
    uint64_t sum_nb3 = 0ULL;
};

class SilqingEngine {
public:
    SilqingEngine() = default;
    ~SilqingEngine() { destroy(); }

    void destroy_graphs() {
        for (int i = 0; i < 72; ++i) {
            if (graph_attn_rtr_[i]) { cudaGraphExecDestroy(graph_attn_rtr_[i]); graph_attn_rtr_[i] = nullptr; }
            if (graph_post_mlp_[i]) { cudaGraphExecDestroy(graph_post_mlp_[i]); graph_post_mlp_[i] = nullptr; }
            graph_valid_[i] = false;
            graph_post_valid_[i] = false;
        }
        if (graph_post_l19_exit_) { cudaGraphExecDestroy(graph_post_l19_exit_); graph_post_l19_exit_ = nullptr; }
        graph_post_l19_exit_valid_ = false;
        for (int i = 0; i < 2; ++i) {
            if (graph_moe_hot_[i]) { cudaGraphExecDestroy(graph_moe_hot_[i]); graph_moe_hot_[i] = nullptr; }
            graph_moe_valid_[i] = false;
        }
    }

    void destroy() {
        cudaDeviceSynchronize();
        destroy_graphs();
        if (ev_dma_)      { cudaEventDestroy(ev_dma_); ev_dma_ = nullptr; }
        if (ev_route_)    { cudaEventDestroy(ev_route_); ev_route_ = nullptr; }
        if (ev_route_dma_){ cudaEventDestroy(ev_route_dma_); ev_route_dma_ = nullptr; }
        if (ev_pred_dma_) { cudaEventDestroy(ev_pred_dma_);  ev_pred_dma_ = nullptr; }
        if (ev_moe_done_) { cudaEventDestroy(ev_moe_done_);  ev_moe_done_ = nullptr; }
        for (int bi = 0; bi < 2; ++bi) {
            if (ev_bank_main_[bi]) { cudaEventDestroy(ev_bank_main_[bi]); ev_bank_main_[bi] = nullptr; }
        }
        if (stream_main_) { cudaStreamDestroy(stream_main_); stream_main_ = nullptr; }
        if (stream_dma_)  { cudaStreamDestroy(stream_dma_);  stream_dma_ = nullptr; }
        if (stream_d2h_)  { cudaStreamDestroy(stream_d2h_);  stream_d2h_ = nullptr; }
        dma_pending_ = false;
        moe_ev_pending_ = false;
        auto cfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cfree(d_p0_); cfree(d_p1_); cfree(d_p1b_); cfree(d_p2_); cfree(d_p3_);
        cfree(d_p4_hot_); cfree(d_kv_cache_); cfree(d_kv_quant_); cfree(d_conv_rings_);
        cfree(d_kv_cal_k_); cfree(d_kv_cal_v_);
        cfree(d_p7_); cfree(d_canary_); cfree(d_hot_masks_);
        cfree(d_aux_work_); cfree(d_s2_work_);
        d_q_keep_col64_ = nullptr;
        d_seq_pos_ = nullptr;
        kv_alloc_bytes_ = 0ULL;
        conv_alloc_bytes_ = 0ULL;
        cal_capture_enabled_ = false;
        cal_k_host_dst_ = nullptr;
        cal_v_host_dst_ = nullptr;
        cal_sample_cap_ = 0u;
        cal_sample_cnt_ = 0u;
        if (h_dma_stage_) { cudaFreeHost(h_dma_stage_); h_dma_stage_ = nullptr; }
        if (h_embed_pin_) { cudaFreeHost(h_embed_pin_); h_embed_pin_ = nullptr; }
        if (h_cold_experts_) {
            if (cold_registered_) { cudaHostUnregister(h_cold_experts_); cold_registered_ = false; }
            std::free(h_cold_experts_);
            h_cold_experts_ = nullptr;
        }
        loaded_ = false;
    }

    bool compute_hetero_kv_offsets() noexcept {
        const uint32_t n_pass_l = (max_k_kv_ <= 1u) ? 24u : (24u + (max_k_kv_ - 1u) * 12u);
        if (n_pass_l > 72u) return false;
        kv_num_pass_layers_ = n_pass_l;
        const uint64_t tok_bytes = kv_bytes_per_tok_layer(kv_mode_);
        uint64_t cur_off = 0ULL;
        for (uint32_t cl = 0u; cl < 72u; ++cl) {
            kv_layer_byte_off_[cl] = 0ULL;
            kv_layer_slots_per_b_[cl] = 0u;
        }
        for (uint32_t cl = 0u; cl < n_pass_l; ++cl) {
            const bool is_full = kv_pass_layer_is_full(cl);
            const uint32_t slots_b = is_full ? kv_slots_per_b_ : std::min<uint32_t>(kv_slots_per_b_, SLIDING_WINDOW);
            if (slots_b == 0u) return false;
            kv_layer_byte_off_[cl] = cur_off;
            kv_layer_slots_per_b_[cl] = slots_b;
            const uint64_t layer_bytes = static_cast<uint64_t>(max_b_) * slots_b * tok_bytes;
            cur_off += layer_bytes;
        }
        kv_alloc_bytes_ = cur_off;
        return cur_off > 0ULL;
    }

    bool load_slqi(
        const std::string& path,
        uint32_t max_b = 16u,
        uint32_t kv_slots = 384u,
        KVMode kv_mode = KVMode::FP32_EXACT,
        uint32_t max_k_kv = 5u,
        bool slots_is_per_b = false
    ) {
        destroy();
        max_b_ = std::max(1u, std::min(16u, max_b));
        kv_mode_ = kv_mode;
        max_k_kv_ = std::max(1u, std::min(5u, max_k_kv));
        if (slots_is_per_b) {
            kv_slots_per_b_ = std::max(1u, std::min(131072u, kv_slots));
            kv_slots_total_ = kv_slots_per_b_ * max_b_;
        } else {
            kv_slots_total_ = std::max(64u, std::min(131072u, kv_slots));
            kv_slots_per_b_ = std::max(1u, kv_slots_total_ / max_b_);
        }
        if (!compute_hetero_kv_offsets()) return false;

        struct stat st_before{};
        const int fd = open_regular_nofollow(path, &st_before);
        if (fd < 0) return false;
        const uint64_t file_sz = static_cast<uint64_t>(st_before.st_size);

        if (!pread_exact(fd, &hdr_, sizeof(hdr_), 0ULL, file_sz)) { close(fd); return false; }
        if (hdr_.magic != SLQI_MAGIC || hdr_.header_crc32 != compute_slqi_header_crc32(hdr_)) {
            close(fd); return false;
        }
        if (hdr_.num_linears > 1024u || hdr_.num_expert_slots > 65536u) { close(fd); return false; }
        if (!pread_exact(fd, layers_.data(), sizeof(SilqiLayerDesc) * NUM_LAYERS, sizeof(SilqiHeader), file_sz)) {
            close(fd); return false;
        }
        linears_.resize(hdr_.num_linears);
        if (!pread_exact(fd, linears_.data(), sizeof(SilqiLinearDesc) * hdr_.num_linears,
                         sizeof(SilqiHeader) + sizeof(SilqiLayerDesc) * NUM_LAYERS, file_sz)) {
            close(fd); return false;
        }
        experts_.resize(hdr_.num_expert_slots);
        if (!pread_exact(fd, experts_.data(), sizeof(SilqiExpertSlotDesc) * hdr_.num_expert_slots,
                         sizeof(SilqiHeader) + sizeof(SilqiLayerDesc) * NUM_LAYERS +
                         sizeof(SilqiLinearDesc) * hdr_.num_linears, file_sz)) {
            close(fd); return false;
        }
        if (!pread_exact(fd, &aux_, sizeof(aux_),
                         sizeof(SilqiHeader) + sizeof(SilqiLayerDesc) * NUM_LAYERS +
                         sizeof(SilqiLinearDesc) * hdr_.num_linears +
                         sizeof(SilqiExpertSlotDesc) * hdr_.num_expert_slots, file_sz)) {
            close(fd); return false;
        }
        const uint32_t dummy_tok = 0u;
        const uint32_t check_kv_cap = std::min<uint32_t>(kv_slots_per_b_, 1024u);
        const auto verr = validate_slqi_runtime_contract(
            hdr_, layers_, linears_, experts_, &dummy_tok, 1u, check_kv_cap, true);
        if (verr != ValidationError::OK) { close(fd); return false; }

        const size_t emb_bytes = static_cast<size_t>(hdr_.padded_vocab_size) * HIDDEN_SIZE * 2ULL;
        if (cudaHostAlloc(&h_embed_pin_, emb_bytes, cudaHostAllocDefault) != cudaSuccess) {
            h_embed_pin_ = nullptr; close(fd); return false;
        }
        if (!pread_exact(fd, h_embed_pin_, emb_bytes, aux_.off_file_embed, file_sz)) { close(fd); return false; }
        if (cudaHostAlloc(&h_dma_stage_, 16ULL << 20, cudaHostAllocDefault) != cudaSuccess) {
            close(fd); return false;
        }

        const uint64_t c0 = (hdr_.wire_variant == static_cast<uint32_t>(WireVariant::ZERO_TABLE_SOA_3125BPW))
            ? EXPERT_3125BPW_SOA_BYTES : EXPERT_30BPW_BYTES;
        const uint64_t c1 = (hdr_.wire_variant == static_cast<uint32_t>(WireVariant::UNIFORM_H1_30BPW))
            ? EXPERT_30BPW_BYTES : EXPERT_45BPW_G32_BYTES;
        const size_t tot_exp_bytes = size_t(20ULL * N_EXPERTS * c0 + 4ULL * N_EXPERTS * c1);
        if (posix_memalign(reinterpret_cast<void**>(&h_cold_experts_), (2ULL << 20), tot_exp_bytes) != 0) {
            close(fd); return false;
        }
        madvise(h_cold_experts_, tot_exp_bytes, MADV_HUGEPAGE);
        if (!pread_exact(fd, h_cold_experts_, tot_exp_bytes, aux_.off_file_experts, file_sz)) {
            close(fd); return false;
        }
        cold_registered_ = (cudaHostRegister(h_cold_experts_, tot_exp_bytes, cudaHostRegisterDefault) == cudaSuccess);

        uint64_t cur_eoff = 0ULL;
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            const uint64_t sz = (l >= 20u) ? c1 : c0;
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                host_exp_off_[l][e] = cur_eoff;
                host_exp_sz_[l][e] = sz;
                cur_eoff += sz;
            }
        }

        if (!init_kv_rht_constant_tables(kv_mode_)) { close(fd); return false; }

        auto cm = [&](auto** ptr, size_t sz) -> bool {
            return cudaMalloc(reinterpret_cast<void**>(ptr), sz) == cudaSuccess;
        };
        if (!cm(&d_p0_, ATTN_P0_WORDS_BYTES + ATTN_P0_SCALES_BYTES) ||
            !cm(&d_p1_, LOOP_168_WO_BYTES) ||
            !cm(&d_p1b_, LOOP_156_CTRL_BYTES) ||
            !cm(&d_p2_, SMALL_BACKBONE_EXACT_BYTES) ||
            !cm(&d_p3_, LM_HEAD_G32_BYTES)) {
            close(fd); return false;
        }

        // Static heterogeneous KV ring (FP32 exact OR H_8 x Had.16.3 packed) + Conv + P7 + Aux + Stage-2 BEFORE carving P4
        const size_t conv_layer_floats = 3ULL * (KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE);
        conv_alloc_bytes_ = static_cast<size_t>(kv_num_pass_layers_) * max_b_ * conv_layer_floats * 4ULL;
        const size_t p7_bytes = 32ULL << 20;
        const size_t aux_bytes = 16ULL << 20;
        const size_t s2_bytes = 18ULL << 20; // 2 x 7 MiB ping-pong cold prefetch + 4 MiB S2/V2 metadata
        bool kv_ok = false;
        if (kv_mode_ == KVMode::FP32_EXACT) {
            kv_ok = cm(&d_kv_cache_, static_cast<size_t>(kv_alloc_bytes_));
        } else {
            kv_ok = cm(&d_kv_quant_, static_cast<size_t>(kv_alloc_bytes_));
        }
        if (!kv_ok ||
            !cm(&d_conv_rings_, conv_alloc_bytes_) ||
            !cm(&d_p7_, p7_bytes) ||
            !cm(&d_canary_, sizeof(HoloSphereRazorCanary64)) ||
            !cm(&d_hot_masks_, NUM_LAYERS * 4u * 4u) ||
            !cm(&d_aux_work_, aux_bytes) ||
            !cm(&d_s2_work_, s2_bytes)) {
            close(fd); return false;
        }
        cudaMemset(d_canary_, 0, sizeof(HoloSphereRazorCanary64));
        d_seq_pos_ = reinterpret_cast<uint32_t*>(d_s2_work_ + (14ULL << 20));
        cudaMemset(d_s2_work_ + (14ULL << 20), 0, (4ULL << 20));

        // Carve P4 strictly within remaining headroom below 6.12 GiB (leaving >= 80 MiB for CUDA graphs + NVML < 6.2 GiB)
        size_t free_b = 0u, tot_b = 0u;
        cudaMemGetInfo(&free_b, &tot_b);
        const uint64_t used_now = tot_b - free_b;
        const uint64_t hard_cap = (MAX_TOTAL_VRAM_CAP_BYTES > (80ULL << 20)) ? (MAX_TOTAL_VRAM_CAP_BYTES - (80ULL << 20)) : MAX_TOTAL_VRAM_CAP_BYTES;
        p4_vram_budget_ = (hard_cap > used_now) ? std::min<uint64_t>(hdr_.hot_bank_vram_bytes, hard_cap - used_now) : 0ULL;
        if (p4_vram_budget_ > 0ULL && !cm(&d_p4_hot_, p4_vram_budget_)) { close(fd); return false; }

        auto load_slab_gpu = [&](uint64_t file_off, size_t bytes, void* d_dst) -> bool {
            size_t done = 0u;
            while (done < bytes) {
                const size_t chunk = std::min<size_t>(bytes - done, 16ULL << 20);
                if (!pread_exact(fd, h_dma_stage_, chunk, file_off + done, file_sz)) return false;
                if (cudaMemcpy(reinterpret_cast<uint8_t*>(d_dst) + done, h_dma_stage_, chunk, cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
                done += chunk;
            }
            return true;
        };
        if (!load_slab_gpu(aux_.off_file_p0, ATTN_P0_WORDS_BYTES + ATTN_P0_SCALES_BYTES, d_p0_) ||
            !load_slab_gpu(aux_.off_file_p1, LOOP_168_WO_BYTES, d_p1_) ||
            !load_slab_gpu(aux_.off_file_p1b, LOOP_156_CTRL_BYTES, d_p1b_) ||
            !load_slab_gpu(aux_.off_file_p2, SMALL_BACKBONE_EXACT_BYTES, d_p2_) ||
            !load_slab_gpu(aux_.off_file_p3, LM_HEAD_G32_BYTES, d_p3_) ||
            !verify_regular_unchanged(fd, st_before)) {
            close(fd); return false;
        }
        close(fd);

        cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&stream_d2h_, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_dma_, cudaEventDisableTiming);
        cudaEventCreate(&ev_route_);
        cudaEventCreateWithFlags(&ev_route_dma_, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_pred_dma_, cudaEventDisableTiming);
        cudaEventCreate(&ev_moe_done_);
        cudaEventCreateWithFlags(&ev_bank_main_[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_bank_main_[1], cudaEventDisableTiming);
        dma_pending_ = false;
        pred_d2h_pending_ = false;
        moe_ev_pending_ = false;
        init_hyst2_tables();
        setup_views();
        collapse_kv_1pass_ = false;
        if (!init_iris_canary()) {
            loaded_ = false;
            return false;
        }
        loaded_ = true;
        precapture_b1_graphs(max_k_kv_);

        cudaMemGetInfo(&free_b, &tot_b);
        vram_used_bytes_ = tot_b - free_b;
        if (vram_used_bytes_ > MAX_TOTAL_VRAM_CAP_BYTES) {
            std::fprintf(stderr, "VRAM %llu exceeds 6.2 GiB cap\n", static_cast<unsigned long long>(vram_used_bytes_));
            loaded_ = false;
            return false;
        }
        return true;
    }

    bool load_synthetic_bench(uint32_t max_b = 16u, uint32_t kv_slots = 384u) {
        destroy();
        max_b_ = std::max(1u, std::min(16u, max_b));
        kv_mode_ = KVMode::FP32_EXACT;
        max_k_kv_ = 5u;
        kv_slots_total_ = std::max(64u, std::min(1024u, kv_slots));
        kv_slots_per_b_ = std::max(1u, kv_slots_total_ / max_b_);
        if (!compute_hetero_kv_offsets()) return false;
        const auto verr = build_silqi_descriptor_table(
            WireVariant::ZERO_TABLE_SOA_3125BPW, 1024u, true, hdr_, layers_, linears_, experts_, 0u, false);
        if (verr != ValidationError::OK) return false;
        aux_ = compute_aux_directory(hdr_, layers_);
        if (!init_kv_rht_constant_tables(kv_mode_)) return false;

        const size_t emb_bytes = static_cast<size_t>(hdr_.padded_vocab_size) * HIDDEN_SIZE * 2ULL;
        if (cudaHostAlloc(&h_embed_pin_, emb_bytes, cudaHostAllocDefault) != cudaSuccess) {
            h_embed_pin_ = nullptr; return false;
        }
        std::memset(h_embed_pin_, 0, emb_bytes);
        if (cudaHostAlloc(&h_dma_stage_, 16ULL << 20, cudaHostAllocDefault) != cudaSuccess) return false;

        const uint64_t c0 = EXPERT_3125BPW_SOA_BYTES;
        const uint64_t c1 = EXPERT_45BPW_G32_BYTES;
        const size_t tot_exp_bytes = size_t(20ULL * N_EXPERTS * c0 + 4ULL * N_EXPERTS * c1);
        if (posix_memalign(reinterpret_cast<void**>(&h_cold_experts_), 64u, tot_exp_bytes) != 0) return false;
        std::memset(h_cold_experts_, 0, tot_exp_bytes);
        uint64_t cur_eoff = 0ULL;
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            const uint64_t sz = (l >= 20u) ? c1 : c0;
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                host_exp_off_[l][e] = cur_eoff;
                host_exp_sz_[l][e] = sz;
                cur_eoff += sz;
            }
        }
        // Zeroed planes satisfy 3.125 bpw & 4.5 bpw even-parity [16,11,4] SECDED (syn=0) cleanly!
        auto cm = [&](auto** ptr, size_t sz) -> bool {
            return cudaMalloc(reinterpret_cast<void**>(ptr), sz) == cudaSuccess;
        };
        const size_t conv_layer_floats = 3ULL * (KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE);
        conv_alloc_bytes_ = static_cast<size_t>(kv_num_pass_layers_) * max_b_ * conv_layer_floats * 4ULL;
        if (!cm(&d_p0_, ATTN_P0_WORDS_BYTES + ATTN_P0_SCALES_BYTES) ||
            !cm(&d_p1_, LOOP_168_WO_BYTES) ||
            !cm(&d_p1b_, LOOP_156_CTRL_BYTES) ||
            !cm(&d_p2_, SMALL_BACKBONE_EXACT_BYTES) ||
            !cm(&d_p3_, LM_HEAD_G32_BYTES) ||
            !cm(&d_kv_cache_, static_cast<size_t>(kv_alloc_bytes_)) ||
            !cm(&d_conv_rings_, conv_alloc_bytes_) ||
            !cm(&d_p7_, 32ULL << 20) ||
            !cm(&d_canary_, sizeof(HoloSphereRazorCanary64)) ||
            !cm(&d_hot_masks_, NUM_LAYERS * 4u * 4u) ||
            !cm(&d_aux_work_, 16ULL << 20) ||
            !cm(&d_s2_work_, 18ULL << 20)) return false;

        d_seq_pos_ = reinterpret_cast<uint32_t*>(d_s2_work_ + (14ULL << 20));
        cudaMemset(d_s2_work_ + (14ULL << 20), 0, (4ULL << 20));
        cudaMemset(d_p0_, 0, ATTN_P0_WORDS_BYTES + ATTN_P0_SCALES_BYTES);
        cudaMemset(d_p1_, 0, LOOP_168_WO_BYTES);
        cudaMemset(d_p1b_, 0, LOOP_156_CTRL_BYTES);
        cudaMemset(d_p2_, 0, SMALL_BACKBONE_EXACT_BYTES);
        cudaMemset(d_p3_, 0, LM_HEAD_G32_BYTES);
        cudaMemset(d_canary_, 0, sizeof(HoloSphereRazorCanary64));

        size_t free_b = 0u, tot_b = 0u;
        cudaMemGetInfo(&free_b, &tot_b);
        const uint64_t used_now = tot_b - free_b;
        const uint64_t hard_cap = (MAX_TOTAL_VRAM_CAP_BYTES > (56ULL << 20)) ? (MAX_TOTAL_VRAM_CAP_BYTES - (56ULL << 20)) : MAX_TOTAL_VRAM_CAP_BYTES;
        p4_vram_budget_ = (hard_cap > used_now) ? std::min<uint64_t>(hdr_.hot_bank_vram_bytes, hard_cap - used_now) : 0ULL;
        if (!cm(&d_p4_hot_, p4_vram_budget_)) return false;

        cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&stream_d2h_, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_dma_, cudaEventDisableTiming);
        cudaEventCreate(&ev_route_);
        cudaEventCreateWithFlags(&ev_route_dma_, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_pred_dma_, cudaEventDisableTiming);
        cudaEventCreate(&ev_moe_done_);
        cudaEventCreateWithFlags(&ev_bank_main_[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_bank_main_[1], cudaEventDisableTiming);
        dma_pending_ = false;
        pred_d2h_pending_ = false;
        moe_ev_pending_ = false;
        init_hyst2_tables();
        setup_views();
        collapse_kv_1pass_ = false;
        if (!init_iris_canary()) {
            loaded_ = false;
            return false;
        }
        loaded_ = true;
        precapture_b1_graphs(max_k_kv_);
        cudaMemGetInfo(&free_b, &tot_b);
        vram_used_bytes_ = tot_b - free_b;
        loaded_ = (vram_used_bytes_ <= MAX_TOTAL_VRAM_CAP_BYTES);
        return loaded_;
    }

    bool init_iris_canary() {
        iris_enabled_ = false;
        iris_expected_crc_ = 0u;
        if (!d_p2_ || !d_canary_ || !d_s2_work_) return false;
        uint32_t zero_sig = 0u;
        if (cudaMemcpyToSymbol(c_iris_expected_sig_u32, &zero_sig, sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMemset(d_canary_, 0, sizeof(HoloSphereRazorCanary64)) != cudaSuccess) return false;
        uint32_t* d_iris_rc = reinterpret_cast<uint32_t*>(d_s2_work_ + (14ULL << 20) + 64u);
        iris_canary_finalize_sm86<<<1, 128>>>(
            reinterpret_cast<const uint32_t*>(d_p2_), 1024u, 0u, d_canary_, d_iris_rc);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        HoloSphereRazorCanary64 h_can{};
        if (cudaMemcpy(&h_can, d_canary_, sizeof(h_can), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        iris_expected_crc_ = (h_can.iris_runtime_crc_u32 != 0u) ? h_can.iris_runtime_crc_u32 : 1u;
        if (cudaMemcpyToSymbol(c_iris_expected_sig_u32, &iris_expected_crc_, sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMemset(d_canary_, 0, sizeof(HoloSphereRazorCanary64)) != cudaSuccess) return false;
        iris_enabled_ = true;
        return true;
    }

    void set_collapse_kv_1pass(bool en) {
        if (collapse_kv_1pass_ == en) return;
        collapse_kv_1pass_ = en;
        if (loaded_) {
            destroy_graphs();
            precapture_b1_graphs(max_k_kv_);
        }
    }

    bool collapse_kv_1pass() const { return collapse_kv_1pass_; }

    LayerHotEntry make_hot_entry(uint32_t l, uint32_t slot) const {
        LayerHotEntry ent{};
        const uint8_t* w13_p = d_p4_hot_ + hot_slot_vram_off_[l][slot];
        ent.w13_p = w13_p;
        if (l >= 20u) {
            ent.w13_s = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 72ULL * 16ULL);
            ent.w2_p = w13_p + (EXPERT_45BPW_G32_BYTES * 2ULL) / 3ULL;
            ent.w2_s = reinterpret_cast<const uint16_t*>(ent.w2_p + 2304ULL * 36ULL * 16ULL);
        } else {
            ent.w13_s = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 18ULL * 48ULL);
            ent.w2_p = w13_p + (EXPERT_3125BPW_SOA_BYTES * 2ULL) / 3ULL;
            ent.w2_s = reinterpret_cast<const uint16_t*>(ent.w2_p + 2304ULL * 9ULL * 48ULL);
        }
        return ent;
    }

    LayerHotEntry* hot_table_dev() const {
        return reinterpret_cast<LayerHotEntry*>(d_aux_work_ + (15ULL << 20));
    }

    void lru_cache_push_back(
        uint32_t l, uint16_t e,
        uint8_t (&head)[NUM_LAYERS], uint8_t (&tail)[NUM_LAYERS], uint32_t (&sz)[NUM_LAYERS],
        uint8_t (&prev)[NUM_LAYERS][N_EXPERTS], uint8_t (&next)[NUM_LAYERS][N_EXPERTS], bool (&in)[NUM_LAYERS][N_EXPERTS]
    ) {
        const uint8_t idx = static_cast<uint8_t>(e);
        prev[l][idx] = tail[l];
        next[l][idx] = 255u;
        if (tail[l] != 255u) next[l][tail[l]] = idx;
        else head[l] = idx;
        tail[l] = idx;
        in[l][idx] = true;
        ++sz[l];
    }

    void lru_cache_touch(
        uint32_t l, uint16_t e,
        uint8_t (&head)[NUM_LAYERS], uint8_t (&tail)[NUM_LAYERS], uint32_t (&sz)[NUM_LAYERS],
        uint8_t (&prev)[NUM_LAYERS][N_EXPERTS], uint8_t (&next)[NUM_LAYERS][N_EXPERTS], bool (&in)[NUM_LAYERS][N_EXPERTS],
        uint64_t& swap_counter
    ) {
        const uint8_t idx = static_cast<uint8_t>(e);
        if (in[l][idx]) {
            if (tail[l] == idx) return;
            const uint8_t p = prev[l][idx], n = next[l][idx];
            if (p != 255u) next[l][p] = n; else head[l] = n;
            if (n != 255u) prev[l][n] = p; else tail[l] = p;
            prev[l][idx] = tail[l];
            next[l][idx] = 255u;
            if (tail[l] != 255u) next[l][tail[l]] = idx;
            else head[l] = idx;
            tail[l] = idx;
        } else {
            if (hot_cap_[l] == 0u) return;
            if (sz[l] >= hot_cap_[l] && head[l] != 255u) {
                const uint8_t vh = head[l];
                const uint8_t nh = next[l][vh];
                head[l] = nh;
                if (nh != 255u) prev[l][nh] = 255u; else tail[l] = 255u;
                prev[l][vh] = next[l][vh] = 255u;
                in[l][vh] = false;
                --sz[l];
            }
            lru_cache_push_back(l, e, head, tail, sz, prev, next, in);
            ++swap_counter;
        }
    }

    void lru_o1_push_back(uint32_t l, uint16_t e) {
        lru_cache_push_back(l, e, lru_head_, lru_tail_, lru_sz_, lru_prev_, lru_next_, lru_in_);
    }

    void lru_o1_touch(uint32_t l, uint16_t e) {
        lru_cache_touch(l, e, lru_head_, lru_tail_, lru_sz_, lru_prev_, lru_next_, lru_in_, lru_swaps_);
    }

    void flru_o1_touch(uint32_t l, uint16_t e) {
        lru_cache_touch(l, e, flru_head_, flru_tail_, flru_sz_, flru_prev_, flru_next_, flru_in_, lru_filtered_swaps_);
    }

    void init_hyst2_tables() {
        // Fill P4 greedily in descending HYST_2 3x loop-weighted priority order strictly within p4_vram_budget_
        struct Cand { double sc; uint32_t l; uint32_t e; uint64_t sz; };
        std::vector<Cand> cands;
        cands.reserve(TOTAL_EXPERTS);
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            hot_cap_[l] = 0u;
            lru_head_[l] = lru_tail_[l] = 255u;
            lru_sz_[l] = 0u;
            flru_head_[l] = flru_tail_[l] = 255u;
            flru_sz_[l] = 0u;
            hyst_step_seq_[l] = 0u;
            cpu_share_ghost_[l][0] = cpu_share_ghost_[l][1] = 0ULL;
            for (uint32_t b = 0u; b < 16u; ++b) ball_mass_[l][b] = 0.0;
            const double mult = (l >= LOOP_START && l < LOOP_END) ? 1.45 : ((l >= 20u) ? 0.95 : 1.00);
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                hyst_scores_[l][e] = 0.0;
                crf_scores_[l][e] = 0.0;
                last_hit_step_[l][e] = 0u;
                hyst_ontime_[l][e] = 0u;
                hyst_hits_exp_[l][e] = 0u;
                hyst_unvisited_[l][e] = 0u;
                is_hot_[l][e] = false;
                eid_to_slot_[l][e] = -1;
                lru_in_[l][e] = false;
                lru_prev_[l][e] = lru_next_[l][e] = 255u;
                flru_in_[l][e] = false;
                flru_prev_[l][e] = flru_next_[l][e] = 255u;
                cands.push_back({mult / double(e + 16u), l, e, host_exp_sz_[l][e]});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.sc != b.sc) return a.sc > b.sc;
            if (a.l != b.l) return a.l < b.l;
            return a.e < b.e;
        });
        uint64_t off = 0ULL;
        hot_slots_active_ = 0u;
        for (const auto& c : cands) {
            if (off + c.sz <= p4_vram_budget_) {
                const uint32_t sidx = hot_cap_[c.l]++;
                is_hot_[c.l][c.e] = true;
                hyst_ontime_[c.l][c.e] = 24u;
                hot_slot_eid_[c.l][sidx] = static_cast<uint16_t>(c.e);
                hot_slot_vram_off_[c.l][sidx] = off;
                eid_to_slot_[c.l][c.e] = static_cast<int32_t>(sidx);
                lru_o1_push_back(c.l, static_cast<uint16_t>(c.e));
                lru_cache_push_back(c.l, static_cast<uint16_t>(c.e), flru_head_, flru_tail_, flru_sz_, flru_prev_, flru_next_, flru_in_);
                cudaMemcpy(d_p4_hot_ + off, h_cold_experts_ + host_exp_off_[c.l][c.e], c.sz, cudaMemcpyHostToDevice);
                off += c.sz;
                ++hot_slots_active_;
            }
        }
        std::vector<LayerHotEntry> h_tbl(TOTAL_EXPERTS);
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                const int32_t s = eid_to_slot_[l][e];
                if (s >= 0) h_tbl[l * N_EXPERTS + e] = make_hot_entry(l, static_cast<uint32_t>(s));
            }
        }
        cudaMemcpy(hot_table_dev(), h_tbl.data(), h_tbl.size() * sizeof(LayerHotEntry), cudaMemcpyHostToDevice);
        sync_hot_masks_gpu();
        hyst_hits_ = hyst_misses_ = hyst_swaps_ = lru_swaps_ = lru_filtered_swaps_ = kirchhoff_ = 0ULL;
        cpu_secded_sec_ = cpu_secded_ded_ = 0ULL;
        p223a_hits_ = p223a_total_ = 0ULL;
        p223a_stall_s_ = 0.0;
        p223a_serial_s_ = 0.0;
        dma_ring_idx_ = 0u;
        cur_prefetch_l_ = -1;
        cur_prefetch_cnt_ = 0u;
        std::memset(prev_active_valid_, 0, sizeof(prev_active_valid_));
    }

    void reset_stats() {
        hyst_hits_ = hyst_misses_ = hyst_swaps_ = lru_swaps_ = lru_filtered_swaps_ = kirchhoff_ = 0ULL;
        cpu_secded_sec_ = cpu_secded_ded_ = 0ULL;
        p223a_hits_ = p223a_total_ = 0ULL;
        p223a_stall_s_ = 0.0;
        p223a_serial_s_ = 0.0;
        cudaMemset(d_canary_, 0, sizeof(HoloSphereRazorCanary64));
    }

    void reset_kv_cache() {
        if (d_kv_cache_ && kv_alloc_bytes_ > 0ULL) cudaMemset(d_kv_cache_, 0, static_cast<size_t>(kv_alloc_bytes_));
        if (d_kv_quant_ && kv_alloc_bytes_ > 0ULL) cudaMemset(d_kv_quant_, 0, static_cast<size_t>(kv_alloc_bytes_));
        if (d_conv_rings_ && conv_alloc_bytes_ > 0ULL) cudaMemset(d_conv_rings_, 0, conv_alloc_bytes_);
        cudaStreamSynchronize(stream_main_);
        cudaStreamSynchronize(stream_dma_);
        if (stream_d2h_) cudaStreamSynchronize(stream_d2h_);
        cur_pos_ = 0u;
        cur_prefetch_l_ = -1;
        cur_prefetch_cnt_ = 0u;
        bank_main_pending_[0] = bank_main_pending_[1] = false;
        std::memset(prev_active_valid_, 0, sizeof(prev_active_valid_));
    }

    bool set_kv_centroids(const float k_cent[8], const float v_cent[8]) {
        if (!loaded_ || !k_cent || !v_cent) return false;
        for (int i = 0; i < 8; ++i) {
            if (!std::isfinite(k_cent[i]) || !std::isfinite(v_cent[i])) return false;
        }
        cudaStreamSynchronize(stream_main_);
        if (cudaMemcpyToSymbol(c_kv_k_cent, k_cent, 8u * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpyToSymbol(c_kv_v_cent, v_cent, 8u * sizeof(float)) != cudaSuccess) return false;
        return true;
    }

    bool snapshot_conv_rings_to_host(std::vector<uint8_t>& out_buf) {
        if (!loaded_ || !d_conv_rings_ || conv_alloc_bytes_ == 0u) return false;
        out_buf.resize(conv_alloc_bytes_);
        cudaStreamSynchronize(stream_main_);
        return cudaMemcpy(out_buf.data(), d_conv_rings_, conv_alloc_bytes_, cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    bool restore_conv_rings_from_host(const std::vector<uint8_t>& buf) {
        if (!loaded_ || !d_conv_rings_ || buf.size() != conv_alloc_bytes_) return false;
        cudaStreamSynchronize(stream_main_);
        return cudaMemcpy(d_conv_rings_, buf.data(), conv_alloc_bytes_, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool begin_cal_capture(float* h_k_dst, float* h_v_dst, uint32_t max_vecs) {
        if (!loaded_ || !h_k_dst || !h_v_dst || max_vecs == 0u) return false;
        if (!d_kv_cal_k_ && cudaMalloc(&d_kv_cal_k_, KV_DIM * sizeof(float)) != cudaSuccess) return false;
        if (!d_kv_cal_v_ && cudaMalloc(&d_kv_cal_v_, KV_DIM * sizeof(float)) != cudaSuccess) return false;
        cal_k_host_dst_ = h_k_dst;
        cal_v_host_dst_ = h_v_dst;
        cal_sample_cap_ = max_vecs;
        cal_sample_cnt_ = 0u;
        cal_capture_enabled_ = true;
        return true;
    }

    uint32_t end_cal_capture() {
        cal_capture_enabled_ = false;
        const uint32_t n = cal_sample_cnt_;
        cal_k_host_dst_ = nullptr;
        cal_v_host_dst_ = nullptr;
        cal_sample_cap_ = 0u;
        return n;
    }

    void sync_layer_hot_mask_async(uint32_t l) {
        uint32_t* mask = reinterpret_cast<uint32_t*>(h_dma_stage_ + (14ULL << 20) + static_cast<size_t>(l) * 16ULL);
        mask[0] = mask[1] = mask[2] = mask[3] = 0u;
        for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
            if (is_hot_[l][e]) mask[e >> 5] |= (1u << (e & 31u));
        }
        cudaMemcpyAsync(d_hot_masks_ + l * 4u, mask, 16u, cudaMemcpyHostToDevice, stream_dma_);
    }

    void sync_hot_masks_gpu() {
        uint32_t masks[NUM_LAYERS][4]{};
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                if (is_hot_[l][e]) masks[l][e >> 5] |= (1u << (e & 31u));
            }
        }
        cudaMemcpy(d_hot_masks_, masks, sizeof(masks), cudaMemcpyHostToDevice);
    }

    bool set_loop_tensor_bf16(uint32_t loop_l_idx, uint32_t kind, uint32_t msg_slot, const uint16_t* data_bf16, size_t n_u16) {
        if (!loaded_ || loop_l_idx >= 12u) return false;
        if (kind == 0u) {
            const uint64_t off = static_cast<uint64_t>(loop_l_idx) * HIDDEN_SIZE * Q_DIM * 2ULL;
            return cudaMemcpy(d_p1_ + off, data_bf16, n_u16 * 2ULL, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        uint64_t off = 0ULL;
        if (kind == 1u) off = aux_.p1b_loop_gate_off[loop_l_idx];
        else if (kind == 2u && msg_slot < 4u) off = aux_.p1b_msg_down_off[loop_l_idx][msg_slot];
        else if (kind == 3u && msg_slot < 4u) off = aux_.p1b_msg_fg_off[loop_l_idx][msg_slot];
        else if (kind == 4u && msg_slot < 4u) off = aux_.p1b_msg_mg_off[loop_l_idx][msg_slot];
        else return false;
        return cudaMemcpy(d_p1b_ + off, data_bf16, n_u16 * 2ULL, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool set_cayley_params(uint32_t loop_l_idx, const float* u8, const float* v8, const float* inv64,
                           float alpha, float gamma_damp, float beta_min) {
        if (!loaded_ || loop_l_idx >= 12u) return false;
        const uint32_t l = LOOP_START + loop_l_idx;
        auto& lv = lview_[l];
        if (u8) cudaMemcpy(const_cast<float*>(lv.wb_u8_f32), u8, HIDDEN_SIZE * 8u * 4u, cudaMemcpyHostToDevice);
        if (v8) cudaMemcpy(const_cast<float*>(lv.wb_v8_f32), v8, HIDDEN_SIZE * 8u * 4u, cudaMemcpyHostToDevice);
        if (inv64) {
            cudaMemcpy(lv.wb_inv64_f32, inv64, 64u * 4u, cudaMemcpyHostToDevice);
            cudaMemcpyToSymbol(c_wb_inv_256b, inv64, 256u);
        }
        lv.wb_alpha = alpha;
        lv.gamma_damp = gamma_damp;
        beta_min_ = beta_min;
        return true;
    }

    bool set_loop_relax_p3(float beta_p3, float alpha_p3) {
        if (!loaded_) return false;
        beta_p3_ = beta_p3;
        alpha_p3_ = alpha_p3;
        destroy_graphs();
        precapture_b1_graphs(max_k_kv_);
        return true;
    }

    bool set_riccati_s2(bool enable, float eta_p3, float eta_p4, float alpha_cay, float rho_guard,
                        const float* q_keep_col64_f32, uint32_t rank_keep) {
        return set_riccati_v2(enable ? 1u : 0u, eta_p3, eta_p4, alpha_cay, rho_guard,
                              0.50f, 0.54f, q_keep_col64_f32, rank_keep);
    }

    // V2 Riccati-Cayley controller: mode 0=RAW_LOOP(msg_beta=1,wb=0), 1=RICCATI_S2(p=3 S97 zero-leak, p>=4 total contraction), 2=LEGACY_EULER
    bool set_riccati_v2(uint32_t mode, float eta_p3, float eta_p4, float alpha_cay, float rho_guard,
                        float beta_keep_p4, float rho_total_p4,
                        const float* q_keep_col64_f32, uint32_t rank_keep) {
        if (!loaded_) return false;
        riccati_mode_ = mode;
        riccati_s2_enabled_ = (mode == 1u);
        eta_p3_ = eta_p3;
        eta_p4_ = eta_p4;
        riccati_alpha_ = alpha_cay;
        riccati_rho_guard_ = rho_guard;
        riccati_beta_keep_p4_ = beta_keep_p4;
        riccati_rho_total_p4_ = rho_total_p4;
        riccati_rank_keep_ = std::min<uint32_t>(64u, rank_keep);
        if (q_keep_col64_f32 != nullptr && riccati_rank_keep_ > 0u && d_s2_work_ != nullptr) {
            d_q_keep_col64_ = reinterpret_cast<float*>(d_s2_work_ + (17ULL << 20));
            cudaMemcpy(d_q_keep_col64_, q_keep_col64_f32,
                       static_cast<size_t>(HIDDEN_SIZE) * riccati_rank_keep_ * 4ULL, cudaMemcpyHostToDevice);
        } else {
            d_q_keep_col64_ = nullptr;
            riccati_rank_keep_ = 0u;
        }
        destroy_graphs();
        precapture_b1_graphs(max_k_kv_);
        return true;
    }

    bool set_loopcd_v2(float omega_k1, float omega_k2, float omega_k3, float omega_k4, float outlier_rms_thresh) {
        if (!loaded_) return false;
        loopcd_omega_k1_ = omega_k1;
        loopcd_omega_k2_ = omega_k2;
        loopcd_omega_k3_ = omega_k3;
        loopcd_omega_k4_ = omega_k4;
        loopcd_outlier_thresh_ = outlier_rms_thresh;
        return true;
    }

    bool set_adaptive_gate(bool enable, uint32_t k_min, uint32_t k_max, float tau_res, float tau_ent) {
        return set_adaptive_v2(enable, k_min, k_max, tau_res * 0.25f, tau_res, 0.96f, tau_ent, loopcd_outlier_thresh_);
    }

    bool set_adaptive_v2(bool enable, uint32_t k_min, uint32_t k_max,
                         float tau_res_k1, float tau_res_k2,
                         float tau_cos_k1, float tau_cos_k2, float outlier_rms_thresh) {
        if (!loaded_) return false;
        adaptive_gate_enabled_ = enable;
        adaptive_k_min_ = std::max(1u, std::min(5u, k_min));
        adaptive_k_max_ = std::max(adaptive_k_min_, std::min(5u, k_max));
        adaptive_tau_res_k1_ = tau_res_k1;
        adaptive_tau_res_ = tau_res_k2;
        adaptive_tau_cos_k1_ = tau_cos_k1;
        adaptive_tau_ent_ = tau_cos_k2;
        loopcd_outlier_thresh_ = outlier_rms_thresh;
        return true;
    }

    void set_p223a_topm(uint32_t top_m) {
        p223a_top_m_ = std::max(8u, std::min(32u, top_m));
        destroy_graphs();
        if (loaded_) precapture_b1_graphs(5u);
    }

    bool set_p223a_predictor(uint32_t layer_idx, const uint16_t* w1_bf16, const uint16_t* w2_bf16) {
        if (!loaded_ || layer_idx >= NUM_LAYERS) return false;
        auto& lv = lview_[layer_idx];
        if (w1_bf16) cudaMemcpy(const_cast<uint16_t*>(lv.p223a_w1_bf16), w1_bf16, P223A_PRED_HIDDEN * HIDDEN_SIZE * 2ULL, cudaMemcpyHostToDevice);
        if (w2_bf16) cudaMemcpy(const_cast<uint16_t*>(lv.p223a_w2_bf16), w2_bf16, N_EXPERTS * P223A_PRED_HIDDEN * 2ULL, cudaMemcpyHostToDevice);
        return true;
    }

    bool step(
        const uint32_t* tokens_b,
        uint32_t B,
        uint32_t seq_pos,
        uint32_t k_passes,
        float tau_halt,
        float* out_logits_f32,
        float* out_pass_orbits_f32,
        uint32_t* out_k_used_b,
        bool measure_p223c = false,
        double* out_p223c_diff = nullptr,
        bool use_cold_avx = true,
        bool capture_only = false,
        StepBreakdown* bd = nullptr,
        float* out_gate_probe8 = nullptr
    ) {
        if (!loaded_ || B == 0u || B > max_b_ || k_passes == 0u || k_passes > max_k_kv_ || k_passes > MAX_LOOP_PASSES) return false;
        const uint32_t cache_slots_per_b = (max_b_ * kv_slots_per_b_) / B;
        if (cache_slots_per_b == 0u) return false;
        if (!capture_only && !kv_pos_in_bounds(static_cast<int64_t>(seq_pos), cache_slots_per_b)) return false;
        (void)measure_p223c;
        (void)out_p223c_diff;
        auto fail_closed_step = [&]() {
            if (out_logits_f32 != nullptr) {
                std::memset(out_logits_f32, 0, static_cast<size_t>(B) * UNPADDED_VOCAB_SIZE * sizeof(float));
            }
            if (out_pass_orbits_f32 != nullptr) {
                std::memset(out_pass_orbits_f32, 0, static_cast<size_t>(k_passes) * B * HIDDEN_SIZE * sizeof(float));
            }
            if (stream_main_) cudaStreamSynchronize(stream_main_);
            if (stream_dma_) cudaStreamSynchronize(stream_dma_);
            if (stream_d2h_) cudaStreamSynchronize(stream_d2h_);
            (void)cudaGetLastError();
            dma_pending_ = false;
            pred_d2h_pending_ = false;
            moe_ev_pending_ = false;
            bank_main_pending_[0] = bank_main_pending_[1] = false;
        };
        const auto t_step0 = std::chrono::steady_clock::now();
        auto mark_ms = [&](double& dst, const std::chrono::steady_clock::time_point& t0) {
            cudaStreamSynchronize(stream_main_);
            dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        std::chrono::steady_clock::time_point t_prof0;

        if (!capture_only) {
            cudaMemcpyAsync(d_seq_pos_, &seq_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_main_);
        }
        cur_prefetch_l_ = -1;
        cur_prefetch_cnt_ = 0u;
        std::memset(prev_active_valid_, 0, sizeof(prev_active_valid_));

        float* d_h_cur      = reinterpret_cast<float*>(d_p7_);                        // [B, 2304]
        float* d_h_tmp      = d_h_cur + B * HIDDEN_SIZE;                              // [B, 2304]
        float* d_h_res      = d_h_tmp + B * HIDDEN_SIZE;                              // [B, 2304]
        float* d_h_norm     = d_h_res + B * HIDDEN_SIZE;                              // [B, 2304]
        float* d_qkv_cat    = d_h_norm + B * HIDDEN_SIZE;                             // [B, 8576]
        float* d_q_h        = d_qkv_cat + B * 8576u;                                  // [B, 3*2304]
        float* d_attn_part  = d_q_h + B * 3u * HIDDEN_SIZE;                           // [B, 24, 4, 128]
        float* d_attn_m     = d_attn_part + B * 24u * 4u * HEAD_DIM;
        float* d_attn_l     = d_attn_m + B * 24u * 4u;
        float* d_sinks      = d_attn_l + B * 24u * 4u;                                // [B, 24]
        float* d_dyn_w      = d_sinks + B * N_Q_HEADS;                                // [B, 32]
        float* d_block_st   = d_dyn_w + B * 32u;                                      // [6, B, 2304]
        float* d_pre_h      = d_block_st + 6u * B * HIDDEN_SIZE;                      // [B, 2304]
        float* d_pre_b      = d_pre_h + B * HIDDEN_SIZE;                              // [2, B, 2304]
        float* d_prev_msg_b = d_pre_b + 2u * B * HIDDEN_SIZE;                         // [2, B, 2304]
        float* d_msgs       = d_prev_msg_b + 2u * B * HIDDEN_SIZE;                    // [B, 4, 2304]
        float* d_msg_lat    = d_msgs + B * 4u * HIDDEN_SIZE;                          // [B, 64]
        float* d_mlp_gu     = d_msg_lat + B * 64u;                                    // [8, 2304] or [B, 2304]
        float* d_mlp_mid    = d_mlp_gu + std::max(8u, B) * (2u * MOE_INTER);          // [B, 1152]
        float* d_mlp_out    = d_mlp_mid + B * MOE_INTER;                              // [B, 2304]
        float* d_exp_y      = d_mlp_out + B * HIDDEN_SIZE;                            // [8, 2304] or [B, 2304]
        float* d_cold_y     = d_exp_y + std::max(8u, B) * HIDDEN_SIZE;                // [B, 2304]
        float* d_exit_prev  = d_cold_y + B * HIDDEN_SIZE;                             // [B, 2304]
        float* d_exit_cur   = d_exit_prev + B * HIDDEN_SIZE;                          // [B, 2304]
        float* d_exit_pdelta= d_exit_cur + B * HIDDEN_SIZE;                           // [B, 2304]
        float* d_router_sc  = d_exit_pdelta + B * HIDDEN_SIZE;                        // [B, 128]
        float* d_p223a_hid  = d_router_sc + B * N_EXPERTS;                            // [128]
        float* d_mg_rms2    = d_p223a_hid + P223A_PRED_HIDDEN;                        // [B, 2]
        uint8_t* d_cold_exp_buf = reinterpret_cast<uint8_t*>(d_p7_) + (26ULL << 20);

        int8_t* d_xh        = reinterpret_cast<int8_t*>(d_aux_work_);                 // [B, 3072]
        int8_t* d_xm        = d_xh + B * Q_DIM;
        int8_t* d_xl        = d_xm + B * Q_DIM;
        float* d_xsc        = reinterpret_cast<float*>(d_xl + B * Q_DIM);             // [B, 96]
        int32_t* d_xsumq    = reinterpret_cast<int32_t*>(d_xsc + B * (Q_DIM / 32u));  // [B, 96]
        int8_t* d_xh_mid    = reinterpret_cast<int8_t*>(d_xsumq + B * (Q_DIM / 32u));
        int8_t* d_xm_mid    = d_xh_mid + 8u * MOE_INTER;
        int8_t* d_xl_mid    = d_xm_mid + 8u * MOE_INTER;
        float* d_xsc_mid    = reinterpret_cast<float*>(d_xl_mid + 8u * MOE_INTER);
        int32_t* d_xsum_mid = reinterpret_cast<int32_t*>(d_xsc_mid + 8u * (MOE_INTER / 32u));
        __half* d_ahi       = reinterpret_cast<__half*>(d_xsum_mid + 8u * (MOE_INTER / 32u)); // [B, 3072]
        __half* d_alo       = d_ahi + B * Q_DIM;                                         // [B, 3072]
        __half* d_ahi_mid   = d_alo + B * Q_DIM;                                         // [B, 1152]
        __half* d_alo_mid   = d_ahi_mid + B * MOE_INTER;                                 // [B, 1152]
        uint16_t* d_abf16   = reinterpret_cast<uint16_t*>(d_alo_mid + B * MOE_INTER);    // [B, 3072]
        uint16_t* d_emb_row = d_abf16 + B * Q_DIM;                                       // [B, 2304]
        uint32_t* d_exp_ids = reinterpret_cast<uint32_t*>(d_emb_row + B * HIDDEN_SIZE);  // [B, 8]
        float* d_exp_w      = reinterpret_cast<float*>(d_exp_ids + B * TOP_K_EXPERTS);     // [B, 8]
        uint32_t* d_cold_bm = reinterpret_cast<uint32_t*>(d_exp_w + B * TOP_K_EXPERTS);    // [B, 4]
        uint32_t* d_pred_bm = d_cold_bm + B * 4u;                                          // [8] (ping-pong)
        uint32_t* d_halt_flag = d_pred_bm + 8u;                                            // [1]
        float* d_logits     = reinterpret_cast<float*>(d_halt_flag + 1u);                  // [B, 200058]

        // V2.1 subbuffers inside d_s2_work_ (18 MiB total: 2 x 7 MiB ping-pong + 4 MiB meta)
        uint8_t* d_s2_meta      = d_s2_work_ + (14ULL << 20);
        uint32_t* d_pred_all_bm = reinterpret_cast<uint32_t*>(d_s2_meta + 256ULL);
        uint32_t* d_pred_cold_bm= reinterpret_cast<uint32_t*>(d_s2_meta + 512ULL);
        uint32_t* d_prev_act_bm = reinterpret_cast<uint32_t*>(d_s2_meta + 768ULL);
        uint16_t* d_abf16_hi    = reinterpret_cast<uint16_t*>(d_s2_meta + (32ULL << 10));
        uint16_t* d_abf16_lo    = d_abf16_hi + 16u * Q_DIM;
        uint16_t* d_abf16_md    = reinterpret_cast<uint16_t*>(d_s2_meta + 2621440ULL); // free 2.5 MiB slot inside 4 MiB meta
        int8_t*   d_b16_xh      = reinterpret_cast<int8_t*>(d_s2_meta + 229376ULL);
        int8_t*   d_b16_xm      = d_b16_xh + 49152ULL;
        int8_t*   d_b16_xl      = d_b16_xm + 49152ULL;
        float*    d_b16_xsc     = reinterpret_cast<float*>(d_b16_xl + 49152ULL);
        int32_t*  d_b16_xsumq   = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(d_b16_xsc) + 6144ULL);

        if (!capture_only) {
            if (bd) t_prof0 = std::chrono::steady_clock::now();
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t tok = tokens_b[b];
                if (tok >= hdr_.unpadded_vocab_size) return false;
                std::memcpy(h_dma_stage_ + b * HIDDEN_SIZE * 2u,
                            h_embed_pin_ + static_cast<uint64_t>(tok) * HIDDEN_SIZE * 2u,
                            HIDDEN_SIZE * 2u);
            }
            cudaMemcpyAsync(d_emb_row, h_dma_stage_, B * HIDDEN_SIZE * 2u, cudaMemcpyHostToDevice, stream_main_);
            inkling2_embed_from_bf16_norm_sm86<<<B, 256, 0, stream_main_>>>(
                d_emb_row, reinterpret_cast<const uint16_t*>(d_p2_ + aux_.off_embed_norm_bf16),
                d_h_cur, HIDDEN_SIZE, RMS_NORM_EPS);
            if (bd) mark_ms(bd->embed_ms, t_prof0);
        }

        auto quantize_x = [&](const float* x_in_f32, uint32_t in_d, bool is_bf16) {
            if (is_bf16) {
                if (B > 1u) {
                    quant_f32_to_bf16_triple_sm86<<<((B * in_d + 511u) / 512u), 128, 0, stream_main_>>>(
                        x_in_f32, d_abf16_hi, d_abf16_md, d_abf16_lo, B * in_d);
                }
            } else {
                const uint32_t n_grp32 = in_d >> 5;
                if (B == 1u) {
                    stageB_parallel_h4_q22_sm86<<<(n_grp32 + 15u) / 16u, 128, 0, stream_main_>>>(
                        x_in_f32, d_xh, d_xm, d_xl, d_xsc, d_xsumq, n_grp32);
                } else {
                    inkling2_h4_q22_batch_sm86<<<dim3((n_grp32 + 15u) / 16u, B), 128, 0, stream_main_>>>(
                        x_in_f32, d_b16_xh, d_b16_xm, d_b16_xl, d_b16_xsc, d_b16_xsumq, B, in_d);
                }
            }
        };
        auto run_linear = [&](const LinearDeviceView& ln, const float* x_in_f32, float* y_out_f32,
                              bool reuse_q = false, float softcap = 0.0f) {
            const uint32_t out_d = ln.out_dim;
            const uint32_t in_d = ln.in_dim;
            if (!reuse_q) quantize_x(x_in_f32, in_d, ln.is_bf16);
            if (ln.is_bf16) {
                if (B == 1u) {
                    if ((out_d & 15u) == 0u && in_d >= 512u) {
                        gemv_b1_bf16_4row_sm86<<<(out_d + 15u) / 16u, 128, 0, stream_main_>>>(
                            ln.w_bf16, x_in_f32, y_out_f32, out_d, in_d);
                    } else {
                        gemv_b1_bf16_2row_sm86<<<(out_d + 7u) / 8u, 128, 0, stream_main_>>>(
                            ln.w_bf16, x_in_f32, y_out_f32, out_d, in_d);
                    }
                } else {
                    if ((out_d & 15u) == 0u && (in_d & 127u) == 0u) {
                        gemm_b16_bf16_triple_splitk_mma_sm86<<<(out_d + 15u) / 16u, 128, 0, stream_main_>>>(
                            ln.w_bf16, d_abf16_hi, d_abf16_md, d_abf16_lo, y_out_f32, out_d, in_d, B);
                    } else {
                        gemm_b16_bf16_pair_mma_sm86<<<(out_d + 63u) / 64u, 128, 0, stream_main_>>>(
                            ln.w_bf16, d_abf16_hi, d_abf16_lo, y_out_f32, out_d, in_d, B);
                    }
                }
            } else {
                if (B == 1u) {
                    if (in_d == HIDDEN_SIZE) {
                        gemv_b1_45bpw_8lane_hid_sm86<<<(out_d + 15u) / 16u, 128, 0, stream_main_>>>(
                            ln.w_u64, ln.w_sc, d_xh, d_xm, d_xl, d_xsc, d_xsumq, y_out_f32, out_d, softcap, d_canary_);
                    } else {
                        gemv_b1_45bpw_8lane_l1_sm86<<<(out_d + 15u) / 16u, 128, 0, stream_main_>>>(
                            ln.w_u64, ln.w_sc, d_xh, d_xm, d_xl, d_xsc, d_xsumq, y_out_f32, out_d, in_d, softcap, d_canary_);
                    }
                } else {
                    gemm_b16_45bpw_imma_k64_sm86<false><<<(out_d + 63u) / 64u, 128, 0, stream_main_>>>(
                        ln.w_u64, ln.w_sc, d_b16_xh, d_b16_xm, d_b16_xl, d_b16_xsc,
                        y_out_f32, nullptr, nullptr, nullptr, nullptr, out_d, in_d, B, softcap, d_canary_);
                }
            }
        };

        const uint32_t fixed_split_cnt = (cache_slots_per_b >= 64u) ? 4u : 1u;
        const uint32_t b_split_cnt = (B == 1u) ? fixed_split_cnt : ((seq_pos >= 256u) ? 4u : 1u);

        auto run_layer = [&](uint32_t l, uint32_t cache_l, uint32_t& n_blocks, bool has_msgs, float msg_beta,
                             uint32_t pass_idx, const float* d_prev_exit_l17, const float* d_prev_b12) -> bool {
            if (!capture_only && B > 1u) {
                start_p223a_cold_h2d(l, B);
            }
            const auto& ld = layers_[l];
            const auto& lv = lview_[l];
            const bool is_full = (ld.is_full_attn != 0u);
            const bool is_bdy = (ld.is_block_boundary != 0u);
            const bool use_b1_graph = (B == 1u && seq_pos < cache_slots_per_b && cache_l < kv_num_pass_layers_ && !measure_p223c && !cal_capture_enabled_);
            const uint32_t nb_before = n_blocks;
            const uint32_t nl = (pass_idx + 1u < k_passes && l == LOOP_END - 1u) ? LOOP_START
                                : ((l + 1u < NUM_LAYERS) ? (l + 1u) : NUM_LAYERS);
            const size_t conv_layer_floats = 3ULL * (KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE);
            float* c_base = d_conv_rings_ + static_cast<uint64_t>(cache_l) * max_b_ * conv_layer_floats;
            float* ck_ring = c_base;
            float* cv_ring = ck_ring + max_b_ * 3u * KV_DIM;
            float* cpa_ring = cv_ring + max_b_ * 3u * KV_DIM;
            float* cpm_ring = cpa_ring + max_b_ * 3u * HIDDEN_SIZE;

            if (bd) {
                cudaStreamSynchronize(stream_main_);
                t_prof0 = std::chrono::steady_clock::now();
            }
            if (use_b1_graph && !capture_only && graph_valid_[cache_l] &&
                graph_nblocks_[cache_l] == nb_before &&
                graph_split_cnt_[cache_l] == fixed_split_cnt &&
                graph_msg_beta_[cache_l] == msg_beta) {
                cudaGraphLaunch(graph_attn_rtr_[cache_l], stream_main_);
                if (is_bdy) n_blocks += 1u;
            } else {
                const bool capturing_now = (use_b1_graph && capture_only && !graph_valid_[cache_l]);
                if (capturing_now) {
                    cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeRelaxed);
                }
                if (l == 0u || l == LOOP_START || l == LOOP_END) {
                    cudaMemcpyAsync(d_h_res, d_h_cur, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
                }

                float* d_qh_buf = d_q_h;
                float* d_kh_buf = d_q_h + B * HIDDEN_SIZE;
            float* d_vh_buf = d_q_h + 2u * B * HIDDEN_SIZE;
            float* x_q_raw = d_h_cur;
            float* x_k_raw = d_h_cur;
            float* x_v_raw = d_h_cur;
            if (l > 0u) {
                if (is_full) {
                    for (uint32_t q_i = 0u; q_i < 3u; ++q_i) {
                        inkling2_attn_res_exact_sm86<<<dim3(B, 1u), 256, 0, stream_main_>>>(
                            d_block_st, d_h_cur, lv.attn_input_q_f32 + q_i * HIDDEN_SIZE,
                            d_q_h + q_i * B * HIDDEN_SIZE, n_blocks, 1u, B, HIDDEN_SIZE, RMS_NORM_EPS);
                    }
                    x_q_raw = d_qh_buf; x_k_raw = d_kh_buf; x_v_raw = d_vh_buf;
                } else {
                    inkling2_attn_res_exact_sm86<<<dim3(B, 1u), 256, 0, stream_main_>>>(
                        d_block_st, d_h_cur, lv.attn_input_q_f32, d_qh_buf, n_blocks, 1u, B, HIDDEN_SIZE, RMS_NORM_EPS);
                    x_q_raw = d_qh_buf; x_k_raw = d_qh_buf; x_v_raw = d_qh_buf;
                }
            }

            if (has_msgs) {
                const float* mq = reinterpret_cast<const float*>(d_p2_ + aux_.off_msg_input_q_f32) +
                                  static_cast<uint64_t>(l - LOOP_START) * 4u * HIDDEN_SIZE;
                inkling2_attn_res_msg4_sm86<<<B, 256, 0, stream_main_>>>(
                    d_prev_b12, d_prev_exit_l17, mq, d_msgs, B, HIDDEN_SIZE, RMS_NORM_EPS);
                if (is_full) {
                    auto apply_mg = [&](uint32_t m_idx, const float* x_src, float* dst_n) {
                        inkling2_msg_gate_rms_pair_sm86<<<B, 256, 0, stream_main_>>>(
                            x_src, d_msgs + m_idx * B * HIDDEN_SIZE, d_mg_rms2, HIDDEN_SIZE, RMS_NORM_EPS);
                        inkling2_msg_gate_stage0_vec_sm86<<<dim3(16u, B), 128, 0, stream_main_>>>(
                            x_src, d_msgs + m_idx * B * HIDDEN_SIZE, lv.msg_down_bf16[m_idx], d_mg_rms2, d_msg_lat, HIDDEN_SIZE);
                        inkling2_msg_gate_stage1_coalesced_sm86<<<dim3((HIDDEN_SIZE + 15u) / 16u, B), 128, 0, stream_main_>>>(
                            x_src, d_msgs + m_idx * B * HIDDEN_SIZE, lv.msg_fg_bf16[m_idx], lv.msg_mg_bf16[m_idx],
                            d_h_tmp, d_msg_lat, HIDDEN_SIZE, msg_beta);
                        const uint16_t* n_w = (m_idx == 0u) ? lv.in_norm_or_q_bf16 : ((m_idx == 1u) ? lv.k_norm_bf16 : lv.v_norm_bf16);
                        inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(d_h_tmp, n_w, dst_n, HIDDEN_SIZE, RMS_NORM_EPS);
                    };
                    apply_mg(0u, x_q_raw, d_qh_buf);
                    apply_mg(1u, x_k_raw, d_kh_buf);
                    apply_mg(2u, x_v_raw, d_vh_buf);
                    x_q_raw = d_qh_buf; x_k_raw = d_kh_buf; x_v_raw = d_vh_buf;
                } else {
                    float* d_rms4 = d_sinks;
                    float* d_lat3 = d_qkv_cat + 3u * B * HIDDEN_SIZE;
                    inkling2_msg_gate_rms4_x_sm86<<<B, 256, 0, stream_main_>>>(
                        x_q_raw, d_msgs, d_rms4, B, HIDDEN_SIZE, RMS_NORM_EPS);
                    inkling2_msg_gate_stage0_vec3_sm86<<<dim3(16u, B, 3u), 128, 0, stream_main_>>>(
                        x_q_raw, d_msgs, lv.msg_down_bf16[0], lv.msg_down_bf16[1], lv.msg_down_bf16[2],
                        d_rms4, d_lat3, B, HIDDEN_SIZE);
                    inkling2_msg_gate_stage1_3x_sm86<<<dim3((HIDDEN_SIZE + 15u) / 16u, B, 3u), 128, 0, stream_main_>>>(
                        x_q_raw, d_msgs,
                        lv.msg_fg_bf16[0], lv.msg_mg_bf16[0],
                        lv.msg_fg_bf16[1], lv.msg_mg_bf16[1],
                        lv.msg_fg_bf16[2], lv.msg_mg_bf16[2],
                        d_qkv_cat, d_lat3, B, HIDDEN_SIZE, msg_beta);
                    inkling2_norm_f32_3x_sm86<<<dim3(B, 3u), 256, 0, stream_main_>>>(
                        d_qkv_cat, lv.in_norm_or_q_bf16, d_qh_buf, d_kh_buf, d_vh_buf, B, HIDDEN_SIZE, RMS_NORM_EPS);
                    x_q_raw = d_qh_buf; x_k_raw = d_kh_buf; x_v_raw = d_vh_buf;
                }
            } else {
                if (is_full) {
                    inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(x_q_raw, lv.in_norm_or_q_bf16, d_qh_buf, HIDDEN_SIZE, RMS_NORM_EPS);
                    inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(x_k_raw, lv.k_norm_bf16, d_kh_buf, HIDDEN_SIZE, RMS_NORM_EPS);
                    inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(x_v_raw, lv.v_norm_bf16, d_vh_buf, HIDDEN_SIZE, RMS_NORM_EPS);
                    x_q_raw = d_qh_buf; x_k_raw = d_kh_buf; x_v_raw = d_vh_buf;
                } else {
                    inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(x_q_raw, lv.in_norm_or_q_bf16, d_h_norm, HIDDEN_SIZE, RMS_NORM_EPS);
                    x_q_raw = d_h_norm; x_k_raw = d_h_norm; x_v_raw = d_h_norm;
                }
            }

            float* d_q_out = d_qkv_cat;
            float* d_k_out = d_qkv_cat + B * Q_DIM;
            float* d_v_out = d_k_out + B * KV_DIM;
            float* d_r_out = d_v_out + B * KV_DIM;
            float* d_g_out = d_r_out + B * REL_DIM;
            if (bd && B > 1u && !capturing_now) { cudaStreamSynchronize(stream_main_); bd->attn_msg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prof0).count(); }
            const auto t_aq0 = std::chrono::steady_clock::now();
            if (!is_full && !has_msgs) {
                if (B == 1u) {
                    stageB_parallel_h4_q22_sm86<<<((HIDDEN_SIZE >> 5) + 15u) / 16u, 128, 0, stream_main_>>>(
                        x_q_raw, d_xh, d_xm, d_xl, d_xsc, d_xsumq, HIDDEN_SIZE >> 5);
                    gemv_b1_45bpw_8lane_hid_sm86<<<(8576u + 15u) / 16u, 128, 0, stream_main_>>>(
                        lv.lin[0].w_u64, lv.lin[0].w_sc, d_xh, d_xm, d_xl, d_xsc, d_xsumq, d_qkv_cat, 8576u, 0.0f, d_canary_);
                } else {
                    inkling2_h4_q22_batch_sm86<<<dim3(((HIDDEN_SIZE >> 5) + 15u) >> 4, B), 128, 0, stream_main_>>>(
                        x_q_raw, d_b16_xh, d_b16_xm, d_b16_xl, d_b16_xsc, d_b16_xsumq, B, HIDDEN_SIZE);
                    gemm_b16_45bpw_imma_k64_sm86<true><<<(8576u + 63u) / 64u, 128, 0, stream_main_>>>(
                        lv.lin[0].w_u64, lv.lin[0].w_sc, d_b16_xh, d_b16_xm, d_b16_xl, d_b16_xsc,
                        d_q_out, d_k_out, d_v_out, d_r_out, d_g_out, 8576u, HIDDEN_SIZE, B, 0.0f, d_canary_);
                }
            } else if (!is_full && has_msgs && B > 1u) {
                int8_t*  d_q3_xh  = reinterpret_cast<int8_t*>(d_p7_ + (19ULL << 20) + (512ULL << 10));
                int8_t*  d_q3_xm  = d_q3_xh + 3ULL * B * HIDDEN_SIZE;
                int8_t*  d_q3_xl  = d_q3_xm + 3ULL * B * HIDDEN_SIZE;
                float*   d_q3_xsc = reinterpret_cast<float*>(d_q3_xl + 3ULL * B * HIDDEN_SIZE);
                int32_t* d_q3_xsum= reinterpret_cast<int32_t*>(d_q3_xsc + 3ULL * B * (HIDDEN_SIZE >> 5));
                inkling2_h4_q22_batch_sm86<<<dim3(((HIDDEN_SIZE >> 5) + 15u) >> 4, 3u * B), 128, 0, stream_main_>>>(
                    d_qh_buf, d_q3_xh, d_q3_xm, d_q3_xl, d_q3_xsc, d_q3_xsum, 3u * B, HIDDEN_SIZE);
                gemm_b16_45bpw_imma_k64_sm86<true><<<(8576u + 63u) / 64u, 128, 0, stream_main_>>>(
                    lv.lin[0].w_u64, lv.lin[0].w_sc, d_q3_xh, d_q3_xm, d_q3_xl, d_q3_xsc,
                    d_q_out, d_k_out, d_v_out, d_r_out, d_g_out, 8576u, HIDDEN_SIZE, B, 0.0f, d_canary_,
                    B * HIDDEN_SIZE, B * (HIDDEN_SIZE >> 5));
            } else {
                const bool share_kv_with_q = (!is_full && !has_msgs);
                run_linear(lv.lin[0], x_q_raw, d_q_out, false);
                run_linear(lv.lin[3], x_q_raw, d_r_out, true);
                run_linear(lv.lin[4], x_q_raw, d_g_out, true);
                run_linear(lv.lin[1], x_k_raw, d_k_out, share_kv_with_q);
                run_linear(lv.lin[2], x_v_raw, d_v_out, share_kv_with_q);
            }
            if (bd && B > 1u && !capturing_now) { cudaStreamSynchronize(stream_main_); bd->attn_qkv_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_aq0).count(); }
            const auto t_ac0 = std::chrono::steady_clock::now();

            if (is_full) {
                inkling2_dyn_sconv_proj_sm86<<<dim3(32u, B), 128, 0, stream_main_>>>(x_k_raw, lv.k_sconv_b_bf16, d_dyn_w, HIDDEN_SIZE);
                inkling2_sconv_dynamic_k4_sm86<<<dim3(KV_DIM / 256u, B), 256, 0, stream_main_>>>(
                    d_k_out, ck_ring, lv.k_sconv_a_bf16, d_dyn_w, B, KV_DIM);
                inkling2_dyn_sconv_proj_sm86<<<dim3(32u, B), 128, 0, stream_main_>>>(x_v_raw, lv.v_sconv_b_bf16, d_dyn_w, HIDDEN_SIZE);
                inkling2_sconv_dynamic_k4_sm86<<<dim3(KV_DIM / 256u, B), 256, 0, stream_main_>>>(
                    d_v_out, cv_ring, lv.v_sconv_a_bf16, d_dyn_w, B, KV_DIM);
            } else {
                inkling2_sconv_static_b_sm86<<<dim3(KV_DIM / 256u, B), 256, 0, stream_main_>>>(
                    d_k_out, ck_ring, lv.k_sconv_a_bf16, B, KV_DIM, SCONV_STATIC_RES_INV);
                inkling2_sconv_static_b_sm86<<<dim3(KV_DIM / 256u, B), 256, 0, stream_main_>>>(
                    d_v_out, cv_ring, lv.v_sconv_a_bf16, B, KV_DIM, SCONV_STATIC_RES_INV);
            }

            const uint32_t kv_cache_l = collapse_kv_1pass_ ? l : cache_l;
            const uint32_t layer_slots_b = (max_b_ * kv_layer_slots_per_b_[kv_cache_l]) / B;
            const uint32_t split_cnt = b_split_cnt;
            if (kv_mode_ == KVMode::FP32_EXACT) {
                float* kv_ptr = reinterpret_cast<float*>(
                    reinterpret_cast<uint8_t*>(d_kv_cache_) + kv_layer_byte_off_[kv_cache_l]);
                inkling2_qkv_norm_kv_write_sm86<<<dim3(32u, B), 128, 0, stream_main_>>>(
                    d_q_out, lv.q_norm_scale_bf16, d_k_out, d_v_out, d_r_out, lv.rel_norm_scale_bf16,
                    nullptr, B, seq_pos, 0u, is_full ? 1u : 0u, kv_ptr, d_seq_pos_, layer_slots_b);
                inkling2_sink_proj_sm86<<<dim3(N_Q_HEADS, B), 128, 0, stream_main_>>>(x_q_raw, lv.sink_proj_bf16, d_sinks, HIDDEN_SIZE);
                inkling2_attention_relbias_sink_split_f32_sm86<<<dim3(N_Q_HEADS, split_cnt, B), 128, 0, stream_main_>>>(
                    d_q_out, d_r_out, d_sinks, kv_ptr, lv.rel_proj_t_bf16,
                    d_attn_part, d_attn_m, d_attn_l, B, d_seq_pos_, seq_pos, ld.sliding_window, layer_slots_b, split_cnt);
                inkling2_attn_merge_gate_sm86<<<dim3(N_Q_HEADS, B), 128, 0, stream_main_>>>(
                    d_attn_part, d_attn_m, d_attn_l, d_g_out, d_q_out, split_cnt);
            } else {
                const uint32_t v_bits = (kv_mode_ == KVMode::HAD163_3BK_2BV) ? 2u : 3u;
                uint8_t* kv_qptr = d_kv_quant_ + kv_layer_byte_off_[kv_cache_l];
                const bool do_cal = (!capture_only && cal_capture_enabled_ && B == 1u &&
                                     d_kv_cal_k_ != nullptr && d_kv_cal_v_ != nullptr &&
                                     cal_sample_cnt_ + N_KV_HEADS <= cal_sample_cap_);
                inkling2_qkv_norm_kv_write_h8had163_sm86<<<dim3(32u, B), 128, 0, stream_main_>>>(
                    d_q_out, lv.q_norm_scale_bf16, d_k_out, d_v_out, d_r_out, lv.rel_norm_scale_bf16,
                    kv_qptr, B, seq_pos, d_seq_pos_, layer_slots_b, is_full ? 1u : 0u, l, v_bits,
                    do_cal ? d_kv_cal_k_ : nullptr, do_cal ? d_kv_cal_v_ : nullptr);
                if (do_cal) {
                    cudaMemcpyAsync(cal_k_host_dst_ + static_cast<size_t>(cal_sample_cnt_) * HEAD_DIM,
                                    d_kv_cal_k_, KV_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream_main_);
                    cudaMemcpyAsync(cal_v_host_dst_ + static_cast<size_t>(cal_sample_cnt_) * HEAD_DIM,
                                    d_kv_cal_v_, KV_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream_main_);
                    cal_sample_cnt_ += N_KV_HEADS;
                }
                inkling2_sink_proj_sm86<<<dim3(N_Q_HEADS, B), 128, 0, stream_main_>>>(x_q_raw, lv.sink_proj_bf16, d_sinks, HIDDEN_SIZE);
                inkling2_attention_h8had163_split_sm86<<<dim3(N_Q_HEADS, split_cnt, B), 128, 0, stream_main_>>>(
                    d_q_out, d_r_out, d_sinks, kv_qptr, lv.rel_proj_t_bf16,
                    d_attn_part, d_attn_m, d_attn_l, B, d_seq_pos_, seq_pos, ld.sliding_window, layer_slots_b, split_cnt, l, v_bits);
                inkling2_attn_merge_gate_h8had163_sm86<<<dim3(N_Q_HEADS, B), 128, 0, stream_main_>>>(
                    d_attn_part, d_attn_m, d_attn_l, d_g_out, d_q_out, split_cnt, l);
            }
            if (bd && B > 1u && !capturing_now) { cudaStreamSynchronize(stream_main_); bd->attn_core_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ac0).count(); }
            const auto t_ao0 = std::chrono::steady_clock::now();

            run_linear(lv.lin[5], d_q_out, d_h_cur);
            if (bd && B > 1u && !capturing_now) { cudaStreamSynchronize(stream_main_); bd->attn_oproj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ao0).count(); }
            inkling2_sconv_static_b_sm86<<<dim3(HIDDEN_SIZE / 256u, B), 256, 0, stream_main_>>>(
                d_h_cur, cpa_ring, lv.post_attn_sconv_bf16, B, HIDDEN_SIZE, SCONV_STATIC_RES_INV);
            if (is_bdy) {
                cudaMemcpyAsync(d_block_st + static_cast<uint64_t>(n_blocks) * B * HIDDEN_SIZE,
                                d_h_res, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
                n_blocks += 1u;
                cudaMemcpyAsync(d_h_res, d_h_cur, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
            } else {
                inkling2_vec_add2_copy_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_h_cur, d_h_res, B * HIDDEN_SIZE);
            }

            inkling2_attn_res_exact_sm86<<<dim3(B, 1u), 256, 0, stream_main_>>>(
                d_block_st, d_h_cur, lv.mlp_input_q_f32, d_h_tmp, n_blocks, 1u, B, HIDDEN_SIZE, RMS_NORM_EPS);
            const float* d_norm_in = d_h_tmp;
            if (has_msgs) {
                inkling2_msg_gate_rms_pair_sm86<<<B, 256, 0, stream_main_>>>(
                    d_h_tmp, d_msgs + 3u * B * HIDDEN_SIZE, d_mg_rms2, HIDDEN_SIZE, RMS_NORM_EPS);
                inkling2_msg_gate_stage0_vec_sm86<<<dim3(16u, B), 128, 0, stream_main_>>>(
                    d_h_tmp, d_msgs + 3u * B * HIDDEN_SIZE, lv.msg_down_bf16[3], d_mg_rms2, d_msg_lat, HIDDEN_SIZE);
                inkling2_msg_gate_stage1_coalesced_sm86<<<dim3((HIDDEN_SIZE + 15u) / 16u, B), 128, 0, stream_main_>>>(
                    d_h_tmp, d_msgs + 3u * B * HIDDEN_SIZE, lv.msg_fg_bf16[3], lv.msg_mg_bf16[3],
                    d_h_cur, d_msg_lat, HIDDEN_SIZE, msg_beta);
                d_norm_in = d_h_cur;
            }
            inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(d_norm_in, lv.post_attn_norm_bf16, d_h_norm, HIDDEN_SIZE, RMS_NORM_EPS);

            inkling2_moe_router_scores_fast_sm86<<<dim3(32u, B), 128, 0, stream_main_>>>(
                d_h_norm, lv.router_bf16, d_router_sc, HIDDEN_SIZE);
            inkling2_moe_router_topk_fast_sm86<<<B, N_EXPERTS, 0, stream_main_>>>(
                d_router_sc, lv.router_bias_f32, d_hot_masks_ + l * 4u,
                d_exp_ids, d_exp_w, d_cold_bm, ROUTE_SCALE);
            inkling2_save_top8_bm_sm86<<<B, 128, 0, stream_main_>>>(
                d_exp_ids, d_prev_act_bm + static_cast<uint64_t>(l) * B * 4u, B);

            if (B == 1u) {
                HotExpBatch8* d_hb8_cap = reinterpret_cast<HotExpBatch8*>(d_aux_work_ + (14ULL << 20));
                PinRoutePacket* d_rp_cap = reinterpret_cast<PinRoutePacket*>(d_aux_work_ + (14ULL << 20) + 512ULL);
                prepare_hot_batch8_sm86<<<1, 128, 0, stream_main_>>>(
                    d_exp_ids, d_exp_w, (l > 0u) ? d_pred_all_bm : nullptr,
                    hot_table_dev() + static_cast<size_t>(l) * N_EXPERTS, d_hb8_cap, d_rp_cap);
                stageB_parallel_h4_q22_sm86<<<((HIDDEN_SIZE >> 5) + 15u) / 16u, 128, 0, stream_main_>>>(
                    d_h_norm, d_xh, d_xm, d_xl, d_xsc, d_xsumq, HIDDEN_SIZE >> 5);
                cudaMemsetAsync(d_mlp_out, 0, HIDDEN_SIZE * 4u, stream_main_);
                if (capturing_now) {
                    cudaGraph_t g{};
                    if (cudaStreamEndCapture(stream_main_, &g) == cudaSuccess && g != nullptr) {
                        cudaGraphInstantiate(&graph_attn_rtr_[cache_l], g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                        graph_nblocks_[cache_l] = nb_before;
                        graph_split_cnt_[cache_l] = fixed_split_cnt;
                        graph_msg_beta_[cache_l] = msg_beta;
                        graph_valid_[cache_l] = true;
                    }
                }
            }
            } // end Graph A capture/execute
            if (!capture_only && B == 1u && (!use_cold_avx || b1_gpu_cold_prefetch_)) {
                start_p223a_cold_h2d(l, 1u);
            }
            if (bd) mark_ms(bd->attn_rtr_ms, t_prof0);

            if (bd) t_prof0 = std::chrono::steady_clock::now();
            if (!dispatch_moe_layer(l, B, d_h_norm, d_mlp_out, d_mlp_gu, d_mlp_mid, d_exp_y, d_cold_y, d_cold_exp_buf,
                                    d_xh, d_xm, d_xl, d_xsc, d_xsumq,
                                    d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid,
                                    d_ahi, d_alo, d_ahi_mid, d_alo_mid,
                                    d_exp_ids, d_exp_w, d_cold_bm, d_pred_all_bm, use_cold_avx, capture_only, bd)) {
                return false;
            }
            if (bd) mark_ms(bd->hot_moe_ms, t_prof0);

            if (bd) t_prof0 = std::chrono::steady_clock::now();
            if (use_b1_graph && !capture_only && graph_post_valid_[cache_l] && graph_post_nl_[cache_l] == nl) {
                cudaGraphLaunch(graph_post_mlp_[cache_l], stream_main_);
            } else if (use_b1_graph && !capture_only && cache_l == (LOOP_END - 1u) && nl == LOOP_END && graph_post_l19_exit_valid_) {
                cudaGraphLaunch(graph_post_l19_exit_, stream_main_);
            } else {
                const bool cap_exit_k1 = (use_b1_graph && capture_only && cache_l == (LOOP_END - 1u) && nl == LOOP_END && !graph_post_l19_exit_valid_);
                const bool cap_post = (use_b1_graph && capture_only && !graph_post_valid_[cache_l]) || cap_exit_k1;
                if (cap_post) cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeRelaxed);
                inkling2_sconv_static_b_sm86<<<dim3(HIDDEN_SIZE / 256u, B), 256, 0, stream_main_>>>(
                    d_mlp_out, cpm_ring, lv.post_mlp_sconv_bf16, B, HIDDEN_SIZE, SCONV_STATIC_RES_INV);
                inkling2_vec_add2_pair_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_h_res, d_mlp_out, d_h_cur, d_h_res, B * HIDDEN_SIZE);
                if (nl < NUM_LAYERS) {
                    const auto& nlv = lview_[nl];
                    const bool has_p = (pass_idx >= 1u) || (nl < l);
                    if (B == 1u) {
                        inkling2_norm_f32_sm86<<<1, 256, 0, stream_main_>>>(
                            d_h_cur, nlv.post_attn_norm_bf16, d_h_norm, HIDDEN_SIZE, RMS_NORM_EPS);
                        gemv_b1_bf16_2row_sm86<<<(N_EXPERTS + 7u) / 8u, 128, 0, stream_main_>>>(
                            nlv.router_bf16, d_h_norm, d_router_sc, N_EXPERTS, HIDDEN_SIZE);
                        p223a_b1_topk_union_sm86<<<1, 128, 0, stream_main_>>>(
                            d_router_sc, nlv.router_bias_f32, d_hot_masks_ + nl * 4u,
                            d_prev_act_bm + static_cast<uint64_t>(nl) * 4u, has_p ? 1u : 0u,
                            p223a_top_m_, d_pred_all_bm, d_pred_cold_bm);
                    } else {
                        p223a_exact_router_lookahead_sm86<<<B, 256, 0, stream_main_>>>(
                            d_h_cur, nlv.post_attn_norm_bf16, nlv.router_bf16, nlv.router_bias_f32,
                            d_hot_masks_ + nl * 4u, d_prev_act_bm + static_cast<uint64_t>(nl) * B * 4u,
                            has_p ? 1u : 0u, p223a_top_m_, d_pred_all_bm, d_pred_cold_bm, HIDDEN_SIZE, RMS_NORM_EPS);
                    }
                }
                if (cap_post) {
                    cudaGraph_t gp{};
                    if (cudaStreamEndCapture(stream_main_, &gp) == cudaSuccess && gp != nullptr) {
                        if (cap_exit_k1) {
                            cudaGraphInstantiate(&graph_post_l19_exit_, gp, nullptr, nullptr, 0);
                            graph_post_l19_exit_valid_ = true;
                        } else {
                            cudaGraphInstantiate(&graph_post_mlp_[cache_l], gp, nullptr, nullptr, 0);
                            graph_post_nl_[cache_l] = nl;
                            graph_post_valid_[cache_l] = true;
                        }
                        cudaGraphDestroy(gp);
                    }
                }
            }
            if (!capture_only && nl < NUM_LAYERS) {
                enqueue_p223a_prefetch_async(nl, B, d_pred_cold_bm);
            }
            if (bd) mark_ms(bd->post_mlp_ms, t_prof0);
            if (bd) t_prof0 = std::chrono::steady_clock::now();
            if (riccati_mode_ == 2u) {
                const float wb_a = (pass_idx >= 3u) ? lv.wb_alpha : ((pass_idx == 2u) ? alpha_p3_ : 0.0f);
                if (ld.is_loop_layer != 0u && wb_a != 0.0f) {
                    cudaMemcpyToSymbolAsync(c_wb_inv_256b, lv.wb_inv64_f32, 256u, 0u, cudaMemcpyDeviceToDevice, stream_main_);
                    cayley_woodbury_apply_batch_sm86<<<B, 128, 0, stream_main_>>>(
                        d_h_cur, lv.wb_u8_f32, lv.wb_v8_f32, HIDDEN_SIZE, wb_a);
                }
            }
            if (bd) mark_ms(bd->cayley_riccati_ms, t_prof0);
            return true;
        };

        uint32_t n_blocks = 0u;
        for (uint32_t l = 0u; l < LOOP_START; ++l) {
            if (!run_layer(l, l, n_blocks, false, 1.0f, 0u, nullptr, nullptr)) {
                fail_closed_step();
                return false;
            }
        }

        cudaMemcpyAsync(d_pre_h, d_h_cur, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
        if (n_blocks > 0u) {
            cudaMemcpyAsync(d_pre_b, d_block_st, static_cast<size_t>(n_blocks) * B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
        }
        const uint32_t n_pre_blocks = n_blocks;
        uint32_t k_used = k_passes;

        for (uint32_t p = 0u; p < k_passes; ++p) {
            const float msg_beta = (riccati_mode_ != 2u)
                ? 1.0f
                : ((p < 2u) ? 1.0f : ((p == 2u) ? beta_p3_ : dual_axis_euler_beta(p + 1u, lview_[LOOP_START].gamma_damp)));
            const bool has_msgs = (p > 0u);
            if (p > 0u) {
                cudaMemcpyAsync(d_prev_msg_b, d_block_st + static_cast<uint64_t>(n_pre_blocks + 1u) * B * HIDDEN_SIZE,
                                B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
                cudaMemcpyAsync(d_exit_cur, d_h_cur, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
                cudaMemcpyAsync(d_h_cur, d_pre_h, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
                if (n_pre_blocks > 0u) {
                    cudaMemcpyAsync(d_block_st, d_pre_b, static_cast<size_t>(n_pre_blocks) * B * HIDDEN_SIZE * 4u,
                                    cudaMemcpyDeviceToDevice, stream_main_);
                }
                n_blocks = n_pre_blocks;
            }
            for (uint32_t l = LOOP_START; l < LOOP_END; ++l) {
                const uint32_t cl = (p == 0u) ? l : (NUM_LAYERS + (p - 1u) * 12u + (l - LOOP_START));
                if (!run_layer(l, cl, n_blocks, has_msgs, msg_beta, p, d_exit_cur, d_prev_msg_b)) {
                    fail_closed_step();
                    return false;
                }
            }
            if (bd) t_prof0 = std::chrono::steady_clock::now();
            if (riccati_s2_enabled_ && p >= 3u) {
                const float eta_p = (p == 3u) ? eta_p3_ : eta_p4_;
                const float d_keep_sc = (p == 3u) ? 1.0f : riccati_beta_keep_p4_;
                const float rho_tot_g = (p == 3u) ? 0.0f : riccati_rho_total_p4_;
                const float* u_ptr = (riccati_alpha_ != 0.0f) ? lview_[17].wb_u8_f32 : nullptr;
                const float* v_ptr = (riccati_alpha_ != 0.0f) ? lview_[17].wb_v8_f32 : nullptr;
                const float* inv_ptr = (riccati_alpha_ != 0.0f) ? lview_[17].wb_inv64_f32 : nullptr;
                riccati_cayley_extrap_f32_sm86<<<B, 128, 0, stream_main_>>>(
                    d_exit_cur, d_h_cur, d_exit_pdelta, d_q_keep_col64_,
                    u_ptr, v_ptr, inv_ptr, d_h_tmp, HIDDEN_SIZE,
                    riccati_rank_keep_, eta_p, riccati_alpha_, riccati_rho_guard_, 1u,
                    d_keep_sc, rho_tot_g);
                cudaMemcpyAsync(d_h_cur, d_h_tmp, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
            } else if (riccati_mode_ == 2u && p >= 2u && msg_beta < 1.0f) {
                inkling2_vec_accum_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_h_tmp, d_exit_cur, 1.0f - msg_beta, B * HIDDEN_SIZE, 1u);
                inkling2_vec_accum_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_h_tmp, d_h_cur, msg_beta, B * HIDDEN_SIZE, 0u);
                cudaMemcpyAsync(d_h_cur, d_h_tmp, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToDevice, stream_main_);
            }
            if (bd) mark_ms(bd->cayley_riccati_ms, t_prof0);
            if (!capture_only && out_pass_orbits_f32 != nullptr) {
                cudaMemcpyAsync(out_pass_orbits_f32 + static_cast<size_t>(p) * B * HIDDEN_SIZE,
                                d_h_cur, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToHost, stream_main_);
            }
            // 1-pass collapse parity is measured cleanly via real A/B runs in silqing_engine_forward_step_batch().
            if (!capture_only && out_gate_probe8 != nullptr && B == 1u && p <= 1u) {
                float* d_rmet4 = d_sinks;
                const float* prev_ref = (p == 0u) ? d_pre_h : d_exit_cur;
                p233c_outlier_safe_halt_sm86<<<1, 128, 0, stream_main_>>>(
                    prev_ref, d_h_cur, nullptr, HIDDEN_SIZE, loopcd_outlier_thresh_, d_rmet4);
                cudaMemcpyAsync(out_gate_probe8 + p * 4u, d_rmet4, 16u, cudaMemcpyDeviceToHost, stream_main_);
                cudaStreamSynchronize(stream_main_);
            }
            if (!capture_only && B == 1u) {
                if (adaptive_gate_enabled_ && (p + 1u) >= adaptive_k_min_ && (p + 1u) < std::min(k_passes, adaptive_k_max_)) {
                    float* d_rmet4 = d_sinks;
                    const float* prev_ref = (p == 0u) ? d_pre_h : d_exit_cur;
                    const float* pd_ref = (p >= 2u) ? d_exit_pdelta : nullptr;
                    p233c_outlier_safe_halt_sm86<<<1, 128, 0, stream_main_>>>(
                        prev_ref, d_h_cur, pd_ref, HIDDEN_SIZE, loopcd_outlier_thresh_, d_rmet4);
                    float h_met4[4]{};
                    cudaMemcpyAsync(h_met4, d_rmet4, 16u, cudaMemcpyDeviceToHost, stream_main_);
                    cudaStreamSynchronize(stream_main_);
                    const float rho_v = h_met4[0], sr_v = h_met4[1], cos_v = h_met4[2], sr_clean = h_met4[3];
                    const bool ok_rho = (pd_ref == nullptr) || (rho_v < static_cast<float>(RICCATI_RHO_MAX));
                    const float tau_r = (p == 0u) ? adaptive_tau_res_k1_ : adaptive_tau_res_;
                    const float tau_c = (p == 0u) ? adaptive_tau_cos_k1_ : adaptive_tau_ent_;
                    const float sr_eff = (loopcd_outlier_thresh_ > 0.0f) ? sr_clean : sr_v;
                    if (ok_rho && sr_eff < tau_r && cos_v >= tau_c) {
                        k_used = p + 1u;
                        break;
                    }
                } else if (!adaptive_gate_enabled_ && tau_halt > 0.0f && p >= 1u && p < k_passes - 1u) {
                    float* d_rmet3 = d_sinks;
                    riccati_adaptive_halt_epilogue_sm86<<<1, 128, 0, stream_main_>>>(
                        d_exit_cur, d_h_cur, (p >= 2u) ? d_exit_pdelta : nullptr,
                        HIDDEN_SIZE, p + 1u, tau_halt, d_canary_, d_halt_flag, d_rmet3);
                    uint32_t h_flag = 0u;
                    cudaMemcpyAsync(&h_flag, d_halt_flag, 4u, cudaMemcpyDeviceToHost, stream_main_);
                    cudaStreamSynchronize(stream_main_);
                    if (h_flag == 1u) { k_used = p + 1u; break; }
                }
            }
            if (p >= 1u) {
                inkling2_vec_accum_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_exit_pdelta, d_h_cur, 1.0f, B * HIDDEN_SIZE, 1u);
                inkling2_vec_accum_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_exit_pdelta, d_exit_cur, -1.0f, B * HIDDEN_SIZE, 0u);
            }
        }
        if (out_k_used_b) *out_k_used_b = k_used;

        // V2 LoopCD-Hidden pre-coda extrapolation: h'_R = h_R + omega_K * M_out(h_R - h_b)
        if (!capture_only) {
            const float om_k = (k_used == 1u) ? loopcd_omega_k1_
                             : ((k_used == 2u) ? loopcd_omega_k2_
                             : ((k_used == 3u) ? loopcd_omega_k3_
                             : ((k_used == 4u) ? loopcd_omega_k4_ : 0.0f)));
            if (om_k != 0.0f) {
                const float* h_b_ptr = (k_used <= 1u) ? d_pre_h : d_exit_cur;
                loopcd_hidden_extrap_f32_sm86<<<B, 128, 0, stream_main_>>>(
                    h_b_ptr, d_h_cur, d_h_cur, HIDDEN_SIZE, om_k, loopcd_outlier_thresh_);
            }
        }

        for (uint32_t l = LOOP_END; l < NUM_LAYERS; ++l) {
            if (!run_layer(l, l, n_blocks, false, 1.0f, 0u, nullptr, nullptr)) {
                fail_closed_step();
                return false;
            }
        }

        if (capture_only) {
            return true;
        }

        if (bd) {
            cudaStreamSynchronize(stream_main_);
            t_prof0 = std::chrono::steady_clock::now();
        }
        inkling2_attn_res_exact_sm86<<<dim3(B, 1u), 256, 0, stream_main_>>>(
            d_block_st, d_h_cur, reinterpret_cast<const float*>(d_p2_ + aux_.off_final_input_q_f32),
            d_h_tmp, n_blocks, 1u, B, HIDDEN_SIZE, RMS_NORM_EPS);
        inkling2_norm_f32_sm86<<<B, 256, 0, stream_main_>>>(
            d_h_tmp, reinterpret_cast<const uint16_t*>(d_p2_ + aux_.off_final_norm_bf16),
            d_h_norm, HIDDEN_SIZE, RMS_NORM_EPS);

        const auto& lm = lm_view_;
        run_linear(lm, d_h_norm, d_logits, false, FINAL_LOGIT_SOFTCAP);
        if (out_logits_f32 != nullptr) {
            cudaMemcpyAsync(out_logits_f32, d_logits, B * UNPADDED_VOCAB_SIZE * 4u, cudaMemcpyDeviceToHost, stream_main_);
        }
        uint32_t* d_iris_rc = reinterpret_cast<uint32_t*>(d_s2_work_ + (14ULL << 20) + 64u);
        if (iris_enabled_) {
            iris_canary_finalize_sm86<<<1, 128, 0, stream_main_>>>(
                reinterpret_cast<const uint32_t*>(d_p2_), 1024u, 0u, d_canary_, d_iris_rc);
        }
        const cudaError_t err_m = cudaStreamSynchronize(stream_main_);
        const cudaError_t err_d = cudaStreamSynchronize(stream_dma_);
        const cudaError_t err_h = cudaStreamSynchronize(stream_d2h_);
        const cudaError_t err_last = cudaGetLastError();
        HoloSphereRazorCanary64 h_can{};
        const cudaError_t err_c = cudaMemcpy(&h_can, d_canary_, sizeof(h_can), cudaMemcpyDeviceToHost);
        const WatchdogAction wd = evaluate_canary_watchdog(h_can, iris_expected_crc_, iris_enabled_);
        if (err_m != cudaSuccess || err_d != cudaSuccess || err_h != cudaSuccess ||
            err_last != cudaSuccess || err_c != cudaSuccess || wd != WatchdogAction::CONTINUE) {
            fail_closed_step();
            return false;
        }
        if (bd) {
            bd->lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prof0).count();
            bd->total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        }
        dma_pending_ = false;
        pred_d2h_pending_ = false;
        moe_ev_pending_ = false;
        bank_main_pending_[0] = bank_main_pending_[1] = false;
        cur_pos_ = seq_pos + 1u;
        return true;
    }

    const SilqiHeader& header() const { return hdr_; }
    uint64_t vram_used_bytes() const { return vram_used_bytes_; }
    uint32_t kv_slots_total() const { return kv_slots_total_; }
    uint32_t kv_slots_per_b() const { return kv_slots_per_b_; }
    uint64_t kv_alloc_bytes() const { return kv_alloc_bytes_; }
    uint32_t max_k_kv() const { return max_k_kv_; }
    KVMode kv_mode() const { return kv_mode_; }
    bool is_cold_registered() const { return cold_registered_; }
    ForwardStats get_stats() const {
        HoloSphereRazorCanary64 h_can{};
        const cudaError_t err_c = cudaMemcpy(&h_can, d_canary_, sizeof(h_can), cudaMemcpyDeviceToHost);
        const uint64_t kh_inv = verify_hyst2_kirchhoff_invariants(
            is_hot_, eid_to_slot_, hot_slot_eid_, hot_slot_vram_off_,
            host_exp_sz_, hot_cap_, hot_slots_active_, p4_vram_budget_);
        ForwardStats s{};
        s.hyst_hits = hyst_hits_;
        s.hyst_misses = hyst_misses_;
        s.hyst_swaps = hyst_swaps_;
        s.lru_swaps = lru_swaps_;
        s.lru_filtered_swaps = lru_filtered_swaps_;
        s.kirchhoff_imbalance = kirchhoff_ + kh_inv + ((err_c == cudaSuccess) ? 0ULL : 1ULL);
        s.secded_sec = static_cast<uint64_t>(h_can.sec_count_u32) + cpu_secded_sec_;
        s.secded_ded = static_cast<uint64_t>(h_can.ded_count_u32) + cpu_secded_ded_;
        s.p223a_hits = p223a_hits_;
        s.p223a_total = p223a_total_;
        s.p223a_stall_ratio = (p223a_serial_s_ > 1.0e-9) ? (p223a_stall_s_ / p223a_serial_s_) : 0.0;
        s.vram_used_bytes = vram_used_bytes_;
        s.hot_slots_active = hot_slots_active_;
        return s;
    }

    void begin_hyst2_layer(uint32_t l) {
        const double kCrfDecay = crf_decay_rate(128u); // ClassLRU half_life=128
        hyst_step_seq_[l] += 1u;
        for (uint32_t s = 0u; s < hot_cap_[l]; ++s) {
            const uint16_t veid = hot_slot_eid_[l][s];
            hyst_ontime_[l][veid] += 1u;
            hyst_unvisited_[l][veid] += 1u;
        }
        for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
            hyst_scores_[l][e] *= 0.992;
            crf_scores_[l][e] *= kCrfDecay;
        }
        for (uint32_t b = 0u; b < 16u; ++b) ball_mass_[l][b] *= kCrfDecay;
        if ((hyst_step_seq_[l] & 255u) == 0u) {
            cpu_share_ghost_[l][0] = 0ULL;
            cpu_share_ghost_[l][1] = 0ULL;
        }
    }

    void update_hyst2_slot(uint32_t l, uint32_t eid, uint32_t n_tokens) {
        const uint32_t nt = std::max(1u, n_tokens);
        const double w_mult = (l >= LOOP_START && l < LOOP_END) ? double(HYST2_LOOP_WEIGHT) : double(HYST2_EDGE_WEIGHT);
        const uint32_t step_now = hyst_step_seq_[l];
        last_hit_step_[l][eid] = step_now;
        // begin_hyst2_layer() already applies crf_decay_rate(128u) per step; avoid double-attenuating hits via crf_8tier_mult(age).
        const double crf_inc = w_mult * double(nt);
        crf_scores_[l][eid] += crf_inc;
        hyst_scores_[l][eid] += w_mult * double(nt);
        hyst_hits_exp_[l][eid] += nt;
        hyst_unvisited_[l][eid] = 0u;
        ball_mass_[l][monna_ball_idx(eid)] += crf_inc;

        lru_o1_touch(l, static_cast<uint16_t>(eid));

        if (is_hot_[l][eid]) {
            flru_o1_touch(l, static_cast<uint16_t>(eid));
            hyst_hits_ += nt;
            return;
        }
        hyst_misses_ += nt;

        // ClassLRU cpu_share zero-slot miss bitmask: first-time single-hit cold outlier stays on CPU/cold!
        const uint32_t gw = eid >> 6;
        const uint64_t gb = 1ULL << (eid & 63u);
        if ((cpu_share_ghost_[l][gw] & gb) == 0ULL && nt < 2u) {
            cpu_share_ghost_[l][gw] |= gb;
            return;
        }
        cpu_share_ghost_[l][gw] |= gb;
        if (hyst_hits_exp_[l][eid] < 2u) return;
        // ClassLRU max_batch bypass: transient burst misses route transiently without thrashing steady hot slots
        if (nt >= max_batch_bypass_ && hyst_hits_exp_[l][eid] < 8u) return;
        flru_o1_touch(l, static_cast<uint16_t>(eid));

        int32_t best_zero_slot = -1;
        double min_zero_sc = 1.0e30;
        int32_t best_unv_slot = -1;
        double min_unv_sc = 1.0e30;
        int32_t best_any_slot = -1;
        double min_any_sc = 1.0e30;
        for (uint32_t s = 0u; s < hot_cap_[l]; ++s) {
            const uint16_t veid = hot_slot_eid_[l][s];
            const double veff = crf_scores_[l][veid] + 0.5 * (ball_mass_[l][monna_ball_idx(veid)] / 128.0);
            if ((hyst_hits_exp_[l][veid] == 0u && hyst_ontime_[l][veid] >= 4u) ||
                (hyst_hits_exp_[l][veid] <= 1u && hyst_unvisited_[l][veid] >= 8u && hyst_ontime_[l][veid] >= 8u)) {
                if (veff < min_zero_sc) {
                    min_zero_sc = veff;
                    best_zero_slot = static_cast<int32_t>(s);
                }
            }
            if (hyst_ontime_[l][veid] < 24u) continue;
            if (hyst_unvisited_[l][veid] >= 2u && veff < min_unv_sc) {
                min_unv_sc = veff;
                best_unv_slot = static_cast<int32_t>(s);
            }
            if (veff < min_any_sc) {
                min_any_sc = veff;
                best_any_slot = static_cast<int32_t>(s);
            }
        }
        int32_t best_slot = -1;
        if (best_zero_slot >= 0) {
            best_slot = best_zero_slot;
        } else if (hyst_hits_exp_[l][eid] >= 5u) {
            const int32_t cand_slot = (best_unv_slot >= 0) ? best_unv_slot : best_any_slot;
            const double min_sc = (best_unv_slot >= 0) ? min_unv_sc : min_any_sc;
            const double cand_eff = crf_scores_[l][eid] + 0.5 * (ball_mass_[l][monna_ball_idx(eid)] / 128.0);
            if (cand_slot >= 0 && cand_eff >= min_sc * 3.2) best_slot = cand_slot;
        }
        if (best_slot >= 0) {
            const uint32_t s = static_cast<uint32_t>(best_slot);
            const uint16_t veid = hot_slot_eid_[l][s];
            const uint64_t voff = hot_slot_vram_off_[l][s];
            const size_t before_cnt = hot_cap_[l];
            is_hot_[l][veid] = false;
            eid_to_slot_[l][veid] = -1;
            hyst_ontime_[l][veid] = 0u;
            is_hot_[l][eid] = true;
            eid_to_slot_[l][eid] = static_cast<int32_t>(s);
            hot_slot_eid_[l][s] = static_cast<uint16_t>(eid);
            hyst_ontime_[l][eid] = 0u;
            hyst_unvisited_[l][eid] = 0u;
            ++hyst_swaps_;
            if (hot_cap_[l] != before_cnt) ++kirchhoff_;
            if (moe_ev_pending_) {
                cudaStreamWaitEvent(stream_dma_, ev_moe_done_, 0);
                moe_ev_pending_ = false;
            }
            cudaMemcpyAsync(d_p4_hot_ + voff, h_cold_experts_ + host_exp_off_[l][eid],
                            host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_dma_);
            const uint32_t rslot = (dma_ring_idx_++) & 63u;
            uint8_t* ring_base = h_dma_stage_ + (13ULL << 20) + static_cast<size_t>(rslot) * 256ULL;
            LayerHotEntry* h_upd = reinterpret_cast<LayerHotEntry*>(ring_base);
            h_upd[0] = LayerHotEntry{};
            h_upd[1] = make_hot_entry(l, s);
            uint32_t* h_mask = reinterpret_cast<uint32_t*>(ring_base + 128ULL);
            h_mask[0] = h_mask[1] = h_mask[2] = h_mask[3] = 0u;
            for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                if (is_hot_[l][e]) h_mask[e >> 5] |= (1u << (e & 31u));
            }
            cudaMemcpyAsync(d_hot_masks_ + static_cast<size_t>(l) * 4u, h_mask, 16u, cudaMemcpyHostToDevice, stream_dma_);
            LayerHotEntry* d_ltbl = hot_table_dev() + static_cast<size_t>(l) * N_EXPERTS;
            cudaMemcpyAsync(d_ltbl + veid, &h_upd[0], sizeof(LayerHotEntry), cudaMemcpyHostToDevice, stream_dma_);
            cudaMemcpyAsync(d_ltbl + eid, &h_upd[1], sizeof(LayerHotEntry), cudaMemcpyHostToDevice, stream_dma_);
            cudaEventRecord(ev_dma_, stream_dma_);
            dma_pending_ = true;
        }
    }

    void enqueue_p223a_prefetch_async(uint32_t nl, uint32_t B, const uint32_t* d_pred_cold_bm) {
        const uint32_t* d_pred_all_bm = reinterpret_cast<const uint32_t*>(d_s2_work_ + (14ULL << 20) + 256ULL);
        uint32_t* h_pred_cold_pin = reinterpret_cast<uint32_t*>(h_dma_stage_ + (12ULL << 20) + 4096ULL);
        uint32_t* h_pred_all_pin  = reinterpret_cast<uint32_t*>(h_dma_stage_ + (12ULL << 20) + 8192ULL);
        cudaEventRecord(ev_route_, stream_main_);
        cudaStreamWaitEvent(stream_d2h_, ev_route_, 0);
        cudaMemcpyAsync(h_pred_cold_pin, d_pred_cold_bm, B * 16u, cudaMemcpyDeviceToHost, stream_d2h_);
        cudaMemcpyAsync(h_pred_all_pin, d_pred_all_bm, B * 16u, cudaMemcpyDeviceToHost, stream_d2h_);
        cudaEventRecord(ev_pred_dma_, stream_d2h_);
        pred_d2h_pending_ = true;
        pred_target_l_ = nl;
    }

    void start_p223a_cold_h2d(uint32_t l, uint32_t B) {
        cur_prefetch_l_ = -1;
        cur_prefetch_cnt_ = 0u;
        if (!pred_d2h_pending_ || pred_target_l_ != l) return;
        pred_d2h_pending_ = false;
        while (cudaEventQuery(ev_pred_dma_) == cudaErrorNotReady) {
        #if defined(__x86_64__)
            __builtin_ia32_pause();
        #endif
        }
        const uint32_t* h_pred_cold_pin = reinterpret_cast<const uint32_t*>(h_dma_stage_ + (12ULL << 20) + 4096ULL);
        const uint32_t* h_pred_all_pin  = reinterpret_cast<const uint32_t*>(h_dma_stage_ + (12ULL << 20) + 8192ULL);
        const uint64_t kBankBytes = 7ULL << 20;
        const uint64_t bank_off = static_cast<uint64_t>(l & 1u) * kBankBytes;
        const uint64_t slot_stride = (l >= 20u) ? EXPERT_45BPW_G32_BYTES : EXPERT_3125BPW_SOA_BYTES;
        const uint32_t max_slots = static_cast<uint32_t>(kBankBytes / slot_stride);
        if (bank_main_pending_[l & 1u]) {
            cudaStreamWaitEvent(stream_dma_, ev_bank_main_[l & 1u], 0);
            bank_main_pending_[l & 1u] = false;
        }
        cur_prefetch_l_ = static_cast<int32_t>(l);
        if (B == 1u) {
            for (uint32_t pw = 0u; pw < 4u && cur_prefetch_cnt_ < max_slots; ++pw) {
                uint32_t m = h_pred_cold_pin[pw];
                while (m != 0u && cur_prefetch_cnt_ < max_slots) {
                    const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= (m - 1u);
                    const uint32_t eid = pw * 32u + bi;
                    if (eid < N_EXPERTS && !is_hot_[l][eid]) {
                        const uint32_t idx = cur_prefetch_cnt_++;
                        cur_prefetch_eids_[idx] = static_cast<uint16_t>(eid);
                        cudaMemcpyAsync(d_s2_work_ + bank_off + static_cast<uint64_t>(idx) * slot_stride,
                                        h_cold_experts_ + host_exp_off_[l][eid],
                                        host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_dma_);
                    }
                }
            }
        } else {
            uint16_t votes[N_EXPERTS]{};
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t pw = 0u; pw < 4u; ++pw) {
                    uint32_t ma = h_pred_all_pin[b * 4u + pw];
                    while (ma) {
                        const uint32_t eid = pw * 32u + static_cast<uint32_t>(__builtin_ctz(ma));
                        ma &= (ma - 1u);
                        if (eid < N_EXPERTS && !is_hot_[l][eid]) votes[eid] += 2u;
                    }
                    uint32_t mc = h_pred_cold_pin[b * 4u + pw];
                    while (mc) {
                        const uint32_t eid = pw * 32u + static_cast<uint32_t>(__builtin_ctz(mc));
                        mc &= (mc - 1u);
                        if (eid < N_EXPERTS && !is_hot_[l][eid]) votes[eid] += 8u;
                    }
                }
            }
            for (uint32_t s = 0u; s < max_slots; ++s) {
                int32_t best_eid = -1;
                uint16_t best_v = 0u;
                for (uint32_t eid = 0u; eid < N_EXPERTS; ++eid) {
                    if (votes[eid] > best_v) {
                        best_v = votes[eid];
                        best_eid = static_cast<int32_t>(eid);
                    }
                }
                if (best_eid < 0) break;
                const uint32_t eid = static_cast<uint32_t>(best_eid);
                votes[eid] = 0u;
                const uint32_t idx = cur_prefetch_cnt_++;
                cur_prefetch_eids_[idx] = static_cast<uint16_t>(eid);
                cudaMemcpyAsync(d_s2_work_ + bank_off + static_cast<uint64_t>(idx) * slot_stride,
                                h_cold_experts_ + host_exp_off_[l][eid],
                                host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_dma_);
            }
        }
        if (cur_prefetch_cnt_ > 0u) {
            cudaEventRecord(ev_dma_, stream_dma_);
            dma_pending_ = true;
        }
    }

private:
    void setup_views() {
        const uint8_t* p0_sc_base = d_p0_ + ATTN_P0_WORDS_BYTES;
        for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
            auto& lv = lview_[l];
            const auto& ld = layers_[l];
            const auto& as = aux_.layers[l];
            const bool is_full = (ld.is_full_attn != 0u);
            const bool is_loop = (ld.is_loop_layer != 0u);
            lv.in_norm_or_q_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_in_norm_or_q_bf16);
            lv.k_norm_bf16 = is_full ? reinterpret_cast<const uint16_t*>(d_p2_ + as.off_k_norm_bf16) : nullptr;
            lv.v_norm_bf16 = is_full ? reinterpret_cast<const uint16_t*>(d_p2_ + as.off_v_norm_bf16) : nullptr;
            lv.post_attn_norm_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_post_attn_norm_bf16);
            lv.q_norm_scale_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_q_norm_scale_bf16);
            lv.rel_norm_scale_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_rel_norm_scale_bf16);
            lv.rel_proj_t_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_rel_proj_t_bf16);
            lv.sink_proj_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_sink_proj_bf16);
            lv.attn_input_q_f32 = (l > 0u) ? reinterpret_cast<const float*>(d_p2_ + as.off_attn_input_q_f32) : nullptr;
            lv.mlp_input_q_f32 = reinterpret_cast<const float*>(d_p2_ + as.off_mlp_input_q_f32);
            lv.k_sconv_a_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_k_sconv_a_bf16);
            lv.k_sconv_b_bf16 = is_full ? reinterpret_cast<const uint16_t*>(d_p2_ + as.off_k_sconv_b_bf16) : nullptr;
            lv.v_sconv_a_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_v_sconv_a_bf16);
            lv.v_sconv_b_bf16 = is_full ? reinterpret_cast<const uint16_t*>(d_p2_ + as.off_v_sconv_b_bf16) : nullptr;
            lv.post_attn_sconv_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_post_attn_sconv_bf16);
            lv.post_mlp_sconv_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_post_mlp_sconv_bf16);
            lv.router_bias_f32 = reinterpret_cast<const float*>(d_p2_ + as.off_router_bias_f32);
            lv.p223a_w1_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_p223a_w1_bf16);
            lv.p223a_w2_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_p223a_w2_bf16);
            lv.wb_u8_f32 = reinterpret_cast<const float*>(d_p2_ + as.off_wb_u8_f32);
            lv.wb_v8_f32 = reinterpret_cast<const float*>(d_p2_ + as.off_wb_v8_f32);
            lv.wb_inv64_f32 = reinterpret_cast<float*>(d_p2_ + as.off_wb_inv64_f32);
            lv.wb_alpha = as.wb_alpha;
            lv.gamma_damp = as.gamma_damp;
            if (is_loop) {
                const uint32_t lp = l - LOOP_START;
                lv.router_bf16 = reinterpret_cast<const uint16_t*>(d_p1b_ + aux_.p1b_loop_gate_off[lp]);
                for (uint32_t m = 0u; m < 4u; ++m) {
                    lv.msg_down_bf16[m] = reinterpret_cast<const uint16_t*>(d_p1b_ + aux_.p1b_msg_down_off[lp][m]);
                    lv.msg_fg_bf16[m] = reinterpret_cast<const uint16_t*>(d_p1b_ + aux_.p1b_msg_fg_off[lp][m]);
                    lv.msg_mg_bf16[m] = reinterpret_cast<const uint16_t*>(d_p1b_ + aux_.p1b_msg_mg_off[lp][m]);
                }
            } else {
                lv.router_bf16 = reinterpret_cast<const uint16_t*>(d_p2_ + as.off_nonloop_router_bf16);
            }
            for (int r = 0; r < 6; ++r) {
                const auto& desc = linears_[static_cast<size_t>(ld.linear_idx[r])];
                auto& dv = lv.lin[r];
                dv.out_dim = desc.out_dim;
                dv.in_dim = desc.in_dim;
                dv.is_bf16 = (desc.is_bf16 != 0u);
                if (dv.is_bf16) {
                    const uint64_t off = static_cast<uint64_t>(l - LOOP_START) * HIDDEN_SIZE * Q_DIM * 2ULL;
                    dv.w_bf16 = reinterpret_cast<const uint16_t*>(d_p1_ + off);
                } else {
                    dv.w_u64 = reinterpret_cast<const uint64_t*>(d_p0_ + desc.words_byte_offset);
                    dv.w_sc = reinterpret_cast<const uint16_t*>(p0_sc_base + desc.scales_byte_offset);
                }
            }
        }
        lm_view_.out_dim = UNPADDED_VOCAB_SIZE;
        lm_view_.in_dim = HIDDEN_SIZE;
        lm_view_.is_bf16 = false;
        lm_view_.w_u64 = reinterpret_cast<const uint64_t*>(d_p3_);
        lm_view_.w_sc = reinterpret_cast<const uint16_t*>(d_p3_ + LM_HEAD_WORDS_BYTES);
    }

    int32_t find_cur_prefetch_slot(uint32_t l, uint32_t eid) const {
        if (cur_prefetch_l_ != static_cast<int32_t>(l)) return -1;
        for (uint32_t i = 0u; i < cur_prefetch_cnt_; ++i) {
            if (cur_prefetch_eids_[i] == eid) return static_cast<int32_t>(i);
        }
        return -1;
    }

    bool check_cold_batch_safe(int rc, const SilqingSecdedStats& st) {
        cpu_secded_sec_ += st.sec_repaired;
        cpu_secded_ded_ += st.ded_trapped;
        return (rc == 0 && st.safe_halt == 0 && st.ded_trapped == 0u);
    }

    bool dispatch_moe_layer(
        uint32_t l, uint32_t B, const float* d_x_norm, float* d_mlp_out,
        float* d_mlp_gu, float* d_mlp_mid, float* d_exp_y, float* d_cold_y, uint8_t* d_cold_exp_buf,
        int8_t* d_xh, int8_t* d_xm, int8_t* d_xl, float* d_xsc, int32_t* d_xsumq,
        int8_t* d_xh_mid, int8_t* d_xm_mid, int8_t* d_xl_mid, float* d_xsc_mid, int32_t* d_xsum_mid,
        __half* d_ahi, __half* d_alo, __half* d_ahi_mid, __half* d_alo_mid,
        const uint32_t* d_exp_ids, const float* d_exp_w,
        const uint32_t* d_cold_bm, const uint32_t* d_pred_bm,
        bool use_cold_avx, bool capture_only = false, StepBreakdown* bd = nullptr
    ) {
        (void)d_exp_w;
        (void)d_cold_bm;
        (void)d_pred_bm;
        (void)d_mlp_mid;
        (void)d_ahi;
        (void)d_alo;
        (void)d_ahi_mid;
        (void)d_alo_mid;
        const bool is_exit45 = (l >= 20u);
        if (!capture_only) begin_hyst2_layer(l);
        if (B == 1u) {
            HotExpBatch8* d_hb8 = reinterpret_cast<HotExpBatch8*>(d_aux_work_ + (14ULL << 20));
            PinRoutePacket* d_route_pkt = reinterpret_cast<PinRoutePacket*>(d_aux_work_ + (14ULL << 20) + 512ULL);
            PinRoutePacket* h_pkt_pin = reinterpret_cast<PinRoutePacket*>(h_dma_stage_ + (10ULL << 20));
            float* h_x_pin = reinterpret_cast<float*>(h_dma_stage_ + (8ULL << 20));
            float* h_cold_out_pin = reinterpret_cast<float*>(h_dma_stage_ + (9ULL << 20));

            if (!capture_only) {
                cudaEventRecord(ev_route_, stream_main_);
                cudaStreamWaitEvent(stream_d2h_, ev_route_, 0);
                cudaMemcpyAsync(h_pkt_pin, d_route_pkt, sizeof(PinRoutePacket), cudaMemcpyDeviceToHost, stream_d2h_);
                cudaMemcpyAsync(h_x_pin, d_x_norm, HIDDEN_SIZE * 4u, cudaMemcpyDeviceToHost, stream_d2h_);
                cudaEventRecord(ev_route_dma_, stream_d2h_);
            }

            const uint32_t gm_idx = is_exit45 ? 1u : 0u;
            if (!capture_only && graph_moe_valid_[gm_idx]) {
                cudaGraphLaunch(graph_moe_hot_[gm_idx], stream_main_);
            } else {
                const bool cap_moe = (capture_only && !graph_moe_valid_[gm_idx]);
                if (cap_moe) cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeRelaxed);
                if (is_exit45) {
                    inkling2_b1_45bpw_8lane_batch8_auto_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_xh, d_xm, d_xl, d_xsc, d_xsumq, d_mlp_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                    inkling2_swiglu_h4_q22_batch8_auto_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_mlp_gu, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, MOE_INTER);
                    inkling2_b1_45bpw_4lane_batch8_auto_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, d_exp_y, HIDDEN_SIZE, MOE_INTER, d_canary_);
                } else {
                    inkling2_b1_3bpw_w13_8lane_batch8_auto_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_xh, d_xm, d_xl, d_xsc, d_xsumq, d_mlp_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                    inkling2_swiglu_h4_q22_batch8_auto_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_mlp_gu, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, MOE_INTER);
                    inkling2_b1_3bpw_w2_4lane_batch8_auto_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, TOP_K_EXPERTS), 128, 0, stream_main_>>>(
                        d_hb8, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, d_exp_y, HIDDEN_SIZE, MOE_INTER, d_canary_);
                }
                inkling2_reduce_batch8_sum_auto_sm86<<<(HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_hb8, d_exp_y, d_mlp_out, HIDDEN_SIZE);
                if (cap_moe) {
                    cudaGraph_t gm{};
                    if (cudaStreamEndCapture(stream_main_, &gm) == cudaSuccess && gm != nullptr) {
                        cudaGraphInstantiate(&graph_moe_hot_[gm_idx], gm, nullptr, nullptr, 0);
                        cudaGraphDestroy(gm);
                        graph_moe_valid_[gm_idx] = true;
                    }
                }
            }
            if (capture_only) return true;
            cudaEventRecord(ev_moe_done_, stream_main_);
            moe_ev_pending_ = true;

            while (cudaEventQuery(ev_route_dma_) == cudaErrorNotReady) {
            #if defined(__x86_64__)
                __builtin_ia32_pause();
            #endif
            }

            if (l > 0u || prev_active_valid_[l][0]) {
                uint32_t layer_pred_hit = 0u;
                for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
                    const uint32_t eid = h_pkt_pin->eids[k];
                    if (eid_to_slot_[l][eid] < 0 && ((h_pkt_pin->pred_bm[eid >> 5] >> (eid & 31u)) & 1u) != 0u) {
                        ++layer_pred_hit;
                    }
                }
                p223a_hits_ += layer_pred_hit;
                p223a_total_ += h_pkt_pin->cold_cnt;
                for (uint32_t pw = 0u; pw < 4u; ++pw) {
                    uint32_t bm = h_pkt_pin->pred_bm[pw];
                    while (bm) {
                        const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bm));
                        bm &= (bm - 1u);
                        const uint32_t peid = pw * 32u + bi;
                        if (peid < N_EXPERTS) __builtin_prefetch(h_cold_experts_ + host_exp_off_[l][peid], 0, 1);
                    }
                }
            }
            if (h_pkt_pin->cold_cnt > 0u) {
                SilqingColdJob jobs[TOP_K_EXPERTS]{};
                uint32_t n_cpu = 0u;
                const uint64_t bank_off = static_cast<uint64_t>(l & 1u) * (7ULL << 20);
                const uint64_t slot_stride = is_exit45 ? EXPERT_45BPW_G32_BYTES : EXPERT_3125BPW_SOA_BYTES;
                HotExpBatch8* h_pref_hb = reinterpret_cast<HotExpBatch8*>(h_dma_stage_ + (10ULL << 20) + 1024ULL);
                HotExpBatch8* d_hb8_pref = reinterpret_cast<HotExpBatch8*>(d_s2_work_ + (14ULL << 20) + 16384ULL);
                auto launch_b1_batch8_on = [&](uint32_t cnt) {
                    cudaMemcpyAsync(d_hb8_pref, h_pref_hb, sizeof(HotExpBatch8), cudaMemcpyHostToDevice, stream_main_);
                    if (is_exit45) {
                        inkling2_b1_45bpw_8lane_batch8_auto_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_xh, d_xm, d_xl, d_xsc, d_xsumq, d_mlp_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                        inkling2_swiglu_h4_q22_batch8_auto_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_mlp_gu, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, MOE_INTER);
                        inkling2_b1_45bpw_4lane_batch8_auto_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, d_exp_y, HIDDEN_SIZE, MOE_INTER, d_canary_);
                    } else {
                        inkling2_b1_3bpw_w13_8lane_batch8_auto_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_xh, d_xm, d_xl, d_xsc, d_xsumq, d_mlp_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                        inkling2_swiglu_h4_q22_batch8_auto_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_mlp_gu, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, MOE_INTER);
                        inkling2_b1_3bpw_w2_4lane_batch8_auto_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, cnt), 128, 0, stream_main_>>>(
                            d_hb8_pref, d_xh_mid, d_xm_mid, d_xl_mid, d_xsc_mid, d_xsum_mid, d_exp_y, HIDDEN_SIZE, MOE_INTER, d_canary_);
                    }
                    inkling2_reduce_batch8_sum_auto_sm86<<<(HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                        d_hb8_pref, d_exp_y, d_mlp_out, HIDDEN_SIZE);
                };
                auto fill_hb_slot = [&](uint32_t s, const uint8_t* w13_p, float ew) {
                    h_pref_hb->w13_p[s] = w13_p;
                    if (is_exit45) {
                        h_pref_hb->w13_s[s] = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 72ULL * 16ULL);
                        h_pref_hb->w2_p[s]  = w13_p + (EXPERT_45BPW_G32_BYTES * 2ULL) / 3ULL;
                        h_pref_hb->w2_s[s]  = reinterpret_cast<const uint16_t*>(h_pref_hb->w2_p[s] + 2304ULL * 36ULL * 16ULL);
                    } else {
                        h_pref_hb->w13_s[s] = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 18ULL * 48ULL);
                        h_pref_hb->w2_p[s]  = w13_p + (EXPERT_3125BPW_SOA_BYTES * 2ULL) / 3ULL;
                        h_pref_hb->w2_s[s]  = reinterpret_cast<const uint16_t*>(h_pref_hb->w2_p[s] + 2304ULL * 9ULL * 48ULL);
                    }
                    h_pref_hb->weights[s] = ew;
                };

                *h_pref_hb = HotExpBatch8{};
                uint32_t pref_cnt = 0u;
                int32_t unpref_gpu_k[TOP_K_EXPERTS]{};
                uint32_t n_unpref_gpu = 0u;

                for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
                    const uint32_t eid = h_pkt_pin->eids[k];
                    if (eid_to_slot_[l][eid] >= 0) continue;
                    const int32_t pslot = find_cur_prefetch_slot(l, eid);
                    if (pslot >= 0) {
                        const bool dma_ready = (cudaEventQuery(ev_dma_) == cudaSuccess);
                        if (dma_pending_) {
                            cudaStreamWaitEvent(stream_main_, ev_dma_, 0);
                            dma_pending_ = false;
                        }
                        const uint8_t* w13_p = d_s2_work_ + bank_off + static_cast<uint64_t>(pslot) * slot_stride;
                        fill_hb_slot(pref_cnt++, w13_p, h_pkt_pin->ews[k]);
                        const double ser_s = is_exit45 ? 3.62e-4 : 2.52e-4;
                        p223a_serial_s_ += ser_s;
                        if (!dma_ready) p223a_stall_s_ += 5.0e-5;
                        if (bd) bd->gcold_pref += 1ULL;
                    } else if (!use_cold_avx) {
                        unpref_gpu_k[n_unpref_gpu++] = static_cast<int32_t>(k);
                    } else {
                        const uint8_t* w13_c = h_cold_experts_ + host_exp_off_[l][eid];
                        jobs[n_cpu].tok_idx = 0;
                        jobs[n_cpu].is_45bpw = is_exit45 ? 1 : 0;
                        jobs[n_cpu].weight = h_pkt_pin->ews[k];
                        jobs[n_cpu].w13_ptr = w13_c;
                        if (is_exit45) {
                            jobs[n_cpu].w13_sc = reinterpret_cast<const uint16_t*>(w13_c + 2304ULL * 72ULL * 16ULL);
                            jobs[n_cpu].w2_ptr = w13_c + (EXPERT_45BPW_G32_BYTES * 2ULL) / 3ULL;
                            jobs[n_cpu].w2_sc = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(jobs[n_cpu].w2_ptr) + 2304ULL * 36ULL * 16ULL);
                        } else {
                            jobs[n_cpu].w13_sc = reinterpret_cast<const uint16_t*>(w13_c + 2304ULL * 18ULL * 48ULL);
                            jobs[n_cpu].w2_ptr = w13_c + (EXPERT_3125BPW_SOA_BYTES * 2ULL) / 3ULL;
                            jobs[n_cpu].w2_sc = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(jobs[n_cpu].w2_ptr) + 2304ULL * 9ULL * 48ULL);
                        }
                        ++n_cpu;
                    }
                }
                if (pref_cnt > 0u) {
                    h_pref_hb->count = pref_cnt;
                    launch_b1_batch8_on(pref_cnt);
                    cudaEventRecord(ev_moe_done_, stream_main_);
                    moe_ev_pending_ = true;
                }
                for (uint32_t ug = 0u; ug < n_unpref_gpu; ++ug) {
                    const uint32_t k = static_cast<uint32_t>(unpref_gpu_k[ug]);
                    const uint32_t eid = h_pkt_pin->eids[k];
                    const auto t0 = std::chrono::steady_clock::now();
                    cudaMemcpyAsync(d_cold_exp_buf, h_cold_experts_ + host_exp_off_[l][eid],
                                    host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_main_);
                    cudaStreamSynchronize(stream_main_);
                    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    p223a_stall_s_ += dt_s;
                    p223a_serial_s_ += dt_s;
                    *h_pref_hb = HotExpBatch8{};
                    fill_hb_slot(0u, d_cold_exp_buf, h_pkt_pin->ews[k]);
                    h_pref_hb->count = 1u;
                    launch_b1_batch8_on(1u);
                }
                if (n_cpu > 0u) {
                    const auto t_c0 = std::chrono::steady_clock::now();
                    std::memset(h_cold_out_pin, 0, HIDDEN_SIZE * 4u);
                    SilqingSecdedStats st{};
                    const int cold_rc = silqing_avx512_run_cold_batch(
                        h_x_pin, 1, static_cast<int>(n_cpu), jobs, h_cold_out_pin, &st);
                    if (!check_cold_batch_safe(cold_rc, st)) {
                        std::memset(h_cold_out_pin, 0, HIDDEN_SIZE * 4u);
                        return false;
                    }
                    const double dt_c = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
                    if (bd) {
                        bd->cold_cpu_ms += dt_c * 1.0e3;
                        bd->cold_layers += 1ULL;
                        bd->cold_jobs += n_cpu;
                    }
                    double dt_stall = 0.0;
                    if (h_pkt_pin->hot_cnt == 0u && pref_cnt == 0u) {
                        dt_stall = dt_c;
                    } else if (cudaEventQuery(ev_moe_done_) == cudaSuccess) {
                        float gpu_ms = 0.0f;
                        cudaEventElapsedTime(&gpu_ms, ev_route_, ev_moe_done_);
                        dt_stall = std::max(0.0, dt_c - double(gpu_ms) * 1.0e-3);
                    }
                    p223a_stall_s_ += dt_stall;
                    p223a_serial_s_ += dt_c;
                    cudaMemcpyAsync(d_cold_y, h_cold_out_pin, HIDDEN_SIZE * 4u, cudaMemcpyHostToDevice, stream_main_);
                    inkling2_vec_accum_sm86<<<(HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                        d_mlp_out, d_cold_y, 1.0f, HIDDEN_SIZE, 0u);
                }
            }
            if (cur_prefetch_cnt_ > 0u) {
                cudaEventRecord(ev_bank_main_[l & 1u], stream_main_);
                bank_main_pending_[l & 1u] = true;
            }
            for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) update_hyst2_slot(l, h_pkt_pin->eids[k], 1u);
            prev_active_valid_[l][0] = true;
        } else {
            uint32_t* eids = reinterpret_cast<uint32_t*>(h_dma_stage_ + (12ULL << 20));
            float* ews = reinterpret_cast<float*>(eids + B * TOP_K_EXPERTS);
            float* h_x_pin = reinterpret_cast<float*>(h_dma_stage_ + (8ULL << 20));
            float* h_cold_out_pin = reinterpret_cast<float*>(h_dma_stage_ + (9ULL << 20));
            const uint32_t* h_pred_all_pin = reinterpret_cast<const uint32_t*>(h_dma_stage_ + (12ULL << 20) + 8192ULL);
            const auto t_ms0 = std::chrono::steady_clock::now();
            // Launch eids + x_norm D2H on stream_d2h_ concurrently with Q22 quant on stream_main_!
            cudaEventRecord(ev_route_, stream_main_);
            cudaStreamWaitEvent(stream_d2h_, ev_route_, 0);
            cudaMemcpyAsync(h_x_pin, d_x_norm, B * HIDDEN_SIZE * 4u, cudaMemcpyDeviceToHost, stream_d2h_);
            cudaMemcpyAsync(eids, d_exp_ids, B * TOP_K_EXPERTS * 8u, cudaMemcpyDeviceToHost, stream_d2h_);
            cudaEventRecord(ev_route_dma_, stream_d2h_);
            cudaMemsetAsync(d_mlp_out, 0, B * HIDDEN_SIZE * 4u, stream_main_);
            int8_t* d_b1_xh = reinterpret_cast<int8_t*>(d_s2_work_ + (14ULL << 20) + 229376ULL);
            int8_t* d_b1_xm = d_b1_xh + 49152ULL;
            int8_t* d_b1_xl = d_b1_xm + 49152ULL;
            float* d_b1_xsc = reinterpret_cast<float*>(d_b1_xl + 49152ULL);
            int32_t* d_b1_xsumq = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(d_b1_xsc) + 6144ULL);
            inkling2_h4_q22_batch_sm86<<<dim3(((HIDDEN_SIZE >> 5) + 15u) / 16u, B), 128, 0, stream_main_>>>(
                d_x_norm, d_b1_xh, d_b1_xm, d_b1_xl, d_b1_xsc, d_b1_xsumq, B, HIDDEN_SIZE);
            while (cudaEventQuery(ev_route_dma_) == cudaErrorNotReady) {
            #if defined(__x86_64__)
                __builtin_ia32_pause();
            #endif
            }
            if (bd) bd->moe_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ms0).count();

            uint8_t cnt[N_EXPERTS]{};
            uint16_t b_masks[N_EXPERTS]{};
            float w_grid[N_EXPERTS][16]{};
            uint32_t layer_pred_hit = 0u;
            uint32_t layer_pred_tot = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                const bool chk_pred = (l > 0u || prev_active_valid_[l][b]);
                for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
                    const uint32_t eid = eids[b * TOP_K_EXPERTS + k];
                    if (eid < N_EXPERTS) {
                        if (chk_pred && eid_to_slot_[l][eid] < 0) {
                            ++layer_pred_tot;
                            if (((h_pred_all_pin[b * 4u + (eid >> 5)] >> (eid & 31u)) & 1u) != 0u) {
                                ++layer_pred_hit;
                            }
                        }
                        const uint16_t bit = static_cast<uint16_t>(1u << b);
                        if ((b_masks[eid] & bit) == 0u) {
                            cnt[eid] += 1u;
                            b_masks[eid] |= bit;
                        }
                        w_grid[eid][b] += ews[b * TOP_K_EXPERTS + k];
                    }
                }
            }
            p223a_hits_ += layer_pred_hit;
            p223a_total_ += layer_pred_tot;
            const uint32_t b_star = 6u;
            const uint32_t max_cpu_jobs = 128u;
            uint32_t hot_b1[N_EXPERTS]{}, hot_b2[N_EXPERTS]{}, hot_b3[N_EXPERTS]{};
            uint32_t gpu_cold_eids[N_EXPERTS]{}, cpu_cold_eids[N_EXPERTS]{}, unpref_gc_eids[N_EXPERTS]{};
            int32_t gpu_cold_pslot[N_EXPERTS]{};
            uint32_t n_b1 = 0u, n_b2 = 0u, n_b3 = 0u, n_gcold = 0u, n_ccold = 0u, n_unpref_gc = 0u;
            uint32_t max_b2 = 0u, max_b3 = 0u;
            uint32_t cpu_job_cnt = 0u;
            const uint64_t bank_off = static_cast<uint64_t>(l & 1u) * (7ULL << 20);
            const uint64_t slot_stride = is_exit45 ? EXPERT_45BPW_G32_BYTES : EXPERT_3125BPW_SOA_BYTES;
            uint8_t* const d_unpref_pool = d_aux_work_ + (1ULL << 20);
            const uint32_t unpref_chunk_cap = is_exit45 ? 2u : 4u;
            bool hot_uses_pref = false;
            auto push_hot_bucket = [&](uint32_t eid, uint8_t c) -> bool {
                if (c == 1u && n_b1 < 128u) { hot_b1[n_b1++] = eid; return true; }
                if (c >= 2u && c <= 8u && n_b2 < 64u) { hot_b2[n_b2++] = eid; if (c > max_b2) max_b2 = c; return true; }
                if (c >= 9u && n_b3 < 64u) { hot_b3[n_b3++] = eid; if (c > max_b3) max_b3 = c; return true; }
                return false;
            };
            for (uint32_t eid = 0u; eid < N_EXPERTS; ++eid) {
                const uint8_t c = cnt[eid];
                if (c == 0u) continue;
                if (eid_to_slot_[l][eid] >= 0) {
                    push_hot_bucket(eid, c);
                } else {
                    const int32_t pslot = find_cur_prefetch_slot(l, eid);
                    if (pslot >= 0 && push_hot_bucket(eid, c)) {
                        hot_uses_pref = true;
                        if (bd) bd->gcold_pref += 1ULL;
                        p223a_serial_s_ += 2.2e-4;
                    } else if (pslot >= 0) {
                        gpu_cold_pslot[n_gcold] = pslot;
                        gpu_cold_eids[n_gcold++] = eid;
                    } else if (use_cold_avx && c < b_star && (cpu_job_cnt + c) <= max_cpu_jobs) {
                        cpu_cold_eids[n_ccold++] = eid;
                        cpu_job_cnt += c;
                    } else {
                        unpref_gc_eids[n_unpref_gc++] = eid;
                    }
                }
            }
            if (hot_uses_pref && dma_pending_) {
                cudaStreamWaitEvent(stream_main_, ev_dma_, 0);
                dma_pending_ = false;
            }
            if (n_unpref_gc > 0u) {
                const uint32_t chunk0_n = std::min(n_unpref_gc, unpref_chunk_cap);
                for (uint32_t ci = 0u; ci < chunk0_n; ++ci) {
                    const uint32_t eid = unpref_gc_eids[ci];
                    cudaMemcpyAsync(d_unpref_pool + static_cast<uint64_t>(ci) * slot_stride,
                                    h_cold_experts_ + host_exp_off_[l][eid],
                                    host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_dma_);
                }
                cudaEventRecord(ev_dma_, stream_dma_);
                dma_pending_ = true;
            }

            auto fill_ptrs = [&](uint32_t eid, uint32_t idx_in_batch, const uint8_t*& w13_p, const uint16_t*& w13_s,
                                 const uint8_t*& w2_p, const uint16_t*& w2_s, const uint8_t* override_w13_base = nullptr) {
                if (override_w13_base != nullptr) {
                    w13_p = override_w13_base + static_cast<uint64_t>(idx_in_batch) * slot_stride;
                } else {
                    const int32_t slot = eid_to_slot_[l][eid];
                    if (slot >= 0) {
                        w13_p = d_p4_hot_ + hot_slot_vram_off_[l][slot];
                    } else {
                        const int32_t pslot = find_cur_prefetch_slot(l, eid);
                        w13_p = d_s2_work_ + bank_off + static_cast<uint64_t>(pslot) * slot_stride;
                    }
                }
                if (is_exit45) {
                    w13_s = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 72ULL * 16ULL);
                    w2_p  = w13_p + (EXPERT_45BPW_G32_BYTES * 2ULL) / 3ULL;
                    w2_s  = reinterpret_cast<const uint16_t*>(w2_p + 2304ULL * 36ULL * 16ULL);
                } else {
                    w13_s = reinterpret_cast<const uint16_t*>(w13_p + 2304ULL * 18ULL * 48ULL);
                    w2_p  = w13_p + (EXPERT_3125BPW_SOA_BYTES * 2ULL) / 3ULL;
                    w2_s  = reinterpret_cast<const uint16_t*>(w2_p + 2304ULL * 9ULL * 48ULL);
                }
            };

            if (bd) {
                bd->sum_nb1 += n_b1;
                bd->sum_nb2 += n_b2;
                bd->sum_nb3 += n_b3;
            }
            cudaEventRecord(ev_route_, stream_main_);
            if (n_b1 > 0u) {
                const auto t_b1s = std::chrono::steady_clock::now();
                HotExpBucket1W* h_b1 = reinterpret_cast<HotExpBucket1W*>(h_dma_stage_ + (11ULL << 20));
                HotExpBucket1W* d_b1 = reinterpret_cast<HotExpBucket1W*>(d_s2_work_ + (14ULL << 20) + 8192ULL);
                h_b1->count = n_b1;
                for (uint32_t i = 0u; i < n_b1; ++i) {
                    const uint32_t eid = hot_b1[i];
                    fill_ptrs(eid, i, h_b1->w13_p[i], h_b1->w13_s[i], h_b1->w2_p[i], h_b1->w2_s[i]);
                    const uint8_t bi = static_cast<uint8_t>(__builtin_ctz(b_masks[eid]));
                    h_b1->tok_idx[i] = bi;
                    h_b1->ew[i] = w_grid[eid][bi];
                }
                cudaMemcpyAsync(d_b1, h_b1, sizeof(HotExpBucket1W), cudaMemcpyHostToDevice, stream_main_);
                float* d_b1_gu = reinterpret_cast<float*>(d_s2_work_ + (14ULL << 20) + 524288ULL);
                int8_t* d_b1_mhi = reinterpret_cast<int8_t*>(d_b1_gu + 128ULL * 2u * MOE_INTER);
                int8_t* d_b1_mmd = d_b1_mhi + 151552ULL;
                int8_t* d_b1_mlo = d_b1_mmd + 151552ULL;
                float* d_b1_msc  = reinterpret_cast<float*>(d_b1_mlo + 151552ULL);
                int32_t* d_b1_msum = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(d_b1_msc) + 20480ULL);
                if (is_exit45) {
                    inkling2_b16_bucket1_45bpw_w13_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_xh, d_b1_xm, d_b1_xl, d_b1_xsc, d_b1_xsumq, d_b1_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                    inkling2_b16_bucket1_swiglu_h4_q22_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_gu, d_b1_mhi, d_b1_mmd, d_b1_mlo, d_b1_msc, d_b1_msum, MOE_INTER);
                    inkling2_b16_bucket1_45bpw_w2_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_mhi, d_b1_mmd, d_b1_mlo, d_b1_msc, d_b1_msum, d_mlp_out, HIDDEN_SIZE, MOE_INTER, d_canary_);
                } else {
                    inkling2_b16_bucket1_3bpw_w13_sm86<<<dim3((2u * MOE_INTER + 15u) / 16u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_xh, d_b1_xm, d_b1_xl, d_b1_xsc, d_b1_xsumq, d_b1_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                    inkling2_b16_bucket1_swiglu_h4_q22_sm86<<<dim3(((MOE_INTER >> 5) + 15u) / 16u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_gu, d_b1_mhi, d_b1_mmd, d_b1_mlo, d_b1_msc, d_b1_msum, MOE_INTER);
                    inkling2_b16_bucket1_3bpw_w2_sm86<<<dim3((HIDDEN_SIZE + 31u) / 32u, n_b1), 128, 0, stream_main_>>>(
                        d_b1, d_b1_mhi, d_b1_mmd, d_b1_mlo, d_b1_msc, d_b1_msum, d_mlp_out, HIDDEN_SIZE, MOE_INTER, d_canary_);
                }
                if (bd) {
                    cudaStreamSynchronize(stream_main_);
                    bd->moe_b1_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b1s).count();
                }
            }

            float* d_b16_gu = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_p7_) + (10ULL << 20));
            auto run_bucket_dispatch = [&](const uint32_t* beids, uint32_t n_b, uint32_t max_c, uint32_t slot_id,
                                           uint32_t col_cap, const uint8_t* override_w13 = nullptr) {
                if (n_b == 0u || max_c == 0u) return;
                HotExpBucketBatchW* h_bb = reinterpret_cast<HotExpBucketBatchW*>(h_dma_stage_ + (11ULL << 20) + (slot_id + 1u) * 8192ULL);
                HotExpBucketBatchW* d_bb = reinterpret_cast<HotExpBucketBatchW*>(d_s2_work_ + (14ULL << 20) + 409600ULL + slot_id * 8192ULL);
                h_bb->count = n_b;
                for (uint32_t i = 0u; i < n_b; ++i) {
                    const uint32_t eid = beids[i];
                    fill_ptrs(eid, i, h_bb->w13_p[i], h_bb->w13_s[i], h_bb->w2_p[i], h_bb->w2_s[i], override_w13);
                    uint32_t m = b_masks[eid], tc = 0u;
                    while (m) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= (m - 1u);
                        h_bb->tok_idx[i][tc] = static_cast<uint8_t>(b);
                        h_bb->tok_w[i][tc] = w_grid[eid][b];
                        ++tc;
                    }
                    h_bb->tok_cnt[i] = static_cast<uint8_t>(tc);
                }
                cudaMemcpyAsync(d_bb, h_bb, sizeof(HotExpBucketBatchW), cudaMemcpyHostToDevice, stream_main_);
                int8_t* d_b2_mhi = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(d_p7_) + (20ULL << 20));
                int8_t* d_b2_mmd = d_b2_mhi + 64ULL * 16u * MOE_INTER;
                int8_t* d_b2_mlo = d_b2_mmd + 64ULL * 16u * MOE_INTER;
                float* d_b2_msc = reinterpret_cast<float*>(d_b2_mlo + 64ULL * 16u * MOE_INTER);
                int32_t* d_b2_msum = reinterpret_cast<int32_t*>(d_b2_msc + 64ULL * 16u * (MOE_INTER >> 5));
                auto exec_imma = [&](auto tag_45, auto tag_cap) {
                    constexpr bool IS45 = decltype(tag_45)::value;
                    constexpr uint32_t CAP = decltype(tag_cap)::value;
                    const auto tw0 = std::chrono::steady_clock::now();
                    inkling2_b16_bucket_imma_k64_sm86<IS45, false, CAP><<<dim3((2u * MOE_INTER + 63u) / 64u, n_b), 128, 0, stream_main_>>>(
                        d_bb, d_b1_xh, d_b1_xm, d_b1_xl, d_b1_xsc, d_b16_gu, 2u * MOE_INTER, HIDDEN_SIZE, d_canary_);
                    if (bd && slot_id == 0u) { cudaStreamSynchronize(stream_main_); bd->moe_b2_w13_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count(); }
                    const auto tsw0 = std::chrono::steady_clock::now();
                    inkling2_b16_bucket_swiglu_q22_batch_sm86<<<dim3(((MOE_INTER >> 5) + 3u) / 4u, max_c, n_b), 128, 0, stream_main_>>>(
                        d_bb, d_b16_gu, d_b2_mhi, d_b2_mmd, d_b2_mlo, d_b2_msc, d_b2_msum, MOE_INTER, 0u, CAP);
                    if (bd && slot_id == 0u) { cudaStreamSynchronize(stream_main_); bd->moe_b2_sw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tsw0).count(); }
                    const auto tw20 = std::chrono::steady_clock::now();
                    inkling2_b16_bucket_imma_k64_sm86<IS45, true, CAP><<<dim3((HIDDEN_SIZE + 63u) / 64u, n_b), 128, 0, stream_main_>>>(
                        d_bb, d_b2_mhi, d_b2_mmd, d_b2_mlo, d_b2_msc, d_mlp_out, HIDDEN_SIZE, MOE_INTER, d_canary_);
                    if (bd && slot_id == 0u) { cudaStreamSynchronize(stream_main_); bd->moe_b2_w2_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw20).count(); }
                };
                if (col_cap <= 8u) {
                    if (is_exit45) exec_imma(std::true_type{}, std::integral_constant<uint32_t, 8u>{});
                    else           exec_imma(std::false_type{}, std::integral_constant<uint32_t, 8u>{});
                } else {
                    if (is_exit45) exec_imma(std::true_type{}, std::integral_constant<uint32_t, 16u>{});
                    else           exec_imma(std::false_type{}, std::integral_constant<uint32_t, 16u>{});
                }
            };
            const auto t_b2s = std::chrono::steady_clock::now();
            run_bucket_dispatch(hot_b2, n_b2, max_b2, 0u, 8u);
            if (bd && n_b2 > 0u) {
                cudaStreamSynchronize(stream_main_);
                bd->moe_b2_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b2s).count();
            }
            const auto t_b3s = std::chrono::steady_clock::now();
            run_bucket_dispatch(hot_b3, n_b3, max_b3, 1u, 16u);
            if (bd && n_b3 > 0u) {
                cudaStreamSynchronize(stream_main_);
                bd->moe_b3_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b3s).count();
            }

            uint32_t gc_slot_cursor = 0u;
            auto next_gc_slot = [&]() -> uint32_t {
                if (gc_slot_cursor >= 12u) {
                    cudaStreamSynchronize(stream_main_);
                    gc_slot_cursor = 0u;
                }
                return 2u + (gc_slot_cursor++);
            };
            auto run_gcold_one = [&](uint32_t eid, int32_t pslot) {
                const uint8_t* w13_p = nullptr;
                if (pslot >= 0) {
                    if (dma_pending_) {
                        cudaStreamWaitEvent(stream_main_, ev_dma_, 0);
                        dma_pending_ = false;
                    }
                    w13_p = d_s2_work_ + bank_off + static_cast<uint64_t>(pslot) * slot_stride;
                    p223a_serial_s_ += 2.2e-4;
                    if (bd) bd->gcold_pref += 1ULL;
                } else {
                    const auto t0 = std::chrono::steady_clock::now();
                    cudaMemcpyAsync(d_cold_exp_buf, h_cold_experts_ + host_exp_off_[l][eid],
                                    host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_main_);
                    cudaStreamSynchronize(stream_main_);
                    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    p223a_stall_s_ += dt_s;
                    p223a_serial_s_ += dt_s;
                    if (bd) {
                        bd->cold_pcie_ms += dt_s * 1.0e3;
                        bd->gcold_unpref += 1ULL;
                    }
                    w13_p = d_cold_exp_buf;
                }
                const uint32_t ce = static_cast<uint32_t>(cnt[eid]);
                const uint32_t cap = (ce <= 8u) ? 8u : 16u;
                const uint32_t gc_slot = next_gc_slot();
                run_bucket_dispatch(&eid, 1u, ce, gc_slot, cap, w13_p);
            };
            uint32_t n_pref_gc = 0u;
            for (uint32_t gi = 0u; gi < n_gcold; ++gi) {
                if (gpu_cold_pslot[gi] >= 0) {
                    run_gcold_one(gpu_cold_eids[gi], gpu_cold_pslot[gi]);
                    ++n_pref_gc;
                }
            }
            cudaEventRecord(ev_moe_done_, stream_main_);
            if (n_ccold > 0u) {
                std::vector<SilqingColdJob> jobs;
                jobs.reserve(n_ccold * 4u);
                for (uint32_t ci = 0u; ci < n_ccold; ++ci) {
                    const uint32_t eid = cpu_cold_eids[ci];
                    const uint8_t* w13_c = h_cold_experts_ + host_exp_off_[l][eid];
                    const uint16_t* w13_s = is_exit45
                        ? reinterpret_cast<const uint16_t*>(w13_c + 2304ULL * 72ULL * 16ULL)
                        : reinterpret_cast<const uint16_t*>(w13_c + 2304ULL * 18ULL * 48ULL);
                    const uint8_t* w2_c = w13_c + (is_exit45 ? ((EXPERT_45BPW_G32_BYTES * 2ULL) / 3ULL) : ((EXPERT_3125BPW_SOA_BYTES * 2ULL) / 3ULL));
                    const uint16_t* w2_s = is_exit45
                        ? reinterpret_cast<const uint16_t*>(w2_c + 2304ULL * 36ULL * 16ULL)
                        : reinterpret_cast<const uint16_t*>(w2_c + 2304ULL * 9ULL * 48ULL);
                    for (uint32_t b = 0u; b < B; ++b) {
                        const float wsum = w_grid[eid][b];
                        if (wsum == 0.0f) continue;
                        SilqingColdJob jb{};
                        jb.tok_idx = static_cast<int>(b);
                        jb.is_45bpw = is_exit45 ? 1 : 0;
                        jb.weight = wsum;
                        jb.w13_ptr = w13_c;
                        jb.w13_sc = w13_s;
                        jb.w2_ptr = w2_c;
                        jb.w2_sc = w2_s;
                        jobs.push_back(jb);
                    }
                }
                std::memset(h_cold_out_pin, 0, B * HIDDEN_SIZE * 4u);
                if (!jobs.empty()) {
                    const auto t_c0 = std::chrono::steady_clock::now();
                    SilqingSecdedStats st{};
                    const int cold_rc = silqing_avx512_run_cold_batch(
                        h_x_pin, static_cast<int>(B), static_cast<int>(jobs.size()), jobs.data(), h_cold_out_pin, &st);
                    if (!check_cold_batch_safe(cold_rc, st)) {
                        std::memset(h_cold_out_pin, 0, B * HIDDEN_SIZE * 4u);
                        return false;
                    }
                    const double dt_c = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
                    if (bd) {
                        bd->cold_cpu_ms += dt_c * 1.0e3;
                        bd->cold_layers += 1ULL;
                        bd->cold_jobs += jobs.size();
                    }
                    double dt_stall = 0.0;
                    if ((n_b1 + n_b2 + n_b3 + n_pref_gc) == 0u) {
                        dt_stall = dt_c;
                    } else if (cudaEventQuery(ev_moe_done_) == cudaSuccess) {
                        float gpu_ms = 0.0f;
                        cudaEventElapsedTime(&gpu_ms, ev_route_, ev_moe_done_);
                        dt_stall = std::max(0.0, dt_c - double(gpu_ms) * 1.0e-3);
                    }
                    p223a_stall_s_ += dt_stall;
                    p223a_serial_s_ += dt_c;
                }
                cudaMemcpyAsync(d_cold_y, h_cold_out_pin, B * HIDDEN_SIZE * 4u, cudaMemcpyHostToDevice, stream_main_);
                inkling2_vec_accum_sm86<<<(B * HIDDEN_SIZE + 255u) / 256u, 256, 0, stream_main_>>>(
                    d_mlp_out, d_cold_y, 1.0f, B * HIDDEN_SIZE, 0u);
            }
            for (uint32_t pos_gc = 0u; pos_gc < n_unpref_gc; pos_gc += unpref_chunk_cap) {
                const uint32_t len = std::min(unpref_chunk_cap, n_unpref_gc - pos_gc);
                if (pos_gc > 0u) {
                    cudaEventRecord(ev_moe_done_, stream_main_);
                    cudaStreamWaitEvent(stream_dma_, ev_moe_done_, 0);
                    for (uint32_t ci = 0u; ci < len; ++ci) {
                        const uint32_t eid = unpref_gc_eids[pos_gc + ci];
                        cudaMemcpyAsync(d_unpref_pool + static_cast<uint64_t>(ci) * slot_stride,
                                        h_cold_experts_ + host_exp_off_[l][eid],
                                        host_exp_sz_[l][eid], cudaMemcpyHostToDevice, stream_dma_);
                    }
                    cudaEventRecord(ev_dma_, stream_dma_);
                    dma_pending_ = true;
                }
                if (dma_pending_) {
                    const bool ready = (cudaEventQuery(ev_dma_) == cudaSuccess);
                    cudaStreamWaitEvent(stream_main_, ev_dma_, 0);
                    dma_pending_ = false;
                    if (!ready) p223a_stall_s_ += 1.0e-4 * double(len);
                    if (bd && !ready) bd->cold_pcie_ms += 0.10 * double(len);
                }
                p223a_serial_s_ += 1.6e-4 * double(len);
                if (bd) bd->gcold_unpref += len;
                uint32_t max_c = 1u;
                for (uint32_t ci = 0u; ci < len; ++ci) {
                    const uint32_t c = static_cast<uint32_t>(cnt[unpref_gc_eids[pos_gc + ci]]);
                    if (c > max_c) max_c = c;
                }
                const uint32_t c_slot = next_gc_slot();
                const uint32_t cap = (max_c <= 8u) ? 8u : 16u;
                run_bucket_dispatch(&unpref_gc_eids[pos_gc], len, max_c, c_slot, cap, d_unpref_pool);
            }
            cudaEventRecord(ev_moe_done_, stream_main_);
            moe_ev_pending_ = true;
            if (hot_uses_pref) {
                cudaEventRecord(ev_bank_main_[l & 1u], stream_main_);
                bank_main_pending_[l & 1u] = true;
            }
            for (uint32_t eid = 0u; eid < N_EXPERTS; ++eid) {
                if (cnt[eid] > 0u) update_hyst2_slot(l, eid, cnt[eid]);
            }
            for (uint32_t b = 0u; b < B; ++b) prev_active_valid_[l][b] = true;
        }
        return true;
    }

    bool loaded_ = false;
    uint32_t max_b_ = 16u;
    uint32_t kv_slots_total_ = 384u;
    uint32_t kv_slots_per_b_ = 24u;
    uint32_t max_k_kv_ = 5u;
    uint32_t kv_num_pass_layers_ = 72u;
    KVMode kv_mode_ = KVMode::FP32_EXACT;
    uint64_t kv_alloc_bytes_ = 0ULL;
    size_t conv_alloc_bytes_ = 0u;
    uint64_t kv_layer_byte_off_[72]{};
    uint32_t kv_layer_slots_per_b_[72]{};
    uint32_t cur_pos_ = 0u;
    uint64_t vram_used_bytes_ = 0ULL;
    uint64_t p4_vram_budget_ = 0ULL;
    uint32_t hot_slots_active_ = 0u;
    float beta_min_ = 0.55f;
    float beta_p3_ = 1.0f;
    float alpha_p3_ = 0.0f;
    bool dma_pending_ = false;

    // Stage-2 + V2 Contractive Riccati-Cayley, LoopCD-Hidden, & Adaptive Halting Config
    uint32_t riccati_mode_ = 0u; // 0=RAW_LOOP, 1=RICCATI_S2, 2=LEGACY_EULER
    bool riccati_s2_enabled_ = false;
    float eta_p3_ = 0.45f;
    float eta_p4_ = 0.45f;
    float riccati_alpha_ = 0.0f;
    float riccati_rho_guard_ = 0.618f;
    float riccati_beta_keep_p4_ = 0.50f;
    float riccati_rho_total_p4_ = 0.54f;
    uint32_t riccati_rank_keep_ = 0u;
    float loopcd_omega_k1_ = 0.0f;
    float loopcd_omega_k2_ = 0.0f;
    float loopcd_omega_k3_ = 0.0f;
    float loopcd_omega_k4_ = 0.0f;
    float loopcd_outlier_thresh_ = 8.0f;
    bool adaptive_gate_enabled_ = false;
    float adaptive_tau_ent_ = 0.85f;
    float adaptive_tau_res_ = 0.12f;
    float adaptive_tau_res_k1_ = 0.08f;
    float adaptive_tau_cos_k1_ = 0.96f;
    uint32_t adaptive_k_min_ = 1u;
    uint32_t adaptive_k_max_ = 5u;
    uint32_t p223a_top_m_ = 24u;
    uint32_t max_batch_bypass_ = 6u;

    SilqiHeader hdr_{};
    std::array<SilqiLayerDesc, NUM_LAYERS> layers_{};
    std::vector<SilqiLinearDesc> linears_{};
    std::vector<SilqiExpertSlotDesc> experts_{};
    SilqiAuxDirectory aux_{};
    std::array<LayerDeviceView, NUM_LAYERS> lview_{};
    LinearDeviceView lm_view_{};

    uint8_t* d_p0_ = nullptr;
    uint8_t* d_p1_ = nullptr;
    uint8_t* d_p1b_ = nullptr;
    uint8_t* d_p2_ = nullptr;
    uint8_t* d_p3_ = nullptr;
    uint8_t* d_p4_hot_ = nullptr;
    float* d_kv_cache_ = nullptr;
    uint8_t* d_kv_quant_ = nullptr;
    float* d_kv_cal_k_ = nullptr;
    float* d_kv_cal_v_ = nullptr;
    bool cal_capture_enabled_ = false;
    float* cal_k_host_dst_ = nullptr;
    float* cal_v_host_dst_ = nullptr;
    uint32_t cal_sample_cap_ = 0u;
    uint32_t cal_sample_cnt_ = 0u;
    float* d_conv_rings_ = nullptr;
    uint8_t* d_p7_ = nullptr;
    HoloSphereRazorCanary64* d_canary_ = nullptr;
    uint32_t* d_hot_masks_ = nullptr;
    uint8_t* d_aux_work_ = nullptr;
    uint8_t* d_s2_work_ = nullptr;
    float* d_q_keep_col64_ = nullptr;
    uint32_t* d_seq_pos_ = nullptr;

    uint8_t* h_dma_stage_ = nullptr;
    uint8_t* h_embed_pin_ = nullptr;
    uint8_t* h_cold_experts_ = nullptr;

    cudaStream_t stream_main_ = nullptr;
    cudaStream_t stream_dma_ = nullptr;
    cudaStream_t stream_d2h_ = nullptr;
    cudaEvent_t ev_dma_ = nullptr;
    cudaEvent_t ev_route_ = nullptr;
    cudaEvent_t ev_route_dma_ = nullptr;
    cudaEvent_t ev_moe_done_ = nullptr;

    uint64_t host_exp_off_[NUM_LAYERS][N_EXPERTS]{};
    uint64_t host_exp_sz_[NUM_LAYERS][N_EXPERTS]{};
    bool is_hot_[NUM_LAYERS][N_EXPERTS]{};
    int32_t eid_to_slot_[NUM_LAYERS][N_EXPERTS]{};
    uint16_t hot_slot_eid_[NUM_LAYERS][N_EXPERTS]{};
    uint64_t hot_slot_vram_off_[NUM_LAYERS][N_EXPERTS]{};
    uint32_t hot_cap_[NUM_LAYERS]{};
    uint32_t hyst_ontime_[NUM_LAYERS][N_EXPERTS]{};
    double hyst_scores_[NUM_LAYERS][N_EXPERTS]{};
    double crf_scores_[NUM_LAYERS][N_EXPERTS]{};
    uint32_t last_hit_step_[NUM_LAYERS][N_EXPERTS]{};
    uint64_t cpu_share_ghost_[NUM_LAYERS][2]{};
    uint32_t hyst_hits_exp_[NUM_LAYERS][N_EXPERTS]{};
    uint32_t hyst_unvisited_[NUM_LAYERS][N_EXPERTS]{};
    double ball_mass_[NUM_LAYERS][16]{};
    uint32_t hyst_step_seq_[NUM_LAYERS]{};
    uint8_t lru_prev_[NUM_LAYERS][N_EXPERTS]{};
    uint8_t lru_next_[NUM_LAYERS][N_EXPERTS]{};
    bool lru_in_[NUM_LAYERS][N_EXPERTS]{};
    uint8_t lru_head_[NUM_LAYERS]{};
    uint8_t lru_tail_[NUM_LAYERS]{};
    uint32_t lru_sz_[NUM_LAYERS]{};
    uint8_t flru_prev_[NUM_LAYERS][N_EXPERTS]{};
    uint8_t flru_next_[NUM_LAYERS][N_EXPERTS]{};
    bool flru_in_[NUM_LAYERS][N_EXPERTS]{};
    uint8_t flru_head_[NUM_LAYERS]{};
    uint8_t flru_tail_[NUM_LAYERS]{};
    uint32_t flru_sz_[NUM_LAYERS]{};
    bool collapse_kv_1pass_ = false;
    bool iris_enabled_ = false;
    uint32_t iris_expected_crc_ = 0u;
    uint64_t cpu_secded_sec_ = 0ULL;
    uint64_t cpu_secded_ded_ = 0ULL;
    bool moe_ev_pending_ = false;
    uint32_t dma_ring_idx_ = 0u;
    int32_t cur_prefetch_l_ = -1;
    uint32_t cur_prefetch_cnt_ = 0u;
    uint16_t cur_prefetch_eids_[24]{};
    uint32_t prev_active_bm_[NUM_LAYERS][16][4]{};
    bool prev_active_valid_[NUM_LAYERS][16]{};
    bool pred_d2h_pending_ = false;
    uint32_t pred_target_l_ = 0u;
    cudaEvent_t ev_pred_dma_ = nullptr;
    cudaEvent_t ev_bank_main_[2]{};
    bool bank_main_pending_[2]{};
    bool cold_registered_ = false;

    cudaGraphExec_t graph_attn_rtr_[72]{};
    cudaGraphExec_t graph_post_mlp_[72]{};
    cudaGraphExec_t graph_post_l19_exit_ = nullptr;
    cudaGraphExec_t graph_moe_hot_[2]{};
    uint32_t graph_nblocks_[72]{};
    uint32_t graph_split_cnt_[72]{};
    float graph_msg_beta_[72]{};
    uint32_t graph_post_nl_[72]{};
    bool graph_valid_[72]{};
    bool graph_post_valid_[72]{};
    bool graph_post_l19_exit_valid_ = false;
    bool graph_moe_valid_[2]{};
    bool b1_gpu_cold_prefetch_ = true;

    uint64_t hyst_hits_ = 0ULL;
    uint64_t hyst_misses_ = 0ULL;
    uint64_t hyst_swaps_ = 0ULL;
    uint64_t lru_swaps_ = 0ULL;
    uint64_t lru_filtered_swaps_ = 0ULL;
    uint64_t kirchhoff_ = 0ULL;
    uint64_t p223a_hits_ = 0ULL;
    uint64_t p223a_total_ = 0ULL;
    double p223a_stall_s_ = 0.0;
    double p223a_serial_s_ = 0.0;
    uint64_t dyn_vram_delta_bytes_ = 0ULL;
    uint64_t init_vram_free_ = 0ULL;

public:
    void set_b1_gpu_cold_prefetch(bool en) {
        b1_gpu_cold_prefetch_ = en;
    }

    double measure_d2d_gbps() {
        if (!loaded_ || !d_p7_) return 0.0;
        const size_t copy_bytes = 16ULL << 20;
        uint8_t* src = d_p7_;
        uint8_t* dst = d_p7_ + copy_bytes;
        cudaEvent_t e0{}, e1{};
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToDevice, stream_main_);
        cudaStreamSynchronize(stream_main_);
        cudaEventRecord(e0, stream_main_);
        const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToDevice, stream_main_);
        }
        cudaEventRecord(e1, stream_main_);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        if (ms <= 0.0f) return 0.0;
        return (2.0 * double(copy_bytes) * double(iters)) / (double(ms) * 1.0e6);
    }

    void precapture_b1_graphs(uint32_t max_k = MAX_LOOP_PASSES) {
        if (!loaded_ || !ev_pred_dma_) return;
        const uint32_t dummy_tok = 0u;
        const uint32_t k = std::max(1u, std::min(max_k, MAX_LOOP_PASSES));
        step(&dummy_tok, 1u, 0u, k, 0.0f, nullptr, nullptr, nullptr, false, nullptr, true, true);
        if (k > 1u && !graph_post_l19_exit_valid_) {
            step(&dummy_tok, 1u, 0u, 1u, 0.0f, nullptr, nullptr, nullptr, false, nullptr, true, true);
        }
        cudaDeviceSynchronize();
        reset_kv_cache();
        reset_stats();
    }

    int test_runtime_ded_iris(uint32_t mode) {
        if (!loaded_ || !d_p0_ || !d_p2_ || !h_cold_experts_) return -1;
        const uint32_t tok = 100u;
        std::vector<float> logits(UNPADDED_VOCAB_SIZE, 1.0f);
        auto check_all_zero = [&]() -> bool {
            for (float v : logits) {
                if (v != 0.0f) return false;
            }
            return true;
        };
        if (mode == 1u) {
            // Runtime GPU SECDED DED trap via 2-bit flip on nibble bit-0 plane in L0 packed attention weight
            uint64_t orig_w = 0ULL;
            if (cudaMemcpy(&orig_w, d_p0_, sizeof(orig_w), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
            const uint64_t bad_w = orig_w ^ ((1ULL << 12) | (1ULL << 20));
            if (cudaMemcpy(d_p0_, &bad_w, sizeof(bad_w), cudaMemcpyHostToDevice) != cudaSuccess) return -2;
            reset_kv_cache();
            reset_stats();
            const bool ok = step(&tok, 1u, 0u, 1u, 0.0f, logits.data(), nullptr, nullptr);
            const auto st = get_stats();
            (void)cudaMemcpy(d_p0_, &orig_w, sizeof(orig_w), cudaMemcpyHostToDevice);
            reset_kv_cache();
            reset_stats();
            return (!ok && st.secded_ded > 0ULL && check_all_zero()) ? 0 : -3;
        }
        if (mode == 2u) {
            // Runtime IRIS CRC mismatch trap via word tamper in pinned d_p2_ canary region
            uint32_t orig_u = 0u;
            if (cudaMemcpy(&orig_u, d_p2_, sizeof(orig_u), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
            const uint32_t bad_u = orig_u ^ 0xDEADBEEFu;
            if (cudaMemcpy(d_p2_, &bad_u, sizeof(bad_u), cudaMemcpyHostToDevice) != cudaSuccess) return -2;
            reset_kv_cache();
            reset_stats();
            const bool ok = step(&tok, 1u, 0u, 1u, 0.0f, logits.data(), nullptr, nullptr);
            HoloSphereRazorCanary64 h_can{};
            (void)cudaMemcpy(&h_can, d_canary_, sizeof(h_can), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(d_p2_, &orig_u, sizeof(orig_u), cudaMemcpyHostToDevice);
            reset_kv_cache();
            reset_stats();
            return (!ok && h_can.iris_mismatch_count_u32 > 0u && h_can.poisoned_u32 > 0u && check_all_zero()) ? 0 : -4;
        }
        if (mode == 3u) {
            // Runtime AVX-512 cold-batch DED propagation across cold expert slots inside step()
            struct SavedByte { size_t off; uint8_t val; };
            std::vector<SavedByte> saved;
            saved.reserve(TOTAL_EXPERTS);
            for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
                for (uint32_t e = 0u; e < N_EXPERTS; ++e) {
                    if (!is_hot_[l][e] && host_exp_sz_[l][e] > 4u) {
                        const size_t off = static_cast<size_t>(host_exp_off_[l][e] + 2u);
                        saved.push_back({off, h_cold_experts_[off]});
                        h_cold_experts_[off] ^= 0x09u;
                    }
                }
            }
            reset_kv_cache();
            reset_stats();
            const bool ok = step(&tok, 1u, 0u, LOOP_PASSES_BASE, 0.0f, logits.data(), nullptr, nullptr, false, nullptr, true);
            const auto st = get_stats();
            for (const auto& sb : saved) h_cold_experts_[sb.off] = sb.val;
            // Verify check_cold_batch_safe itself fails closed on both nonzero rc and ded_trapped > 0
            SilqingSecdedStats s_ded{0u, 1u, 0};
            const bool guard_bad_rc = check_cold_batch_safe(-1, SilqingSecdedStats{});
            const bool guard_ded = check_cold_batch_safe(0, s_ded);
            reset_kv_cache();
            reset_stats();
            return (!ok && st.secded_ded > 0ULL && check_all_zero() && !guard_bad_rc && !guard_ded) ? 0 : -5;
        }
        return -1;
    }
};

} // namespace silqing

// ----------------------------------------------------------------------------
// C ABI Exports for verify_s232_silqing_v2.py (--torch-selftest & --run-live-gpu)
// ----------------------------------------------------------------------------
#ifdef SILQING_SHARED_LIB
#define SILQ_ABI_FN __attribute__((visibility("default"), used))
#else
#define SILQ_ABI_FN inline
#endif

extern "C" {

SILQ_ABI_FN int silqing_build_slqi_headers(
    uint32_t variant_u32,
    uint32_t t_max,
    uint32_t bos_token_id,
    uint32_t bos_fail_closed,
    void* out_hdr_128,
    void* out_layers_24x128,
    void* out_linears_145x32,
    void* out_experts_3072x32,
    void* out_aux_dir
) {
    silqing::SilqiHeader hdr{};
    std::array<silqing::SilqiLayerDesc, silqing::NUM_LAYERS> layers{};
    std::vector<silqing::SilqiLinearDesc> linears;
    std::vector<silqing::SilqiExpertSlotDesc> experts;
    const auto v = static_cast<silqing::WireVariant>(variant_u32);
    const auto err = silqing::build_silqi_descriptor_table(
        v, t_max, true, hdr, layers, linears, experts, bos_token_id, bos_fail_closed != 0u);
    if (err != silqing::ValidationError::OK) return static_cast<int>(err);
    const auto aux = silqing::compute_aux_directory(hdr, layers);
    if (out_hdr_128) std::memcpy(out_hdr_128, &hdr, sizeof(hdr));
    if (out_layers_24x128) std::memcpy(out_layers_24x128, layers.data(), sizeof(layers));
    if (out_linears_145x32 && linears.size() == 145u) {
        std::memcpy(out_linears_145x32, linears.data(), 145u * sizeof(silqing::SilqiLinearDesc));
    }
    if (out_experts_3072x32 && experts.size() == silqing::TOTAL_EXPERTS) {
        std::memcpy(out_experts_3072x32, experts.data(), silqing::TOTAL_EXPERTS * sizeof(silqing::SilqiExpertSlotDesc));
    }
    if (out_aux_dir) std::memcpy(out_aux_dir, &aux, sizeof(aux));
    return 0;
}

SILQ_ABI_FN int silqing_pack_45bpw_gpu(const float* h_w_f32, uint64_t* h_out_u64, uint16_t* h_out_sc,
                                       uint32_t out_dim, uint32_t in_dim) {
    float* d_w = nullptr; uint64_t* d_u = nullptr; uint16_t* d_s = nullptr;
    const size_t w_sz = static_cast<size_t>(out_dim) * in_dim * 4ULL;
    const size_t n_grp32 = static_cast<size_t>(out_dim) * (in_dim >> 5);
    if (cudaMalloc(&d_w, w_sz) != cudaSuccess ||
        cudaMalloc(&d_u, n_grp32 * 16ULL) != cudaSuccess ||
        cudaMalloc(&d_s, n_grp32 * 2ULL) != cudaSuccess) {
        if (d_w) cudaFree(d_w); if (d_u) cudaFree(d_u); if (d_s) cudaFree(d_s);
        return -1;
    }
    cudaMemcpy(d_w, h_w_f32, w_sz, cudaMemcpyHostToDevice);
    silqing::pack_formb_45bpw_g32_sm86<<<static_cast<uint32_t>((n_grp32 + 3ULL) / 4ULL), 128>>>(d_w, d_u, d_s, out_dim, in_dim);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_out_u64, d_u, n_grp32 * 16ULL, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_sc, d_s, n_grp32 * 2ULL, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_u); cudaFree(d_s);
    return (err == cudaSuccess) ? 0 : -2;
}

SILQ_ABI_FN int silqing_pack_3125bpw_gpu(const float* h_w_f32, uint8_t* h_out_planes, uint16_t* h_out_sc,
                                         uint32_t out_dim, uint32_t in_dim) {
    float* d_w = nullptr; uint8_t* d_p = nullptr; uint16_t* d_s = nullptr;
    const size_t w_sz = static_cast<size_t>(out_dim) * in_dim * 4ULL;
    const size_t n_grp128 = static_cast<size_t>(out_dim) * (in_dim >> 7);
    if (cudaMalloc(&d_w, w_sz) != cudaSuccess ||
        cudaMalloc(&d_p, n_grp128 * 48ULL) != cudaSuccess ||
        cudaMalloc(&d_s, n_grp128 * 2ULL) != cudaSuccess) {
        if (d_w) cudaFree(d_w); if (d_p) cudaFree(d_p); if (d_s) cudaFree(d_s);
        return -1;
    }
    cudaMemcpy(d_w, h_w_f32, w_sz, cudaMemcpyHostToDevice);
    silqing::pack_formb_3125bpw_g128_sm86<<<static_cast<uint32_t>(n_grp128), 128>>>(d_w, d_p, d_s, out_dim, in_dim);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_out_planes, d_p, n_grp128 * 48ULL, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_sc, d_s, n_grp128 * 2ULL, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_p); cudaFree(d_s);
    return (err == cudaSuccess) ? 0 : -2;
}

SILQ_ABI_FN void* silqing_engine_create(const char* slqi_path, uint32_t max_b, uint32_t kv_slots) {
    auto* eng = new silqing::SilqingEngine();
    if (!eng->load_slqi(slqi_path ? slqi_path : "", max_b, kv_slots, silqing::KVMode::FP32_EXACT, 5u, false)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

SILQ_ABI_FN void* silqing_engine_create_v2(
    const char* slqi_path,
    uint32_t max_b,
    uint32_t t_max_per_b,
    uint32_t kv_mode,
    uint32_t max_k_kv
) {
    if (kv_mode > 2u) return nullptr;
    auto* eng = new silqing::SilqingEngine();
    if (!eng->load_slqi(slqi_path ? slqi_path : "", max_b, t_max_per_b,
                        static_cast<silqing::KVMode>(kv_mode), max_k_kv, true)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

SILQ_ABI_FN int silqing_engine_set_kv_centroids(void* handle, const float* k_cent8, const float* v_cent8) {
    if (!handle || !k_cent8 || !v_cent8) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_kv_centroids(k_cent8, v_cent8) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_get_kv_info(
    void* handle,
    uint32_t* out_kv_mode,
    uint32_t* out_slots_per_b,
    uint64_t* out_kv_alloc_bytes,
    uint64_t* out_vram_used_bytes,
    uint32_t* out_hot_slots_active
) {
    if (!handle) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    const auto st = eng->get_stats();
    if (out_kv_mode) *out_kv_mode = static_cast<uint32_t>(eng->kv_mode());
    if (out_slots_per_b) *out_slots_per_b = eng->kv_slots_per_b();
    if (out_kv_alloc_bytes) *out_kv_alloc_bytes = eng->kv_alloc_bytes();
    if (out_vram_used_bytes) *out_vram_used_bytes = st.vram_used_bytes;
    if (out_hot_slots_active) *out_hot_slots_active = st.hot_slots_active;
    return 0;
}

SILQ_ABI_FN int silqing_engine_collect_kv_cal_b1(
    void* handle,
    const uint32_t* tokens,
    uint32_t n_toks,
    uint32_t k_passes,
    float* out_k_vecs,
    float* out_v_vecs,
    uint32_t max_vecs,
    uint32_t* out_n_collected
) {
    if (!handle || !tokens || n_toks == 0u || !out_k_vecs || !out_v_vecs || max_vecs == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    if (eng->kv_mode() == silqing::KVMode::FP32_EXACT) return -2;
    eng->reset_kv_cache();
    if (!eng->begin_cal_capture(out_k_vecs, out_v_vecs, max_vecs)) return -3;
    bool ok = true;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        if (!eng->step(&tokens[t], 1u, t, k_passes, 0.0f, nullptr, nullptr, nullptr)) {
            ok = false;
            break;
        }
    }
    const uint32_t n_col = eng->end_cal_capture();
    if (out_n_collected) *out_n_collected = n_col;
    return ok ? 0 : -4;
}

SILQ_ABI_FN int silqing_engine_eval_sequences_nll_batch(
    void* handle,
    const uint32_t* tokens_bxn,
    uint32_t B,
    uint32_t n_toks,
    uint32_t k_passes,
    double* out_sum_nll,
    uint64_t* out_n_scored,
    double* out_per_seq_nll
) {
    if (!handle || !tokens_bxn || B == 0u || B > silqing::BATCH_ENVELOPE_MAX || n_toks < 2u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->reset_kv_cache();
    const size_t V = silqing::UNPADDED_VOCAB_SIZE;
    std::vector<float> logits(static_cast<size_t>(B) * V, 0.0f);
    std::vector<uint32_t> tok_b(B, 0u);
    std::vector<double> seq_sum(B, 0.0);
    double tot_nll = 0.0;
    uint64_t tot_scored = 0ULL;
    for (uint32_t t = 0u; t + 1u < n_toks; ++t) {
        for (uint32_t b = 0u; b < B; ++b) tok_b[b] = tokens_bxn[static_cast<size_t>(b) * n_toks + t];
        if (!eng->step(tok_b.data(), B, t, k_passes, 0.0f, logits.data(), nullptr, nullptr)) return -2;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t tgt = tokens_bxn[static_cast<size_t>(b) * n_toks + (t + 1u)];
            if (tgt >= V) return -3;
            const float* row = logits.data() + static_cast<size_t>(b) * V;
            float mx = row[0];
            for (size_t v = 1u; v < V; ++v) if (row[v] > mx) mx = row[v];
            double sum_exp = 0.0;
            for (size_t v = 0u; v < V; ++v) sum_exp += std::exp(static_cast<double>(row[v] - mx));
            const double lse = static_cast<double>(mx) + std::log(sum_exp);
            const double nll = lse - static_cast<double>(row[tgt]);
            seq_sum[b] += nll;
            tot_nll += nll;
            ++tot_scored;
        }
    }
    if (out_sum_nll) *out_sum_nll = tot_nll;
    if (out_n_scored) *out_n_scored = tot_scored;
    if (out_per_seq_nll) {
        const double denom = static_cast<double>(n_toks - 1u);
        for (uint32_t b = 0u; b < B; ++b) out_per_seq_nll[b] = seq_sum[b] / denom;
    }
    return 0;
}

SILQ_ABI_FN int silqing_engine_generate_greedy_batch(
    void* handle,
    const uint32_t* prompt_bxp,
    uint32_t B,
    uint32_t n_prompt,
    uint32_t max_new_tokens,
    uint32_t k_passes,
    uint32_t* out_gen_bxm
) {
    if (!handle || !prompt_bxp || !out_gen_bxm || B == 0u || B > silqing::BATCH_ENVELOPE_MAX ||
        n_prompt == 0u || max_new_tokens == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->reset_kv_cache();
    const size_t V = silqing::UNPADDED_VOCAB_SIZE;
    std::vector<float> logits(static_cast<size_t>(B) * V, 0.0f);
    std::vector<uint32_t> tok_b(B, 0u);
    for (uint32_t t = 0u; t < n_prompt; ++t) {
        for (uint32_t b = 0u; b < B; ++b) tok_b[b] = prompt_bxp[static_cast<size_t>(b) * n_prompt + t];
        float* lptr = (t + 1u == n_prompt) ? logits.data() : nullptr;
        if (!eng->step(tok_b.data(), B, t, k_passes, 0.0f, lptr, nullptr, nullptr)) return -2;
    }
    for (uint32_t g = 0u; g < max_new_tokens; ++g) {
        for (uint32_t b = 0u; b < B; ++b) {
            const float* row = logits.data() + static_cast<size_t>(b) * V;
            uint32_t best_id = 0u;
            float best_val = row[0];
            for (size_t v = 1u; v < V; ++v) {
                if (row[v] > best_val) { best_val = row[v]; best_id = static_cast<uint32_t>(v); }
            }
            out_gen_bxm[static_cast<size_t>(b) * max_new_tokens + g] = best_id;
            tok_b[b] = best_id;
        }
        if (g + 1u < max_new_tokens) {
            if (!eng->step(tok_b.data(), B, n_prompt + g, k_passes, 0.0f, logits.data(), nullptr, nullptr)) return -3;
        }
    }
    return 0;
}

SILQ_ABI_FN int silqing_engine_score_choices_prefix_b1(
    void* handle,
    const uint32_t* prompt_toks,
    uint32_t n_prompt,
    const uint32_t* choice_toks_flat,
    const uint32_t* choice_offsets,
    uint32_t n_choices,
    uint32_t k_passes,
    double* out_choice_sum_nll
) {
    if (!handle || !prompt_toks || n_prompt == 0u || !choice_toks_flat || !choice_offsets ||
        n_choices == 0u || !out_choice_sum_nll) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->reset_kv_cache();
    const size_t V = silqing::UNPADDED_VOCAB_SIZE;
    std::vector<float> prompt_logits(V, 0.0f);
    std::vector<float> step_logits(V, 0.0f);
    for (uint32_t t = 0u; t < n_prompt; ++t) {
        float* lptr = (t + 1u == n_prompt) ? prompt_logits.data() : nullptr;
        if (!eng->step(&prompt_toks[t], 1u, t, k_passes, 0.0f, lptr, nullptr, nullptr)) return -2;
    }
    std::vector<uint8_t> conv_snap;
    if (!eng->snapshot_conv_rings_to_host(conv_snap)) return -3;

    auto token_nll = [&](const float* row, uint32_t tgt) -> double {
        float mx = row[0];
        for (size_t v = 1u; v < V; ++v) if (row[v] > mx) mx = row[v];
        double sum_exp = 0.0;
        for (size_t v = 0u; v < V; ++v) sum_exp += std::exp(static_cast<double>(row[v] - mx));
        return (static_cast<double>(mx) + std::log(sum_exp)) - static_cast<double>(row[tgt]);
    };

    for (uint32_t c = 0u; c < n_choices; ++c) {
        const uint32_t s_off = choice_offsets[c];
        const uint32_t e_off = choice_offsets[c + 1u];
        if (e_off <= s_off) { out_choice_sum_nll[c] = 1.0e9; continue; }
        if (!eng->restore_conv_rings_from_host(conv_snap)) return -4;
        const uint32_t tok0 = choice_toks_flat[s_off];
        if (tok0 >= V) return -5;
        double sum_nll = token_nll(prompt_logits.data(), tok0);
        const uint32_t clen = e_off - s_off;
        for (uint32_t j = 0u; j + 1u < clen; ++j) {
            const uint32_t cur_tok = choice_toks_flat[s_off + j];
            const uint32_t nxt_tok = choice_toks_flat[s_off + j + 1u];
            if (nxt_tok >= V) return -5;
            if (!eng->step(&cur_tok, 1u, n_prompt + j, k_passes, 0.0f, step_logits.data(), nullptr, nullptr)) return -6;
            sum_nll += token_nll(step_logits.data(), nxt_tok);
        }
        out_choice_sum_nll[c] = sum_nll;
    }
    return 0;
}

SILQ_ABI_FN void silqing_engine_destroy(void* handle) {
    if (handle) delete reinterpret_cast<silqing::SilqingEngine*>(handle);
}

SILQ_ABI_FN void silqing_engine_reset_kv(void* handle) {
    if (handle) reinterpret_cast<silqing::SilqingEngine*>(handle)->reset_kv_cache();
}

SILQ_ABI_FN void silqing_engine_reset_stats(void* handle) {
    if (handle) reinterpret_cast<silqing::SilqingEngine*>(handle)->reset_stats();
}

SILQ_ABI_FN int silqing_engine_set_loop_tensor(void* handle, uint32_t loop_l_idx, uint32_t kind, uint32_t msg_slot,
                                               const uint16_t* data_bf16, uint64_t n_u16) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_loop_tensor_bf16(
        loop_l_idx, kind, msg_slot, data_bf16, static_cast<size_t>(n_u16)) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_cayley(void* handle, uint32_t loop_l_idx, const float* u8, const float* v8,
                                          const float* inv64, float alpha, float gamma_damp, float beta_min) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_cayley_params(
        loop_l_idx, u8, v8, inv64, alpha, gamma_damp, beta_min) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_loop_relax(void* handle, float beta_p3, float alpha_p3) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_loop_relax_p3(beta_p3, alpha_p3) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_p223a(void* handle, uint32_t layer_idx, const uint16_t* w1_bf16, const uint16_t* w2_bf16) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_p223a_predictor(layer_idx, w1_bf16, w2_bf16) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_riccati_s2(
    void* handle, uint32_t enable, float eta_p3, float eta_p4, float alpha_cay, float rho_guard,
    const float* q_keep_col64_f32, uint32_t rank_keep
) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_riccati_s2(
        enable != 0u, eta_p3, eta_p4, alpha_cay, rho_guard, q_keep_col64_f32, rank_keep) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_riccati_v2(
    void* handle, uint32_t mode, float eta_p3, float eta_p4, float alpha_cay, float rho_guard,
    float beta_keep_p4, float rho_total_p4, const float* q_keep_col64_f32, uint32_t rank_keep
) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_riccati_v2(
        mode, eta_p3, eta_p4, alpha_cay, rho_guard, beta_keep_p4, rho_total_p4, q_keep_col64_f32, rank_keep) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_loopcd_v2(
    void* handle, float omega_k1, float omega_k2, float omega_k3, float omega_k4, float outlier_rms_thresh
) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_loopcd_v2(
        omega_k1, omega_k2, omega_k3, omega_k4, outlier_rms_thresh) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_adaptive_gate(
    void* handle, uint32_t enable, uint32_t k_min, uint32_t k_max, float tau_res, float tau_ent
) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_adaptive_gate(
        enable != 0u, k_min, k_max, tau_res, tau_ent) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_set_adaptive_v2(
    void* handle, uint32_t enable, uint32_t k_min, uint32_t k_max,
    float tau_res_k1, float tau_res_k2, float tau_cos_k1, float tau_cos_k2, float outlier_rms_thresh
) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->set_adaptive_v2(
        enable != 0u, k_min, k_max, tau_res_k1, tau_res_k2, tau_cos_k1, tau_cos_k2, outlier_rms_thresh) ? 0 : -1;
}

SILQ_ABI_FN int silqing_engine_probe_step_metrics_b1(
    void* handle,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t k_passes,
    float* out_orbits_f32,     // [n_tokens, k_passes, 2304] optional
    float* out_gate_probes8    // [n_tokens, 8]
) {
    if (!handle || !tokens || n_tokens == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->reset_kv_cache();
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        float* optr = out_orbits_f32 ? (out_orbits_f32 + static_cast<size_t>(t) * k_passes * silqing::HIDDEN_SIZE) : nullptr;
        float* gptr = out_gate_probes8 ? (out_gate_probes8 + static_cast<size_t>(t) * 8u) : nullptr;
        if (!eng->step(&tokens[t], 1u, t, k_passes, 0.0f, nullptr, optr, nullptr, false, nullptr, true, false, nullptr, gptr)) {
            return -2;
        }
    }
    return 0;
}

SILQ_ABI_FN int silqing_engine_set_p223a_topm(void* handle, uint32_t top_m) {
    if (!handle) return -1;
    reinterpret_cast<silqing::SilqingEngine*>(handle)->set_p223a_topm(top_m);
    return 0;
}

SILQ_ABI_FN int silqing_engine_set_b1_gpu_cold_prefetch(void* handle, uint32_t enable) {
    if (!handle) return -1;
    reinterpret_cast<silqing::SilqingEngine*>(handle)->set_b1_gpu_cold_prefetch(enable != 0u);
    return 0;
}

SILQ_ABI_FN int silqing_engine_measure_d2d_gbps(void* handle, double* out_gbps) {
    if (!handle || !out_gbps) return -1;
    *out_gbps = reinterpret_cast<silqing::SilqingEngine*>(handle)->measure_d2d_gbps();
    return 0;
}

// Forward an entire token sequence [n_tokens] (B=1) and optionally write last logits, per-token NLLs, & exit orbits
SILQ_ABI_FN int silqing_engine_test_runtime_ded_iris(void* handle, uint32_t mode) {
    if (!handle) return -1;
    return reinterpret_cast<silqing::SilqingEngine*>(handle)->test_runtime_ded_iris(mode);
}

SILQ_ABI_FN void silqing_engine_reset_hyst2(void* handle) {
    if (!handle) return;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->init_hyst2_tables();
    eng->reset_kv_cache();
    eng->reset_stats();
}

SILQ_ABI_FN void silqing_engine_set_collapse_kv_1pass(void* handle, uint32_t enable) {
    if (handle) reinterpret_cast<silqing::SilqingEngine*>(handle)->set_collapse_kv_1pass(enable != 0u);
}

SILQ_ABI_FN int silqing_engine_forward_tokens_b1(
    void* handle,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t k_passes,
    float tau_halt,
    float* out_last_logits_f32,   // optional [200058]
    float* out_token_nlls_f32,    // optional [n_tokens - 1]
    float* out_last_orbits_f32,   // optional [k_passes, 2304]
    uint32_t* out_k_used_arr      // optional [n_tokens]
) {
    if (!handle || !tokens || n_tokens == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->reset_kv_cache();
    std::vector<float> logits_buf(silqing::UNPADDED_VOCAB_SIZE);
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const bool need_logits = (out_token_nlls_f32 != nullptr && t + 1u < n_tokens) ||
                                 (out_last_logits_f32 != nullptr && t + 1u == n_tokens);
        float* lptr = need_logits ? logits_buf.data() : nullptr;
        float* optr = (out_last_orbits_f32 != nullptr && t + 1u == n_tokens) ? out_last_orbits_f32 : nullptr;
        uint32_t k_used = k_passes;
        if (!eng->step(&tokens[t], 1u, t, k_passes, tau_halt, lptr, optr, &k_used)) {
            if (out_last_logits_f32 != nullptr) {
                std::memset(out_last_logits_f32, 0, silqing::UNPADDED_VOCAB_SIZE * sizeof(float));
            }
            if (out_token_nlls_f32 != nullptr && n_tokens > 1u) {
                std::memset(out_token_nlls_f32, 0, static_cast<size_t>(n_tokens - 1u) * sizeof(float));
            }
            if (out_last_orbits_f32 != nullptr) {
                std::memset(out_last_orbits_f32, 0, static_cast<size_t>(k_passes) * silqing::HIDDEN_SIZE * sizeof(float));
            }
            if (out_k_used_arr != nullptr) {
                std::memset(out_k_used_arr, 0, static_cast<size_t>(n_tokens) * sizeof(uint32_t));
            }
            return -2;
        }
        if (out_k_used_arr) out_k_used_arr[t] = k_used;
        if (out_token_nlls_f32 != nullptr && t + 1u < n_tokens) {
            const uint32_t nxt = tokens[t + 1u];
            float mx = -1.0e30f;
            for (uint32_t v = 0u; v < silqing::UNPADDED_VOCAB_SIZE; ++v) mx = std::max(mx, logits_buf[v]);
            double esum = 0.0;
            for (uint32_t v = 0u; v < silqing::UNPADDED_VOCAB_SIZE; ++v) esum += std::exp(double(logits_buf[v] - mx));
            const double logz = double(mx) + std::log(esum);
            out_token_nlls_f32[t] = static_cast<float>(logz - double(logits_buf[nxt]));
        }
        if (out_last_logits_f32 != nullptr && t + 1u == n_tokens) {
            std::memcpy(out_last_logits_f32, logits_buf.data(), silqing::UNPADDED_VOCAB_SIZE * 4ULL);
        }
    }
    return 0;
}

SILQ_ABI_FN int silqing_engine_forward_tokens_batch(
    void* handle,
    const uint32_t* tokens_bxn,
    uint32_t B,
    uint32_t n_steps,
    uint32_t k_passes,
    float tau_halt,
    float* out_last_logits_f32
) {
    if (!handle || !tokens_bxn || B == 0u || B > silqing::BATCH_ENVELOPE_MAX || n_steps == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    if (static_cast<uint64_t>(B) * static_cast<uint64_t>(n_steps) > eng->kv_slots_total()) return -1;
    eng->reset_kv_cache();
    for (uint32_t t = 0u; t < n_steps; ++t) {
        float* lptr = (out_last_logits_f32 != nullptr && t + 1u == n_steps) ? out_last_logits_f32 : nullptr;
        if (!eng->step(&tokens_bxn[static_cast<size_t>(t) * B], B, t, k_passes, tau_halt, lptr, nullptr, nullptr)) {
            if (out_last_logits_f32 != nullptr) {
                std::memset(out_last_logits_f32, 0, static_cast<size_t>(B) * silqing::UNPADDED_VOCAB_SIZE * sizeof(float));
            }
            return -2;
        }
    }
    return 0;
}

SILQ_ABI_FN int silqing_engine_forward_step_batch(
    void* handle,
    const uint32_t* tokens_b,
    uint32_t B,
    uint32_t seq_pos,
    uint32_t k_passes,
    float tau_halt,
    float* out_logits_f32,
    double* out_p223c_diff
) {
    if (!handle || !tokens_b || B == 0u || B > silqing::BATCH_ENVELOPE_MAX) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    if (out_p223c_diff == nullptr) {
        return eng->step(tokens_b, B, seq_pos, k_passes, tau_halt, out_logits_f32, nullptr, nullptr) ? 0 : -2;
    }
    // Non-vacuous 1-pass collapse A/B comparison requires seq_pos == 0 so both paths start from identical zeroed KV/conv state.
    if (seq_pos != 0u) return -3;
    const size_t n_logits = static_cast<size_t>(B) * silqing::UNPADDED_VOCAB_SIZE;
    std::vector<float> logits_uncollapsed(n_logits, 0.0f);
    std::vector<float> logits_collapsed(n_logits, 0.0f);
    const bool prev_collapse = eng->collapse_kv_1pass();

    eng->set_collapse_kv_1pass(false);
    eng->init_hyst2_tables();
    eng->reset_kv_cache();
    eng->reset_stats();
    if (!eng->step(tokens_b, B, 0u, k_passes, tau_halt, logits_uncollapsed.data(), nullptr, nullptr)) {
        eng->set_collapse_kv_1pass(prev_collapse);
        return -2;
    }

    eng->set_collapse_kv_1pass(true);
    eng->init_hyst2_tables();
    eng->reset_kv_cache();
    eng->reset_stats();
    if (!eng->step(tokens_b, B, 0u, k_passes, tau_halt, logits_collapsed.data(), nullptr, nullptr)) {
        eng->set_collapse_kv_1pass(prev_collapse);
        return -2;
    }

    eng->set_collapse_kv_1pass(prev_collapse);
    double mx = 0.0;
    for (size_t i = 0u; i < n_logits; ++i) {
        if (!std::isfinite(logits_uncollapsed[i]) || !std::isfinite(logits_collapsed[i])) {
            *out_p223c_diff = std::numeric_limits<double>::infinity();
            return -4;
        }
        const double d = std::fabs(double(logits_collapsed[i]) - double(logits_uncollapsed[i]));
        if (d > mx) mx = d;
    }
    *out_p223c_diff = mx;
    if (out_logits_f32 != nullptr) {
        const auto& chosen = prev_collapse ? logits_collapsed : logits_uncollapsed;
        std::memcpy(out_logits_f32, chosen.data(), n_logits * sizeof(float));
    }
    return 0;
}

// Run live 100 Hz NVML + throughput + 1,000-step zero-alloc + HYST_2 + lookahead + 1-pass benchmark
SILQ_ABI_FN int silqing_engine_bench_nvml(
    void* handle,
    uint32_t B,
    uint32_t k_passes,
    float tau_halt,
    uint32_t n_warmup,
    uint32_t n_steps,
    const uint32_t* seed_tokens,
    uint32_t n_seed_tokens,
    char* json_out,
    uint32_t json_cap
) {
    if (!handle || !json_out || json_cap < 256u || B == 0u || B > 16u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->init_hyst2_tables();
    eng->reset_kv_cache();
    eng->reset_stats();

    std::vector<uint32_t> tok_b(B, 100u);
    if (seed_tokens && n_seed_tokens > 0u) {
        for (uint32_t b = 0u; b < B; ++b) tok_b[b] = seed_tokens[b % n_seed_tokens];
    }

    const uint32_t slot_mod = std::max(1u, eng->kv_slots_total() / B);
    const uint32_t warm_mod = std::max(1u, std::min(16u, slot_mod));
    for (uint32_t i = 0u; i < n_warmup; ++i) {
        if (seed_tokens && n_seed_tokens > 0u) {
            for (uint32_t b = 0u; b < B; ++b) tok_b[b] = seed_tokens[(i + b) % n_seed_tokens];
        }
        if (!eng->step(tok_b.data(), B, i % warm_mod, k_passes, tau_halt, nullptr, nullptr, nullptr)) return -2;
    }

    eng->reset_kv_cache();
    eng->reset_stats();
    size_t vram_free_before = 0u, vram_tot = 0u;
    cudaMemGetInfo(&vram_free_before, &vram_tot);

    silqing::NvmlSampler100Hz nvml;
    if (!nvml.init(0u)) {
        return -4;
    }
    nvml.start();
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t k_sum = 0ULL;
    for (uint32_t i = 0u; i < n_steps; ++i) {
        if (seed_tokens && n_seed_tokens > 0u) {
            for (uint32_t b = 0u; b < B; ++b) tok_b[b] = seed_tokens[(i + b) % n_seed_tokens];
        }
        uint32_t ku = k_passes;
        if (!eng->step(tok_b.data(), B, i % slot_mod, k_passes, tau_halt, nullptr, nullptr, &ku)) {
            (void)nvml.stop();
            return -3;
        }
        k_sum += ku;
    }
    cudaDeviceSynchronize();
    const double elapsed_s = std::max(1.0e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const auto ns = nvml.stop();
    if (!ns.available || ns.samples == 0u || ns.energy_j <= 0.0) {
        return -5;
    }

    size_t vram_free_after = 0u;
    cudaMemGetInfo(&vram_free_after, &vram_tot);
    const uint64_t dyn_delta = (vram_free_before > vram_free_after) ? (vram_free_before - vram_free_after) : (vram_free_after - vram_free_before);

    const auto st = eng->get_stats();
    const uint64_t tot_toks = static_cast<uint64_t>(n_steps) * B;
    const double tok_s = double(tot_toks) / elapsed_s;
    const double mean_k = double(k_sum) / double(std::max(1u, n_steps));
    const double j_per_tok = (ns.energy_j > 0.0) ? (ns.energy_j / double(tot_toks)) : 0.0;
    const double tok_per_j = (ns.energy_j > 0.0) ? (double(tot_toks) / ns.energy_j) : 0.0;
    const double hit_rate = double(st.hyst_hits) / double(std::max<uint64_t>(1ULL, st.hyst_hits + st.hyst_misses));
    const double chatter_cut = (st.lru_filtered_swaps > 0ULL) ? (1.0 - double(st.hyst_swaps) / double(st.lru_filtered_swaps)) : 1.0;
    const double chatter_cut_vs_1hit = (st.lru_swaps > 0ULL) ? (1.0 - double(st.hyst_swaps) / double(st.lru_swaps)) : 1.0;
    const double p223a_recall = (st.p223a_total > 0ULL) ? (double(st.p223a_hits) / double(st.p223a_total)) : 1.0;

    std::snprintf(
        json_out, json_cap,
        "{\"batch\":%u,\"k_passes\":%u,\"tau_halt\":%.3f,\"steps\":%u,\"tokens\":%llu,"
        "\"kv_mode\":%u,\"kv_alloc_bytes\":%llu,\"t_max_per_b\":%u,\"slot_mod\":%u,"
        "\"elapsed_s\":%.6f,\"nvml_wall_s\":%.6f,\"tok_per_s\":%.4f,\"mean_k\":%.4f,"
        "\"nvml_available\":%s,\"telemetry_complete\":%s,\"nvml_samples\":%u,\"nvml_hz\":%.2f,"
        "\"nvml_avg_power_w\":%.4f,\"nvml_peak_power_w\":%.4f,\"energy_j\":%.4f,\"energy_wh_run\":%.8f,"
        "\"energy_j_per_tok\":%.4f,\"energy_tok_per_j\":%.4f,\"gpu_temp_mean_c\":%.2f,\"gpu_temp_max_c\":%.1f,\"peak_temp_c\":%.1f,"
        "\"throttle_mask\":%llu,\"unknown_bits\":%llu,"
        "\"avg_sm_clock_mhz\":%.1f,\"peak_sm_clock_mhz\":%.1f,"
        "\"vram_used_bytes\":%llu,\"hot_slots_active\":%u,\"dyn_vram_delta_bytes\":%llu,"
        "\"hyst_hits\":%llu,\"hyst_misses\":%llu,\"hyst_swaps\":%llu,\"lru_swaps\":%llu,"
        "\"lru_filtered_swaps\":%llu,\"hyst2_hit_rate\":%.6f,\"chatter_cut_frac\":%.6f,"
        "\"chatter_cut_vs_1hit_lru_frac\":%.6f,\"kirchhoff_imbalance\":%llu,"
        "\"secded_sec\":%llu,\"secded_ded\":%llu,\"p223a_recall\":%.6f,\"p223a_stall_ratio\":%.6f}",
        B, k_passes, tau_halt, n_steps, static_cast<unsigned long long>(tot_toks),
        static_cast<uint32_t>(eng->kv_mode()), static_cast<unsigned long long>(eng->kv_alloc_bytes()),
        eng->kv_slots_per_b(), slot_mod,
        elapsed_s, ns.elapsed_s, tok_s, mean_k,
        ns.available ? "true" : "false", ns.telemetry_complete ? "true" : "false", ns.samples, ns.nvml_hz,
        ns.avg_power_w, ns.peak_power_w, ns.energy_j, ns.energy_wh,
        j_per_tok, tok_per_j, ns.mean_temp_c, ns.peak_temp_c, ns.peak_temp_c,
        static_cast<unsigned long long>(ns.throttle_mask), static_cast<unsigned long long>(ns.unknown_bits),
        ns.avg_sm_clock_mhz, ns.peak_sm_clock_mhz,
        static_cast<unsigned long long>(st.vram_used_bytes), st.hot_slots_active,
        static_cast<unsigned long long>(dyn_delta),
        static_cast<unsigned long long>(st.hyst_hits), static_cast<unsigned long long>(st.hyst_misses),
        static_cast<unsigned long long>(st.hyst_swaps), static_cast<unsigned long long>(st.lru_swaps),
        static_cast<unsigned long long>(st.lru_filtered_swaps), hit_rate, chatter_cut,
        chatter_cut_vs_1hit, static_cast<unsigned long long>(st.kirchhoff_imbalance),
        static_cast<unsigned long long>(st.secded_sec), static_cast<unsigned long long>(st.secded_ded),
        p223a_recall, st.p223a_stall_ratio);
    return 0;
}

SILQ_ABI_FN int silqing_engine_profile_breakdown(
    void* handle,
    uint32_t B,
    uint32_t k_passes,
    float tau_halt,
    uint32_t n_warmup,
    uint32_t n_steps,
    const uint32_t* seed_tokens,
    uint32_t n_seed_tokens,
    char* json_out,
    uint32_t json_cap
) {
    if (!handle || !json_out || json_cap < 256u || B == 0u || B > 16u || n_steps == 0u) return -1;
    auto* eng = reinterpret_cast<silqing::SilqingEngine*>(handle);
    eng->init_hyst2_tables();
    eng->reset_kv_cache();
    std::vector<uint32_t> tok_b(B, 100u);
    for (uint32_t i = 0u; i < n_warmup; ++i) {
        if (seed_tokens && n_seed_tokens > 0u) {
            for (uint32_t b = 0u; b < B; ++b) tok_b[b] = seed_tokens[(i + b) % n_seed_tokens];
        }
        if (!eng->step(tok_b.data(), B, i % 16u, k_passes, tau_halt, nullptr, nullptr, nullptr)) return -2;
    }
    eng->reset_kv_cache();
    silqing::StepBreakdown bd{};
    const uint32_t slot_mod = std::max(1u, 192u / B);
    for (uint32_t i = 0u; i < n_steps; ++i) {
        if (seed_tokens && n_seed_tokens > 0u) {
            for (uint32_t b = 0u; b < B; ++b) tok_b[b] = seed_tokens[(i + b) % n_seed_tokens];
        }
        if (!eng->step(tok_b.data(), B, i % slot_mod, k_passes, tau_halt, nullptr, nullptr, nullptr, false, nullptr, true, false, &bd)) {
            return -3;
        }
    }
    const double inv = 1.0 / double(n_steps);
    const double hot_only = std::max(0.0, bd.hot_moe_ms - bd.cold_cpu_ms - bd.cold_pcie_ms);
    std::snprintf(
        json_out, json_cap,
        "{\"batch\":%u,\"k_passes\":%u,\"steps\":%u,\"embed_ms\":%.3f,\"attn_rtr_ms\":%.3f,"
        "\"attn_qkv_ms\":%.3f,\"attn_core_ms\":%.3f,\"attn_oproj_ms\":%.3f,"
        "\"hot_moe_ms\":%.3f,\"moe_sync_ms\":%.3f,\"moe_b1_ms\":%.3f,\"moe_b2_ms\":%.3f,"
        "\"moe_b2_w13_ms\":%.3f,\"moe_b2_sw_ms\":%.3f,\"moe_b2_w2_ms\":%.3f,\"moe_b3_ms\":%.3f,"
        "\"cold_cpu_ms\":%.3f,\"cold_pcie_ms\":%.3f,\"post_mlp_ms\":%.3f,"
        "\"cayley_riccati_ms\":%.3f,\"lm_head_ms\":%.3f,\"total_ms\":%.3f,\"cold_pinned\":%s,"
        "\"cold_layers_per_step\":%.2f,\"cold_jobs_per_step\":%.2f,\"gcold_unpref_per_step\":%.2f,\"gcold_pref_per_step\":%.2f,"
        "\"nb1_per_step\":%.1f,\"nb2_per_step\":%.1f,\"nb3_per_step\":%.1f}",
        B, k_passes, n_steps, bd.embed_ms * inv, bd.attn_rtr_ms * inv,
        bd.attn_qkv_ms * inv, bd.attn_core_ms * inv, bd.attn_oproj_ms * inv,
        hot_only * inv, bd.moe_sync_ms * inv, bd.moe_b1_ms * inv, bd.moe_b2_ms * inv,
        bd.moe_b2_w13_ms * inv, bd.moe_b2_sw_ms * inv, bd.moe_b2_w2_ms * inv, bd.moe_b3_ms * inv,
        bd.cold_cpu_ms * inv, bd.cold_pcie_ms * inv, bd.post_mlp_ms * inv,
        bd.cayley_riccati_ms * inv, bd.lm_head_ms * inv, bd.total_ms * inv, eng->is_cold_registered() ? "true" : "false",
        double(bd.cold_layers) * inv, double(bd.cold_jobs) * inv, double(bd.gcold_unpref) * inv, double(bd.gcold_pref) * inv,
        double(bd.sum_nb1) * inv, double(bd.sum_nb2) * inv, double(bd.sum_nb3) * inv);
    return 0;
}

} // extern "C"

#endif // SILQING_ENGINE_HPP_INCLUDED
