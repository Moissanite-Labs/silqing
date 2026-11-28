#ifndef SILQING_SLQI_HPP_INCLUDED
#define SILQING_SLQI_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "silqing_arena.hpp"

namespace silqing {

constexpr uint64_t LOOP_168_WO_BYTES = 12ULL * HIDDEN_SIZE * Q_DIM * 2ULL; // 169,869,312 B
constexpr uint64_t LOOP_156_CTRL_BYTES =
    12ULL * ((4ULL * (64ULL * 4608ULL + 2304ULL * 64ULL + 2304ULL * 64ULL) + 128ULL * 2304ULL) * 2ULL); // 63,700,992 B
constexpr uint64_t ATTN_P0_WORDS_BYTES = 279576576ULL;  // sum of m*k/2 across 132 quant attn linears
constexpr uint64_t ATTN_P0_SCALES_BYTES = 34947072ULL;  // sum of m*(k/32)*2 across 132 quant attn linears
constexpr uint64_t LM_HEAD_WORDS_BYTES = 230466816ULL;  // 200058 * 2304 / 2
constexpr uint64_t LM_HEAD_SCALES_BYTES = 28808352ULL;  // 200058 * 72 * 2

struct alignas(16) SilqiLayerSmallLayout {
    uint64_t off_in_norm_or_q_bf16;
    uint64_t off_k_norm_bf16;
    uint64_t off_v_norm_bf16;
    uint64_t off_post_attn_norm_bf16;
    uint64_t off_q_norm_scale_bf16;
    uint64_t off_rel_norm_scale_bf16;
    uint64_t off_rel_proj_t_bf16;       // [1024, 16] BF16
    uint64_t off_sink_proj_bf16;        // [24, 2304] BF16
    uint64_t off_attn_input_q_f32;      // [1 or 3, 2304] F32
    uint64_t off_mlp_input_q_f32;       // [2304] F32
    uint64_t off_k_sconv_a_bf16;        // static [1024,4] or dyn static_weight [4,1024]
    uint64_t off_k_sconv_b_bf16;        // 0 or dyn weight_proj [32,2304]
    uint64_t off_v_sconv_a_bf16;
    uint64_t off_v_sconv_b_bf16;
    uint64_t off_post_attn_sconv_bf16;  // [2304, 4] BF16
    uint64_t off_post_mlp_sconv_bf16;   // [2304, 4] BF16
    uint64_t off_nonloop_router_bf16;   // [128, 2304] for !is_loop, else 0 (in P1b)
    uint64_t off_router_bias_f32;       // [128] F32
    uint64_t off_p223a_w1_bf16;         // [128, 2304] BF16
    uint64_t off_p223a_w2_bf16;         // [128, 128] BF16
    uint64_t off_wb_u8_f32;             // [2304, 8] F32
    uint64_t off_wb_v8_f32;             // [2304, 8] F32
    uint64_t off_wb_inv64_f32;          // [8, 8] F32
    float    wb_alpha;
    float    gamma_damp;
};

struct alignas(64) SilqiAuxDirectory {
    uint64_t off_file_p0;
    uint64_t off_file_p1;
    uint64_t off_file_p1b;
    uint64_t off_file_p2;
    uint64_t off_file_p3;
    uint64_t off_file_embed;
    uint64_t off_file_experts;
    uint64_t total_file_bytes;
    uint64_t p2_used_bytes;
    uint64_t off_embed_norm_bf16;
    uint64_t off_final_norm_bf16;
    uint64_t off_final_input_q_f32;
    uint64_t off_msg_input_q_f32;       // [12, 4, 2304] F32
    uint64_t p1b_loop_gate_off[12];     // per loop layer offset to mlp.gate [128,2304] inside P1b
    uint64_t p1b_msg_down_off[12][4];   // q,k,v,mlp message_gate.down_proj [64, 4608]
    uint64_t p1b_msg_fg_off[12][4];     // forget_gate_proj [2304, 64]
    uint64_t p1b_msg_mg_off[12][4];     // message_gate_proj [2304, 64]
    SilqiLayerSmallLayout layers[NUM_LAYERS];
};

inline SilqiAuxDirectory compute_aux_directory(
    const SilqiHeader& hdr,
    const std::array<SilqiLayerDesc, NUM_LAYERS>& descs
) noexcept {
    SilqiAuxDirectory dir{};
    // P2 layout inside SMALL_BACKBONE_EXACT_BYTES
    uint64_t p2 = 0ULL;
    auto alloc_p2 = [&](uint64_t bytes) -> uint64_t {
        const uint64_t off = p2;
        p2 = align_up_n(p2 + bytes, 64ULL);
        return off;
    };
    dir.off_embed_norm_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
    dir.off_final_norm_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
    dir.off_final_input_q_f32 = alloc_p2(HIDDEN_SIZE * 4ULL);
    dir.off_msg_input_q_f32 = alloc_p2(12ULL * 4ULL * HIDDEN_SIZE * 4ULL);

    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        auto& ls = dir.layers[l];
        const bool is_full = (descs[l].is_full_attn != 0u);
        const bool is_loop = (descs[l].is_loop_layer != 0u);
        if (is_full) {
            ls.off_in_norm_or_q_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
            ls.off_k_norm_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
            ls.off_v_norm_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
        } else {
            ls.off_in_norm_or_q_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
        }
        ls.off_post_attn_norm_bf16 = alloc_p2(HIDDEN_SIZE * 2ULL);
        ls.off_q_norm_scale_bf16 = alloc_p2(N_Q_HEADS * HEAD_DIM * 2ULL);
        ls.off_rel_norm_scale_bf16 = alloc_p2(N_Q_HEADS * D_REL * 2ULL);
        ls.off_rel_proj_t_bf16 = alloc_p2(REL_EXTENT * D_REL * 2ULL);
        ls.off_sink_proj_bf16 = alloc_p2(N_Q_HEADS * HIDDEN_SIZE * 2ULL);
        if (l > 0u) {
            ls.off_attn_input_q_f32 = alloc_p2((is_full ? 3ULL : 1ULL) * HIDDEN_SIZE * 4ULL);
        }
        ls.off_mlp_input_q_f32 = alloc_p2(HIDDEN_SIZE * 4ULL);
        if (is_full) {
            ls.off_k_sconv_a_bf16 = alloc_p2(4ULL * KV_DIM * 2ULL);
            ls.off_k_sconv_b_bf16 = alloc_p2(32ULL * HIDDEN_SIZE * 2ULL);
            ls.off_v_sconv_a_bf16 = alloc_p2(4ULL * KV_DIM * 2ULL);
            ls.off_v_sconv_b_bf16 = alloc_p2(32ULL * HIDDEN_SIZE * 2ULL);
        } else {
            ls.off_k_sconv_a_bf16 = alloc_p2(KV_DIM * 4ULL * 2ULL);
            ls.off_v_sconv_a_bf16 = alloc_p2(KV_DIM * 4ULL * 2ULL);
        }
        ls.off_post_attn_sconv_bf16 = alloc_p2(HIDDEN_SIZE * 4ULL * 2ULL);
        ls.off_post_mlp_sconv_bf16 = alloc_p2(HIDDEN_SIZE * 4ULL * 2ULL);
        if (!is_loop) {
            ls.off_nonloop_router_bf16 = alloc_p2(N_EXPERTS * HIDDEN_SIZE * 2ULL);
        }
        ls.off_router_bias_f32 = alloc_p2(N_EXPERTS * 4ULL);
        ls.off_p223a_w1_bf16 = alloc_p2(P223A_PRED_HIDDEN * HIDDEN_SIZE * 2ULL);
        ls.off_p223a_w2_bf16 = alloc_p2(N_EXPERTS * P223A_PRED_HIDDEN * 2ULL);
        ls.off_wb_u8_f32 = alloc_p2(HIDDEN_SIZE * 8ULL * 4ULL);
        ls.off_wb_v8_f32 = alloc_p2(HIDDEN_SIZE * 8ULL * 4ULL);
        ls.off_wb_inv64_f32 = alloc_p2(64ULL * 4ULL);
        ls.wb_alpha = 0.0f;
        ls.gamma_damp = 0.65f;
    }
    dir.p2_used_bytes = p2;

    uint64_t p1b = 0ULL;
    for (uint32_t lp = 0u; lp < 12u; ++lp) {
        dir.p1b_loop_gate_off[lp] = p1b;
        p1b += N_EXPERTS * HIDDEN_SIZE * 2ULL;
        for (uint32_t m = 0u; m < 4u; ++m) {
            dir.p1b_msg_down_off[lp][m] = p1b; p1b += 64ULL * (2ULL * HIDDEN_SIZE) * 2ULL;
            dir.p1b_msg_fg_off[lp][m] = p1b;   p1b += HIDDEN_SIZE * 64ULL * 2ULL;
            dir.p1b_msg_mg_off[lp][m] = p1b;   p1b += HIDDEN_SIZE * 64ULL * 2ULL;
        }
    }

    const uint64_t meta_sz = align_up_n(
        sizeof(SilqiHeader) + sizeof(SilqiLayerDesc) * NUM_LAYERS +
        sizeof(SilqiLinearDesc) * 145ULL + sizeof(SilqiExpertSlotDesc) * TOTAL_EXPERTS +
        sizeof(SilqiAuxDirectory),
        4096ULL);
    dir.off_file_p0 = meta_sz;
    dir.off_file_p1 = dir.off_file_p0 + ATTN_P0_WORDS_BYTES + ATTN_P0_SCALES_BYTES;
    dir.off_file_p1b = dir.off_file_p1 + LOOP_168_WO_BYTES;
    dir.off_file_p2 = dir.off_file_p1b + LOOP_156_CTRL_BYTES;
    dir.off_file_p3 = dir.off_file_p2 + SMALL_BACKBONE_EXACT_BYTES;
    dir.off_file_embed = dir.off_file_p3 + LM_HEAD_G32_BYTES;
    dir.off_file_experts = dir.off_file_embed + uint64_t(hdr.padded_vocab_size) * HIDDEN_SIZE * 2ULL;
    const uint64_t exp_cost_0_19 = (hdr.wire_variant == static_cast<uint32_t>(WireVariant::ZERO_TABLE_SOA_3125BPW))
        ? EXPERT_3125BPW_SOA_BYTES : EXPERT_30BPW_BYTES;
    const uint64_t exp_cost_20_23 = (hdr.wire_variant == static_cast<uint32_t>(WireVariant::UNIFORM_H1_30BPW))
        ? EXPERT_30BPW_BYTES : EXPERT_45BPW_G32_BYTES;
    const uint64_t exp_tot = 20ULL * N_EXPERTS * exp_cost_0_19 + 4ULL * N_EXPERTS * exp_cost_20_23;
    dir.total_file_bytes = dir.off_file_experts + exp_tot;
    return dir;
}

// ----------------------------------------------------------------------------
// Live 100 Hz Hardware NVML Energy & Thermal Monitor (via libnvidia-ml.so.1)
// ----------------------------------------------------------------------------

struct NvmlEnergySummary {
    bool available;
    uint32_t samples;
    double elapsed_s;
    double avg_power_w;
    double peak_power_w;
    double min_power_w;
    double energy_j;
    double energy_wh;
    double peak_temp_c;
    double avg_sm_clock_mhz;
    double peak_sm_clock_mhz;
};

class NvmlSampler100Hz {
public:
    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() {
        stop();
        if (lib_) dlclose(lib_);
    }

    bool init(uint32_t dev_idx = 0u) {
        if (inited_) return available_;
        inited_ = true;
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) return false;
        using fn_init_t = int (*)();
        using fn_cnt_t = int (*)(uint32_t*);
        using fn_hnd_t = int (*)(uint32_t, void**);

        auto f_init = reinterpret_cast<fn_init_t>(dlsym(lib_, "nvmlInit_v2"));
        auto f_cnt  = reinterpret_cast<fn_cnt_t>(dlsym(lib_, "nvmlDeviceGetCount_v2"));
        auto f_hnd  = reinterpret_cast<fn_hnd_t>(dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        f_pwr_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        f_tmp_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        f_clk_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
        if (!f_init || !f_hnd || !f_pwr_) return false;
        if (f_init() != 0) return false;
        uint32_t cnt = 1u;
        if (f_cnt && f_cnt(&cnt) == 0 && dev_idx >= cnt) return false;
        if (f_hnd(dev_idx, &dev_) != 0 || !dev_) return false;
        available_ = true;
        return true;
    }

    void start() {
        stop();
        samples_.clear();
        samples_.reserve(4096);
        running_.store(true, std::memory_order_release);
        t_start_ = std::chrono::steady_clock::now();
        thr_ = std::thread([this]() {
            using fn_pwr_t = int (*)(void*, uint32_t*);
            using fn_tmp_t = int (*)(void*, uint32_t, uint32_t*);
            using fn_clk_t = int (*)(void*, uint32_t, uint32_t*);
            auto fp = reinterpret_cast<fn_pwr_t>(f_pwr_);
            auto ft = reinterpret_cast<fn_tmp_t>(f_tmp_);
            auto fc = reinterpret_cast<fn_clk_t>(f_clk_);
            while (running_.load(std::memory_order_acquire)) {
                uint32_t mw = 0u, tc = 0u, mhz = 0u;
                if (available_ && fp(dev_, &mw) == 0) {
                    if (ft) (void)ft(dev_, 0u, &tc);
                    if (fc) (void)fc(dev_, 0u, &mhz);
                    const double t_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start_).count();
                    samples_.push_back({t_s, double(mw) * 1.0e-3, double(tc), double(mhz)});
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }

    NvmlEnergySummary stop() {
        if (running_.load(std::memory_order_acquire)) {
            running_.store(false, std::memory_order_release);
            if (thr_.joinable()) thr_.join();
        }
        const double wall_s = std::max(1.0e-6, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start_).count());
        NvmlEnergySummary s{};
        s.available = available_;
        s.samples = static_cast<uint32_t>(samples_.size());
        s.elapsed_s = wall_s;
        if (samples_.empty()) return s;
        double sum_w = 0.0, pk_w = 0.0, mn_w = 1.0e9, pk_c = 0.0, sum_clk = 0.0, pk_clk = 0.0;
        double ej = 0.0;
        for (size_t i = 0; i < samples_.size(); ++i) {
            const auto& x = samples_[i];
            sum_w += x.w;
            pk_w = std::max(pk_w, x.w);
            mn_w = std::min(mn_w, x.w);
            pk_c = std::max(pk_c, x.c);
            sum_clk += x.mhz;
            pk_clk = std::max(pk_clk, x.mhz);
            if (i > 0) {
                const double dt = x.t - samples_[i - 1].t;
                ej += 0.5 * (x.w + samples_[i - 1].w) * dt;
            }
        }
        const double avg_w = sum_w / double(samples_.size());
        if (samples_.size() < 2) ej = avg_w * wall_s;
        else {
            const double head = samples_.front().t;
            const double tail = std::max(0.0, wall_s - samples_.back().t);
            ej += samples_.front().w * head + samples_.back().w * tail;
        }
        s.avg_power_w = avg_w;
        s.peak_power_w = pk_w;
        s.min_power_w = mn_w;
        s.energy_j = ej;
        s.energy_wh = ej / 3600.0;
        s.peak_temp_c = pk_c;
        s.avg_sm_clock_mhz = sum_clk / double(samples_.size());
        s.peak_sm_clock_mhz = pk_clk;
        return s;
    }

private:
    struct Sample { double t; double w; double c; double mhz; };
    bool inited_ = false;
    bool available_ = false;
    void* lib_ = nullptr;
    void* dev_ = nullptr;
    void* f_pwr_ = nullptr;
    void* f_tmp_ = nullptr;
    void* f_clk_ = nullptr;
    std::atomic<bool> running_{false};
    std::thread thr_;
    std::chrono::steady_clock::time_point t_start_{};
    std::vector<Sample> samples_;
};

// ----------------------------------------------------------------------------
// Exact Sparse-Linear / Expert Pointer Arithmetic Helpers
// ----------------------------------------------------------------------------

inline bool pread_exact(int fd, void* dst, size_t bytes, uint64_t off) noexcept {
    auto* p = reinterpret_cast<uint8_t*>(dst);
    size_t got = 0u;
    while (got < bytes) {
        const size_t chunk = std::min<size_t>(bytes - got, 1ULL << 26);
        const ssize_t r = pread(fd, p + got, chunk, static_cast<off_t>(off + got));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

inline bool pwrite_exact(int fd, const void* src, size_t bytes, uint64_t off) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(src);
    size_t sent = 0u;
    while (sent < bytes) {
        const size_t chunk = std::min<size_t>(bytes - sent, 1ULL << 26);
        const ssize_t w = pwrite(fd, p + sent, chunk, static_cast<off_t>(off + sent));
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

} // namespace silqing

#endif // SILQING_SLQI_HPP_INCLUDED
