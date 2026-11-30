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
#include <mutex>
#include <pthread.h>
#include <string>
#include <sys/stat.h>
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
    bool telemetry_complete;
    uint32_t samples;
    double elapsed_s;
    double nvml_hz;
    double avg_power_w;
    double peak_power_w;
    double min_power_w;
    double energy_j;
    double energy_wh;
    double mean_temp_c;
    double peak_temp_c;
    double avg_sm_clock_mhz;
    double peak_sm_clock_mhz;
    uint64_t throttle_mask;
    uint64_t unknown_bits;
};

class NvmlSampler100Hz {
public:
    static constexpr uint64_t KNOWN_THROTTLE_MASK = 0x00000000000007FFULL;

    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() {
        (void)stop();
        std::lock_guard<std::mutex> lk(mu_);
        if (!thr_.joinable() && nvml_inited_ && f_shutdown_) {
            using fn_shut_t = int (*)();
            auto f_shut = reinterpret_cast<fn_shut_t>(f_shutdown_);
            (void)f_shut();
            nvml_inited_ = false;
        }
        if (lib_) {
            dlclose(lib_);
            lib_ = nullptr;
        }
    }

    bool init(uint32_t dev_idx = 0u) {
        std::lock_guard<std::mutex> lk(mu_);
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
        f_shutdown_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlShutdown"));
        f_pwr_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        f_tmp_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        f_clk_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
        f_thr_ = reinterpret_cast<void*>(dlsym(lib_, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        if (!f_init || !f_hnd || !f_pwr_ || !f_tmp_ || !f_clk_ || !f_thr_) return false;
        if (f_init() != 0) return false;
        nvml_inited_ = true;
        uint32_t cnt = 1u;
        if (f_cnt && f_cnt(&cnt) == 0 && dev_idx >= cnt) {
            if (f_shutdown_) {
                using fn_shut_t = int (*)();
                (void)reinterpret_cast<fn_shut_t>(f_shutdown_)();
                nvml_inited_ = false;
            }
            return false;
        }
        if (f_hnd(dev_idx, &dev_) != 0 || !dev_) {
            if (f_shutdown_) {
                using fn_shut_t = int (*)();
                (void)reinterpret_cast<fn_shut_t>(f_shutdown_)();
                nvml_inited_ = false;
            }
            return false;
        }
        available_ = true;
        return true;
    }

    void start() {
        (void)stop();
        std::lock_guard<std::mutex> lk(mu_);
        samples_.clear();
        samples_.reserve(4096);
        throttle_mask_or_ = 0ULL;
        throttle_ok_samples_ = 0u;
        throttle_fail_samples_ = 0u;
        getter_fail_samples_ = 0u;
        running_.store(true, std::memory_order_release);
        t_start_ = std::chrono::steady_clock::now();
        const bool avail_local = available_;
        void* const dev_local = dev_;
        const auto t_start_local = t_start_;
        using fn_pwr_t = int (*)(void*, uint32_t*);
        using fn_tmp_t = int (*)(void*, uint32_t, uint32_t*);
        using fn_clk_t = int (*)(void*, uint32_t, uint32_t*);
        using fn_thr_t = int (*)(void*, unsigned long long*);
        auto fp = reinterpret_cast<fn_pwr_t>(f_pwr_);
        auto ft = reinterpret_cast<fn_tmp_t>(f_tmp_);
        auto fc = reinterpret_cast<fn_clk_t>(f_clk_);
        auto fr = reinterpret_cast<fn_thr_t>(f_thr_);
        thr_ = std::thread([this, avail_local, dev_local, t_start_local, fp, ft, fc, fr]() {
            while (running_.load(std::memory_order_acquire)) {
                uint32_t mw = 0u, tc = 0u, mhz = 0u;
                unsigned long long thr_bits = 0ULL;
                if (avail_local && fp != nullptr && fp(dev_local, &mw) == 0) {
                    const bool tmp_ok = (ft != nullptr && ft(dev_local, 0u, &tc) == 0);
                    const bool clk_ok = (fc != nullptr && fc(dev_local, 0u, &mhz) == 0);
                    const bool thr_ok = (fr != nullptr && fr(dev_local, &thr_bits) == 0);
                    const double t_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start_local).count();
                    std::lock_guard<std::mutex> wlk(mu_);
                    if (thr_ok) {
                        throttle_mask_or_ |= static_cast<uint64_t>(thr_bits);
                        ++throttle_ok_samples_;
                    } else {
                        ++throttle_fail_samples_;
                    }
                    if (!tmp_ok || !clk_ok) {
                        ++getter_fail_samples_;
                    }
                    samples_.push_back({t_s, double(mw) * 1.0e-3, double(tc), double(mhz)});
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }

    NvmlEnergySummary stop() {
        running_.store(false, std::memory_order_release);
        if (thr_.joinable()) thr_.join();
        std::lock_guard<std::mutex> lk(mu_);
        const double wall_s = std::max(1.0e-6, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start_).count());
        NvmlEnergySummary s{};
        s.available = available_;
        s.samples = static_cast<uint32_t>(samples_.size());
        s.elapsed_s = wall_s;
        s.nvml_hz = double(samples_.size()) / wall_s;
        s.throttle_mask = throttle_mask_or_;
        s.unknown_bits = throttle_mask_or_ & ~KNOWN_THROTTLE_MASK;
        if (samples_.empty()) {
            s.telemetry_complete = false;
            return s;
        }
        double sum_w = 0.0, pk_w = 0.0, mn_w = 1.0e9, sum_c = 0.0, pk_c = 0.0, sum_clk = 0.0, pk_clk = 0.0;
        double ej = 0.0;
        for (size_t i = 0; i < samples_.size(); ++i) {
            const auto& x = samples_[i];
            sum_w += x.w;
            pk_w = std::max(pk_w, x.w);
            mn_w = std::min(mn_w, x.w);
            sum_c += x.c;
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
        s.mean_temp_c = sum_c / double(samples_.size());
        s.peak_temp_c = pk_c;
        s.avg_sm_clock_mhz = sum_clk / double(samples_.size());
        s.peak_sm_clock_mhz = pk_clk;
        s.telemetry_complete = available_ && (f_thr_ != nullptr) && (f_tmp_ != nullptr) && (f_clk_ != nullptr)
                            && (throttle_ok_samples_ >= 1u) && (throttle_fail_samples_ == 0u) && (getter_fail_samples_ == 0u)
                            && (samples_.size() >= 10u) && (ej > 0.0)
                            && (avg_w >= 1.0 && avg_w <= 600.0)
                            && (s.mean_temp_c > 0.0 && s.mean_temp_c <= s.peak_temp_c && s.peak_temp_c <= 115.0)
                            && (s.nvml_hz >= 50.0 && s.nvml_hz <= 500.0)
                            && (wall_s > 0.0 && wall_s <= 86400.0)
                            && (s.unknown_bits == 0ULL);
        return s;
    }

private:
    struct Sample { double t; double w; double c; double mhz; };
    std::mutex mu_;
    bool inited_ = false;
    bool nvml_inited_ = false;
    bool available_ = false;
    void* lib_ = nullptr;
    void* dev_ = nullptr;
    void* f_shutdown_ = nullptr;
    void* f_pwr_ = nullptr;
    void* f_tmp_ = nullptr;
    void* f_clk_ = nullptr;
    void* f_thr_ = nullptr;
    uint64_t throttle_mask_or_ = 0ULL;
    uint32_t throttle_ok_samples_ = 0u;
    uint32_t throttle_fail_samples_ = 0u;
    uint32_t getter_fail_samples_ = 0u;
    std::atomic<bool> running_{false};
    std::thread thr_;
    std::chrono::steady_clock::time_point t_start_{};
    std::vector<Sample> samples_;
};

// ----------------------------------------------------------------------------
// Hardened Regular-File Open (O_NOFOLLOW + Ancestor Walk + fstat S_ISREG)
// ----------------------------------------------------------------------------

inline int open_regular_nofollow(const std::string& path, struct stat* out_st = nullptr) noexcept {
    if (path.empty()) return -1;
    const bool is_abs = (path[0] == '/');
    int cur_fd = open(is_abs ? "/" : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cur_fd < 0) return -1;

    std::vector<std::string> comps;
    size_t i = is_abs ? 1u : 0u;
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') ++i;
        if (i >= path.size()) break;
        size_t j = i;
        while (j < path.size() && path[j] != '/') ++j;
        const std::string tok = path.substr(i, j - i);
        if (tok == ".." || tok == ".") {
            close(cur_fd);
            return -1;
        }
        comps.push_back(tok);
        i = j;
    }
    if (comps.empty()) {
        close(cur_fd);
        return -1;
    }
    for (size_t c = 0u; c + 1u < comps.size(); ++c) {
        const int next_fd = openat(cur_fd, comps[c].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        close(cur_fd);
        if (next_fd < 0) return -1;
        cur_fd = next_fd;
    }
    const int leaf_fd = openat(cur_fd, comps.back().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    close(cur_fd);
    if (leaf_fd < 0) return -1;
    struct stat st{};
    if (fstat(leaf_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(leaf_fd);
        return -1;
    }
    if (out_st) *out_st = st;
    return leaf_fd;
}

inline bool verify_regular_unchanged(int fd, const struct stat& before) noexcept {
    struct stat after{};
    if (fstat(fd, &after) != 0 || !S_ISREG(after.st_mode)) return false;
    return (after.st_dev == before.st_dev) && (after.st_ino == before.st_ino) &&
           (after.st_size == before.st_size) &&
           (after.st_mtim.tv_sec == before.st_mtim.tv_sec) &&
           (after.st_mtim.tv_nsec == before.st_mtim.tv_nsec) &&
           (after.st_ctim.tv_sec == before.st_ctim.tv_sec) &&
           (after.st_ctim.tv_nsec == before.st_ctim.tv_nsec);
}

// ----------------------------------------------------------------------------
// Exact Sparse-Linear / Expert Pointer Arithmetic Helpers
// ----------------------------------------------------------------------------

inline bool pread_exact(int fd, void* dst, size_t bytes, uint64_t off, uint64_t file_limit = UINT64_MAX) noexcept {
    if (off > file_limit || static_cast<uint64_t>(bytes) > file_limit - off) return false;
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
