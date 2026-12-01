#ifndef SILQING_RUNTIME_SM86_CUH_INCLUDED
#define SILQING_RUNTIME_SM86_CUH_INCLUDED

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "silqing_arena.hpp"

// Note: included AFTER silqing_kernels_sm86.cu so device helpers
// (bf16_bits_to_f32_dev, fp16_bits_to_f32_dev, heal_w64_dev, heal_u16_dev,
//  dp4a_s32_dev, quant22_split_f32_to_s8, tree_reduce_128_sm86) are available.

namespace silqing {

// ----------------------------------------------------------------------------
// 1. GPU Bit-Exact Form B Quantizer + Extended Hamming SECDED Packers
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t encode_secded_w64_dev(uint64_t raw_w64) noexcept {
    // 16 nibbles; LSB of nibble i is bit (4*i). Extract 16-bit mask with zero stack array!
    uint32_t mask16 = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        mask16 |= static_cast<uint32_t>((raw_w64 >> (i * 4)) & 1ULL) << i;
    }
    const uint32_t s0 = (__popc(mask16 & 0xAAAAu) & 1u);
    const uint32_t s1 = (__popc(mask16 & 0xCCCCu) & 1u);
    const uint32_t s2 = (__popc(mask16 & 0xF0F0u) & 1u);
    const uint32_t s3 = (__popc(mask16 & 0xFF00u) & 1u);
    const uint32_t syn = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3);
    if (syn != 0u) {
        raw_w64 ^= (1ULL << (syn * 4u));
        mask16 ^= (1u << syn);
    }
    if (__popc(mask16) & 1u) raw_w64 ^= 1ULL;
    return raw_w64;
}

__device__ __forceinline__ uint32_t encode_secded_u16_dev(uint32_t b16) noexcept {
    const uint32_t s0 = (__popc(b16 & 0xAAAAu) & 1u);
    const uint32_t s1 = (__popc(b16 & 0xCCCCu) & 1u);
    const uint32_t s2 = (__popc(b16 & 0xF0F0u) & 1u);
    const uint32_t s3 = (__popc(b16 & 0xFF00u) & 1u);
    const uint32_t syn = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3);
    if (syn != 0u) b16 ^= (1u << syn);
    if (__popc(b16) & 1u) b16 ^= 1u;
    return b16;
}

__global__ __launch_bounds__(128, 8)
void pack_formb_45bpw_g32_sm86(
    const float* __restrict__ w_in,
    uint64_t* __restrict__ out_w_u64,
    uint16_t* __restrict__ out_sc_fp16,
    uint32_t out_dim,
    uint32_t in_dim
) {
    // Each warp (32 threads) processes one group of 32 weights -> 2x u64 + 1x fp16 scale
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_global = blockIdx.x * 4u + wid;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t total_groups = static_cast<uint64_t>(out_dim) * n_grp32;
    if (static_cast<uint64_t>(g_global) >= total_groups) return;

    const float v = w_in[static_cast<uint64_t>(g_global) * 32u + lane];
    // Normalized H_4 across 4-lane quads
    const float v1 = __shfl_xor_sync(0xffffffffu, v, 1);
    const float s01 = ((lane & 1u) == 0u) ? (v + v1) : (v1 - v);
    const float v2 = __shfl_xor_sync(0xffffffffu, s01, 2);
    const float wh = 0.5f * (((lane & 2u) == 0u) ? (s01 + v2) : (v2 - s01));

    float amax = fabsf(wh);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, st));
    }
    const float mults[3] = {1.0f, 0.90f, 0.80f};
    float best_sc = fmaxf(amax / 7.0f, 1.0e-12f);
    float best_err = 1.0e30f;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const float sc_raw = fmaxf((amax / 7.0f) * mults[m], 1.0e-12f);
        const float sc = __half2float(__float2half_rn(sc_raw));
        const float qf = fminf(7.0f, fmaxf(-8.0f, rintf(wh / sc)));
        float err = (qf * sc - wh);
        err *= err;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            err += __shfl_xor_sync(0xffffffffu, err, st);
        }
        if (err < best_err) {
            best_err = err;
            best_sc = sc;
        }
    }
    const __half h_sc = __float2half_rn(best_sc);
    const float sc_f = __half2float(h_sc);
    const float scaled = wh / sc_f;
    int32_t qv = static_cast<int32_t>(fminf(7.0f, fmaxf(-8.0f, rintf(scaled))));

    // Residual-aware [16,11,4] SECDED: flip LSB toward rounding residual (+1 or -1) within [-8..7]!
    const uint32_t p16 = lane & 15u;
    const uint32_t half16 = lane >> 4;
    const uint32_t b0_16 = (__ballot_sync(0xffffffffu, (qv & 1) != 0) >> (half16 * 16u)) & 0xFFFFu;
    const uint32_t fixed_b0 = encode_secded_u16_dev(b0_16);
    if (((fixed_b0 ^ b0_16) >> p16) & 1u) {
        if (qv == 7) qv = 6;
        else if (qv == -8) qv = -7;
        else qv += (scaled >= static_cast<float>(qv)) ? 1 : -1;
    }
    const uint32_t nib = static_cast<uint32_t>(qv) & 0x0Fu;

    // Combine 16 nibbles within half-warp (lanes 0..15 and 16..31) via butterfly xor
    uint64_t packed = static_cast<uint64_t>(nib) << (p16 * 4u);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 4);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 8);

    if (p16 == 0u) {
        out_w_u64[static_cast<uint64_t>(g_global) * 2u + half16] = packed;
        if (half16 == 0u) {
            uint16_t sc_bits = 0u;
            memcpy(&sc_bits, &h_sc, 2u);
            out_sc_fp16[g_global] = sc_bits;
        }
    }
}

__global__ __launch_bounds__(128, 6)
void pack_formb_3125bpw_g128_sm86(
    const float* __restrict__ w_in,
    uint8_t* __restrict__ out_planes_48,
    uint16_t* __restrict__ out_sc_fp16,
    uint32_t out_dim,
    uint32_t in_dim
) {
    // Each block (128 threads) packs one 128-weight group -> 48 B bitplanes + 2 B fp16 scale
    __shared__ float sm_red[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint64_t g_global = static_cast<uint64_t>(blockIdx.x);
    if (g_global >= static_cast<uint64_t>(out_dim) * n_grp128) return;

    const float v = w_in[g_global * 128u + tid];
    const float v1 = __shfl_xor_sync(0xffffffffu, v, 1);
    const float s01 = ((tid & 1u) == 0u) ? (v + v1) : (v1 - v);
    const float v2 = __shfl_xor_sync(0xffffffffu, s01, 2);
    const float wh = 0.5f * (((tid & 2u) == 0u) ? (s01 + v2) : (v2 - s01));

    float amax = fabsf(wh);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, st));
    }
    if (lane == 0u) sm_red[wid] = amax;
    __syncthreads();
    if (tid == 0u) sm_red[0] = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
    __syncthreads();
    const float g_amax = sm_red[0];

    const float mults[5] = {1.0f, 0.85f, 0.72f, 0.62f, 0.54f};
    float best_sc = fmaxf(g_amax / 3.0f, 1.0e-12f);
    float best_err = 1.0e30f;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sc_raw = fmaxf((g_amax / 3.0f) * mults[m], 1.0e-12f);
        const float sc = __half2float(__float2half_rn(sc_raw));
        const float qf = fminf(3.0f, fmaxf(-4.0f, rintf(wh / sc)));
        float err = (qf * sc - wh);
        err *= err;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) err += __shfl_xor_sync(0xffffffffu, err, st);
        if (lane == 0u) sm_red[wid] = err;
        __syncthreads();
        if (tid == 0u) sm_red[0] = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]);
        __syncthreads();
        if (sm_red[0] < best_err) {
            best_err = sm_red[0];
            best_sc = sc;
        }
    }
    const __half h_sc = __float2half_rn(best_sc);
    const float sc_f = __half2float(h_sc);
    const float scaled = wh / sc_f;
    int32_t y = static_cast<int32_t>(fminf(3.0f, fmaxf(-4.0f, rintf(scaled))));

    // Each 16-lane sub-warp computes SECDED on LSB plane p0 and moves y +/- 1 toward residual!
    const uint32_t p16 = tid & 15u;
    const uint32_t half16 = (lane >> 4); // 0 or 1 inside warp
    const uint32_t mask16 = half16 ? 0xFFFF0000u : 0x0000FFFFu;
    uint32_t b0_16 = (__ballot_sync(0xffffffffu, (y & 1) != 0) >> (half16 * 16u)) & 0xFFFFu;
    const uint32_t fixed_b0 = encode_secded_u16_dev(b0_16);
    if (((fixed_b0 ^ b0_16) >> p16) & 1u) {
        if (y == 3) y = 2;
        else if (y == -4) y = -3;
        else y += (scaled >= static_cast<float>(y)) ? 1 : -1;
    }
    uint32_t p1_16 = (__ballot_sync(0xffffffffu, ((y >> 1) & 1) != 0) >> (half16 * 16u)) & 0xFFFFu;
    uint32_t p2_16 = (__ballot_sync(0xffffffffu, ((y >> 2) & 1) != 0) >> (half16 * 16u)) & 0xFFFFu;
    (void)mask16;

    if (p16 == 0u) {
        const uint32_t blk16 = tid >> 4; // 0..7
        uint8_t* gp = out_planes_48 + g_global * 48u;
        gp[0u + blk16 * 2u + 0u] = static_cast<uint8_t>(fixed_b0 & 0xFFu);
        gp[0u + blk16 * 2u + 1u] = static_cast<uint8_t>((fixed_b0 >> 8) & 0xFFu);
        gp[16u + blk16 * 2u + 0u] = static_cast<uint8_t>(p1_16 & 0xFFu);
        gp[16u + blk16 * 2u + 1u] = static_cast<uint8_t>((p1_16 >> 8) & 0xFFu);
        gp[32u + blk16 * 2u + 0u] = static_cast<uint8_t>(p2_16 & 0xFFu);
        gp[32u + blk16 * 2u + 1u] = static_cast<uint8_t>((p2_16 >> 8) & 0xFFu);
        if (blk16 == 0u) {
            uint16_t sc_bits = 0u;
            memcpy(&sc_bits, &h_sc, 2u);
            out_sc_fp16[g_global] = sc_bits;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Exact Inkling2Loop FP32 Glue Kernels (0 B spill, <= 48 regs, 0 LDL/STL)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 6)
void inkling2_norm_f32_sm86(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ gamma_bf16, // nullptr => unweighted RMSNorm
    float* __restrict__ x_out,
    uint32_t dim,
    float eps
) {
    // grid=(B), block=256
    __shared__ float sm_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xb = x_in + static_cast<uint64_t>(b) * dim;
    float* yb = x_out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = xb[i];
        ss += v * v;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    if (lane == 0u) sm_w[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
        sm_w[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm_w[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float g = (gamma_bf16 != nullptr) ? bf16_bits_to_f32_dev(gamma_bf16[i]) : 1.0f;
        yb[i] = xb[i] * inv * g;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_embed_from_bf16_norm_sm86(
    const uint16_t* __restrict__ rows_bf16,
    const uint16_t* __restrict__ embed_norm_bf16,
    float* __restrict__ h_out,
    uint32_t dim,
    float eps
) {
    // grid=(B), block=256. Each row b reads [b * dim .. (b+1)*dim - 1]
    __shared__ float sm_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* rb = rows_bf16 + static_cast<uint64_t>(b) * dim;
    float* yb = h_out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = bf16_bits_to_f32_dev(rb[i]);
        ss += v * v;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    if (lane == 0u) sm_w[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
        sm_w[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm_w[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        yb[i] = bf16_bits_to_f32_dev(rb[i]) * inv * bf16_bits_to_f32_dev(embed_norm_bf16[i]);
    }
}

__global__ __launch_bounds__(128, 10)
void inkling2_h4_split16_f32_sm86(
    const float* __restrict__ x_in,
    __half* __restrict__ a_hi_f16,
    __half* __restrict__ a_lo_f16,
    uint32_t B,
    uint32_t dim
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t g = blockIdx.x * 16u + (tid >> 3);
    const uint32_t b = blockIdx.y;
    const uint32_t n_grp32 = dim >> 5;
    if (b >= B || g >= n_grp32) return;
    const uint32_t sub = tid & 7u;
    const uint64_t base = static_cast<uint64_t>(b) * dim + g * 32u + sub * 4u;

    const float a0 = x_in[base + 0u], a1 = x_in[base + 1u];
    const float a2 = x_in[base + 2u], a3 = x_in[base + 3u];
    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);

    const __half h0 = __float2half_rn(t0), h1 = __float2half_rn(t1);
    const __half h2 = __float2half_rn(t2), h3 = __float2half_rn(t3);
    a_hi_f16[base + 0u] = h0; a_hi_f16[base + 1u] = h1;
    a_hi_f16[base + 2u] = h2; a_hi_f16[base + 3u] = h3;
    a_lo_f16[base + 0u] = __float2half_rn(t0 - __half2float(h0));
    a_lo_f16[base + 1u] = __float2half_rn(t1 - __half2float(h1));
    a_lo_f16[base + 2u] = __float2half_rn(t2 - __half2float(h2));
    a_lo_f16[base + 3u] = __float2half_rn(t3 - __half2float(h3));
}

__global__ __launch_bounds__(256, 6)
void inkling2_attn_res_exact_sm86(
    const float* __restrict__ block_states_b_s_d, // [n_prev_blocks, B, dim]
    const float* __restrict__ partial_b_d,        // [B, dim]
    const float* __restrict__ queries_q_d,        // [num_q, dim] F32
    float* __restrict__ out_b_q_d,                // [B, num_q, dim]
    uint32_t n_prev_blocks,
    uint32_t num_q,
    uint32_t B,
    uint32_t dim,
    float eps
) {
    // grid = (B, num_q), block = 256. Matches Inkling2LoopBlockAttentionResidual & MessageAttentionResidual
    __shared__ float sm_w[8];
    __shared__ float sm_inv_rms[8];
    __shared__ float sm_prob[8];
    const uint32_t b = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    const uint32_t n_src = min(n_prev_blocks + 1u, 8u);
    const float scale_q = rsqrtf(static_cast<float>(dim));

    for (uint32_t s = 0u; s < n_src; ++s) {
        const float* xs = (s < n_prev_blocks)
            ? (block_states_b_s_d + (static_cast<uint64_t>(s) * B + b) * dim)
            : (partial_b_d + static_cast<uint64_t>(b) * dim);
        float ss = 0.0f, dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = xs[i];
            ss += x * x;
            dot += x * queries_q_d[static_cast<uint64_t>(q) * dim + i];
        }
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, st);
            dot += __shfl_xor_sync(0xffffffffu, dot, st);
        }
        if (lane == 0u) sm_w[wid] = ss;
        __syncthreads();
        const float inv = (tid == 0u)
            ? rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps)
            : 0.0f;
        if (lane == 0u) sm_w[wid] = dot;
        __syncthreads();
        if (tid == 0u) {
            const float dsum = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
            sm_inv_rms[s] = inv;
            sm_prob[s] = dsum * inv * scale_q;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint32_t s = 0u; s < n_src; ++s) mx = fmaxf(mx, sm_prob[s]);
        float lsum = 0.0f;
        for (uint32_t s = 0u; s < n_src; ++s) {
            const float p = expf(sm_prob[s] - mx);
            sm_prob[s] = p;
            lsum += p;
        }
        const float inv_l = 1.0f / fmaxf(lsum, 1.0e-12f);
        for (uint32_t s = 0u; s < n_src; ++s) sm_prob[s] *= inv_l;
    }
    __syncthreads();

    float* dst = out_b_q_d + (static_cast<uint64_t>(b) * num_q + q) * dim;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < n_src; ++s) {
            const float* xs = (s < n_prev_blocks)
                ? (block_states_b_s_d + (static_cast<uint64_t>(s) * B + b) * dim)
                : (partial_b_d + static_cast<uint64_t>(b) * dim);
            acc += sm_prob[s] * (xs[i] * sm_inv_rms[s]);
        }
        dst[i] = acc;
    }
}

__global__ __launch_bounds__(128, 8)
void inkling2_msg_gate_fused_sm86(
    const float* __restrict__ h_in,         // [B, dim]
    const float* __restrict__ msg_in,       // [B, dim]
    const uint16_t* __restrict__ down_bf16, // [64, 2*dim]
    const uint16_t* __restrict__ f_bf16,    // [dim, 64]
    const uint16_t* __restrict__ m_bf16,    // [dim, 64]
    float* __restrict__ h_out,              // [B, dim]
    float* __restrict__ latent_tmp,         // [B, 64] (part 1 writes, or compute directly if 2-stage)
    uint32_t dim,
    float eps,
    float msg_beta,
    uint32_t stage // 0 = down_proj, 1 = apply gates
) {
    // stage 0: grid=(64, B), block=128 (computes 1 row of down_proj over norm(h), norm(msg))
    // stage 1: grid=(div_up(dim, 128), B), block=128
    const uint32_t tid = threadIdx.x;
    if (stage == 0u) {
        __shared__ float sm_w[4];
        __shared__ float sm_rms[2];
        const uint32_t r = blockIdx.x;
        const uint32_t b = blockIdx.y;
        const float* hb = h_in + static_cast<uint64_t>(b) * dim;
        const float* mb = msg_in + static_cast<uint64_t>(b) * dim;
        float sh = 0.0f, sm = 0.0f;
        for (uint32_t i = tid; i < dim; i += 128u) {
            const float hv = hb[i], mv = mb[i];
            sh += hv * hv;
            sm += mv * mv;
        }
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            sh += __shfl_xor_sync(0xffffffffu, sh, st);
            sm += __shfl_xor_sync(0xffffffffu, sm, st);
        }
        const uint32_t lane = tid & 31u, wid = tid >> 5;
        if (lane == 0u) sm_w[wid] = sh;
        __syncthreads();
        if (tid == 0u) sm_rms[0] = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3])) / static_cast<float>(dim) + eps);
        if (lane == 0u) sm_w[wid] = sm;
        __syncthreads();
        if (tid == 0u) sm_rms[1] = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3])) / static_cast<float>(dim) + eps);
        __syncthreads();
        const float rh = sm_rms[0], rm = sm_rms[1];
        const uint16_t* wr = down_bf16 + static_cast<uint64_t>(r) * (2u * dim);
        float acc = 0.0f;
        for (uint32_t i = tid; i < dim; i += 128u) {
            acc += (hb[i] * rh) * bf16_bits_to_f32_dev(wr[i]);
            acc += (mb[i] * rm) * bf16_bits_to_f32_dev(wr[dim + i]);
        }
        const float tot = tree_reduce_128_sm86(acc, sm_w);
        if (tid == 0u) latent_tmp[static_cast<uint64_t>(b) * 64u + r] = tot;
    } else {
        __shared__ float sm_lat[64];
        const uint32_t b = blockIdx.y;
        const uint32_t d = blockIdx.x * 128u + tid;
        if (tid < 64u) sm_lat[tid] = latent_tmp[static_cast<uint64_t>(b) * 64u + tid];
        __syncthreads();
        if (d >= dim) return;
        const uint16_t* rf = f_bf16 + static_cast<uint64_t>(d) * 64u;
        const uint16_t* rm = m_bf16 + static_cast<uint64_t>(d) * 64u;
        float fg = 0.0f, mg = 0.0f;
#pragma unroll 4
        for (uint32_t j = 0u; j < 64u; ++j) {
            const float z = sm_lat[j];
            fg += bf16_bits_to_f32_dev(rf[j]) * z;
            mg += bf16_bits_to_f32_dev(rm[j]) * z;
        }
        const float f_act = tanhf(fg);
        const float m_act = tanhf(mg);
        const uint64_t idx = static_cast<uint64_t>(b) * dim + d;
        const float h_val = h_in[idx];
        const float m_val = msg_in[idx];
        const float mixed = (1.0f - f_act) * h_val + m_act * m_val;
        h_out[idx] = (1.0f - msg_beta) * h_val + msg_beta * mixed;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_sconv_static_b_sm86(
    float* __restrict__ x_io,           // [B, dim]
    float* __restrict__ conv_ring,      // [B, 3, dim]
    const uint16_t* __restrict__ w_bf16,// [dim, 4]
    uint32_t B,
    uint32_t dim,
    float res_inv_sqrt
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B || d >= dim) return;
    float* ring = conv_ring + static_cast<uint64_t>(b) * 3u * dim;
    const float h0 = ring[0u * dim + d];
    const float h1 = ring[1u * dim + d];
    const float h2 = ring[2u * dim + d];
    const float x = x_io[static_cast<uint64_t>(b) * dim + d];
    const uint2 wv = *reinterpret_cast<const uint2*>(&w_bf16[d * 4u]);
    const float w0 = bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x));
    const float w1 = bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16));
    const float w2 = bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y));
    const float w3 = bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16));
    const float c = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
    ring[0u * dim + d] = h1;
    ring[1u * dim + d] = h2;
    ring[2u * dim + d] = x;
    x_io[static_cast<uint64_t>(b) * dim + d] = (x + c) * res_inv_sqrt;
}

__global__ __launch_bounds__(128, 8)
void inkling2_dyn_sconv_proj_sm86(
    const float* __restrict__ dyn_in,      // [B, 2304]
    const uint16_t* __restrict__ w_proj,   // [32, 2304]
    float* __restrict__ out_dw,            // [B, 32]
    uint32_t dim
) {
    // grid=(32, B), block=128
    __shared__ float sm_w[4];
    const uint32_t r = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* x = dyn_in + static_cast<uint64_t>(b) * dim;
    const uint16_t* wr = w_proj + static_cast<uint64_t>(r) * dim;
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) acc += bf16_bits_to_f32_dev(wr[i]) * x[i];
    const float tot = tree_reduce_128_sm86(acc, sm_w);
    if (tid == 0u) out_dw[static_cast<uint64_t>(b) * 32u + r] = tot;
}

__global__ __launch_bounds__(256, 6)
void inkling2_sconv_dynamic_k4_sm86(
    float* __restrict__ x_io,               // [B, 1024]
    float* __restrict__ conv_ring,          // [B, 3, 1024] (oldest=0 .. newest=2)
    const uint16_t* __restrict__ static_w,  // [4, 1024] BF16 (lag 0 = cur, 1,2,3 = past)
    const float* __restrict__ dyn_w,        // [B, 32] (8 heads x 4 lags)
    uint32_t B,
    uint32_t dim
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B || d >= dim) return;
    const uint32_t h = d >> 7; // KV head 0..7
    const float* dw = dyn_w + static_cast<uint64_t>(b) * 32u + h * 4u;
    float* ring = conv_ring + static_cast<uint64_t>(b) * 3u * dim;
    const float h_m3 = ring[0u * dim + d];
    const float h_m2 = ring[1u * dim + d];
    const float h_m1 = ring[2u * dim + d];
    const float x = x_io[static_cast<uint64_t>(b) * dim + d];

    const float w_lag0 = bf16_bits_to_f32_dev(static_w[0u * dim + d]) + dw[0];
    const float w_lag1 = bf16_bits_to_f32_dev(static_w[1u * dim + d]) + dw[1];
    const float w_lag2 = bf16_bits_to_f32_dev(static_w[2u * dim + d]) + dw[2];
    const float w_lag3 = bf16_bits_to_f32_dev(static_w[3u * dim + d]) + dw[3];

    const float c = w_lag0 * x + w_lag1 * h_m1 + w_lag2 * h_m2 + w_lag3 * h_m3;
    ring[0u * dim + d] = h_m2;
    ring[1u * dim + d] = h_m1;
    ring[2u * dim + d] = x;
    x_io[static_cast<uint64_t>(b) * dim + d] = (x + c) * (1.0f / 3.0f);
}

__global__ __launch_bounds__(128, 10)
void inkling2_qkv_norm_kv_write_sm86(
    float* __restrict__ q_io,               // [B, 3072]
    const uint16_t* __restrict__ q_sc_bf16, // [24, 128]
    float* __restrict__ k_io,               // [B, 1024]
    float* __restrict__ v_io,               // [B, 1024] -> gets Unweighted RMSNorm!
    float* __restrict__ rel_io,             // [B, 384]
    const uint16_t* __restrict__ r_sc_bf16, // [24, 16]
    uint16_t* __restrict__ kv_cache_bf16,   // [B_stride, cache_slots, 2, 1024] (optional nullptr)
    uint32_t B,
    uint32_t seq_pos,
    uint32_t cache_slots,
    uint32_t apply_log_scale,
    float* __restrict__ kv_cache_f32 = nullptr,
    const uint32_t* __restrict__ d_seq_pos_ptr = nullptr,
    uint32_t kv_f32_slots = 0u
) {
    // grid = (32, B), block = 128. Blocks 0..23 handle Q+Rel head h; blocks 24..31 handle K+V head kvh.
    // Strict non-FMA __fmul_rn for clip scaling + fused FP32 KV write eliminating separate launch.
    __shared__ float sm_w[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t bidx = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B) return;

    const uint32_t pos = (d_seq_pos_ptr != nullptr) ? *d_seq_pos_ptr : seq_pos;
    const float pos_ratio = fmaxf(static_cast<float>(pos + 1u) / LOG_SCALE_N_FLOOR, 1.0f);
    const float log_sc = (apply_log_scale != 0u) ? (1.0f + LOG_SCALE_ALPHA * logf(pos_ratio)) : 1.0f;

    if (bidx < N_Q_HEADS) {
        const uint32_t h = bidx;
        float* qb = q_io + static_cast<uint64_t>(b) * Q_DIM + h * HEAD_DIM;
        float qv = qb[tid] * bf16_bits_to_f32_dev(q_sc_bf16[h * HEAD_DIM + tid]);
        const float ss = tree_reduce_128_sm86(qv * qv, sm_w);
        const float nrm = sqrtf(ss);
        const float clip_sc = fminf(1.0f, static_cast<float>(QK_L2_CLIP_THRESH) / (nrm + 1.0e-6f));
        qb[tid] = __fmul_rn(__fmul_rn(qv, clip_sc), log_sc);

        if (tid < D_REL) {
            float* rb = rel_io + static_cast<uint64_t>(b) * REL_DIM + h * D_REL;
            float rv = rb[tid] * bf16_bits_to_f32_dev(r_sc_bf16[h * D_REL + tid]);
            float rss = rv * rv;
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) rss += __shfl_xor_sync(0x0000FFFFu, rss, st);
            const float rnrm = sqrtf(rss);
            const float r_clip = fminf(1.0f, static_cast<float>(REL_L2_CLIP_THRESH) / (rnrm + 1.0e-6f));
            rb[tid] = __fmul_rn(__fmul_rn(rv, r_clip), log_sc);
        }
    } else if (bidx < (N_Q_HEADS + N_KV_HEADS)) {
        const uint32_t kvh = bidx - N_Q_HEADS;
        float* kb = k_io + static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM;
        float* vb = v_io + static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM;
        const float kv = kb[tid];
        const float vv = vb[tid];
        const float k_ss = tree_reduce_128_sm86(kv * kv, sm_w);
        __syncthreads();
        const float v_ss = tree_reduce_128_sm86(vv * vv, sm_w);
        const float k_clip = fminf(1.0f, static_cast<float>(QK_L2_CLIP_THRESH) / (sqrtf(k_ss) + 1.0e-6f));
        const float v_inv = rsqrtf(v_ss / static_cast<float>(HEAD_DIM) + 1.0e-6f);
        const float k_out = __fmul_rn(kv, k_clip);
        const float v_out = __fmul_rn(vv, v_inv);
        kb[tid] = k_out;
        vb[tid] = v_out;

        if (kv_cache_f32 != nullptr && kv_f32_slots > 0u) {
            const uint32_t slot = pos % kv_f32_slots;
            const uint64_t b_stride = static_cast<uint64_t>(kv_f32_slots) * KV_DIM * 2u;
            const uint64_t off = static_cast<uint64_t>(b) * b_stride + static_cast<uint64_t>(slot) * (KV_DIM * 2u);
            kv_cache_f32[off + kvh * HEAD_DIM + tid] = k_out;
            kv_cache_f32[off + KV_DIM + kvh * HEAD_DIM + tid] = v_out;
        }
        if (kv_cache_bf16 != nullptr && cache_slots > 0u) {
            const uint32_t slot = pos % cache_slots;
            const uint64_t b_stride = static_cast<uint64_t>(cache_slots) * KV_DIM * 2u;
            const uint64_t off = static_cast<uint64_t>(b) * b_stride + static_cast<uint64_t>(slot) * (KV_DIM * 2u);
            kv_cache_bf16[off + kvh * HEAD_DIM + tid] = f32_to_bf16_bits_dev(k_out);
            kv_cache_bf16[off + KV_DIM + kvh * HEAD_DIM + tid] = f32_to_bf16_bits_dev(v_out);
        }
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_vec_add2_copy_sm86(
    float* __restrict__ cur_io,
    float* __restrict__ res_io,
    uint32_t n_elem
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_elem) return;
    const float v = cur_io[i] + res_io[i];
    cur_io[i] = v;
    res_io[i] = v;
}

__global__ __launch_bounds__(256, 6)
void inkling2_vec_add2_pair_sm86(
    const float* a,
    const float* __restrict__ b,
    float* out1,
    float* out2,
    uint32_t n_elem
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_elem) return;
    const float v = a[i] + b[i];
    out1[i] = v;
    out2[i] = v;
}

__global__ __launch_bounds__(128, 8)
void inkling2_sink_proj_sm86(
    const float* __restrict__ h_norm,       // [B, 2304]
    const uint16_t* __restrict__ w_bf16,    // [24, 2304]
    float* __restrict__ out_sinks_f32,      // [B, 24]
    uint32_t dim
) {
    // grid = (24, B), block = 128
    __shared__ float sm_w[4];
    const uint32_t qh = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* xb = h_norm + static_cast<uint64_t>(b) * dim;
    const uint16_t* wr = w_bf16 + static_cast<uint64_t>(qh) * dim;
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) acc += bf16_bits_to_f32_dev(wr[i]) * xb[i];
    const float tot = tree_reduce_128_sm86(acc, sm_w);
    if (tid == 0u) out_sinks_f32[static_cast<uint64_t>(b) * N_Q_HEADS + qh] = tot;
}

__global__ __launch_bounds__(128, 10)
void inkling2_attn_relbias_sink_split_sm86(
    const float* __restrict__ q_head,         // [B, 24, 128]
    const float* __restrict__ rel_head,       // [B, 24, 16]
    const float* __restrict__ sinks_f32,      // [B, 24]
    const uint16_t* __restrict__ kv_cache_bf16,// [B_stride, cache_slots, 2, 1024]
    const uint16_t* __restrict__ rel_proj_t,  // [1024, 16] BF16 (pre-transposed!)
    float* __restrict__ partial_out,          // [B, 24, split_cnt, 128]
    float* __restrict__ partial_m,            // [B, 24, split_cnt]
    float* __restrict__ partial_l,            // [B, 24, split_cnt]
    uint32_t seq_pos,
    uint32_t win_len,
    uint32_t cache_slots,
    uint32_t split_cnt
) {
    // grid = (24, split_cnt, B), block = 128
    __shared__ float sm_w[4];
    const uint32_t qh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t d = threadIdx.x;
    const uint32_t kvh = qh / GQA_GROUP;

    const uint32_t t_end = seq_pos + 1u;
    const uint32_t t_begin = (win_len > 0u && t_end > win_len) ? (t_end - win_len) : 0u;
    const uint32_t span = t_end - t_begin;
    const uint32_t per = (span + split_cnt - 1u) / split_cnt;
    const uint32_t lo = t_begin + sp * per;
    const uint32_t hi = min(t_end, lo + per);

    const float qd = q_head[static_cast<uint64_t>(b) * Q_DIM + qh * HEAD_DIM + d] * 0.08838834764831845f;
    float m_max = (sp == 0u && sinks_f32 != nullptr) ? sinks_f32[static_cast<uint64_t>(b) * N_Q_HEADS + qh] : -INFINITY;
    float l_sum = (sp == 0u && sinks_f32 != nullptr) ? 1.0f : 0.0f;
    float acc_v = 0.0f;
    const uint64_t b_stride = static_cast<uint64_t>(cache_slots) * (KV_DIM * 2u);
    const uint16_t* kv_b = kv_cache_bf16 + static_cast<uint64_t>(b) * b_stride;

    for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t slot = t % cache_slots;
        const uint64_t base_t = static_cast<uint64_t>(slot) * (KV_DIM * 2u);
        const float kd = bf16_bits_to_f32_dev(kv_b[base_t + kvh * HEAD_DIM + d]);
        float score = tree_reduce_128_sm86(qd * kd, sm_w);
        __syncthreads();
        const uint32_t dist = seq_pos - t;
        float rb = 0.0f;
        if (dist < REL_EXTENT && d < D_REL) {
            rb = rel_head[static_cast<uint64_t>(b) * REL_DIM + qh * D_REL + d] *
                 bf16_bits_to_f32_dev(rel_proj_t[static_cast<uint64_t>(dist) * D_REL + d]);
        }
        float rb_sum = rb;
#pragma unroll
        for (int st = 1; st <= 8; st <<= 1) rb_sum += __shfl_xor_sync(0xffffffffu, rb_sum, st);
        // Only lanes 0..15 carry D_REL; broadcast lane 0 across warp 0, then sm_w[0]
        if (d == 0u) sm_w[0] = rb_sum;
        __syncthreads();
        score += sm_w[0];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float p_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p_cur = expf(score - m_new);
        const float vd = bf16_bits_to_f32_dev(kv_b[base_t + KV_DIM + kvh * HEAD_DIM + d]);
        acc_v = acc_v * p_old + p_cur * vd;
        l_sum = l_sum * p_old + p_cur;
        m_max = m_new;
    }

    const uint64_t idx_sp = (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * split_cnt + sp;
    partial_out[idx_sp * HEAD_DIM + d] = acc_v;
    if (d == 0u) {
        partial_m[idx_sp] = m_max;
        partial_l[idx_sp] = l_sum;
    }
}

__global__ __launch_bounds__(128, 10)
void inkling2_attn_merge_gate_sm86(
    const float* __restrict__ partial_out, // [B, 24, split_cnt, 128]
    const float* __restrict__ partial_m,   // [B, 24, split_cnt]
    const float* __restrict__ partial_l,   // [B, 24, split_cnt]
    const float* __restrict__ attn_gate,   // [B, 3072]
    float* __restrict__ merged_out_f32,    // [B, 3072]
    uint32_t split_cnt
) {
    // grid = (24, B), block = 128
    const uint32_t qh = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint64_t base_q = (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * split_cnt;
    float m_max = -INFINITY;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) m_max = fmaxf(m_max, partial_m[base_q + sp]);
    double num = 0.0, den = 0.0;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) {
        const float l = partial_l[base_q + sp];
        if (l > 0.0f) {
            const double w = static_cast<double>(expf(partial_m[base_q + sp] - m_max));
            num += static_cast<double>(partial_out[(base_q + sp) * HEAD_DIM + d]) * w;
            den += static_cast<double>(l) * w;
        }
    }
    float val = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
    const uint64_t out_idx = static_cast<uint64_t>(b) * Q_DIM + qh * HEAD_DIM + d;
    if (attn_gate != nullptr) {
        const float g = attn_gate[out_idx];
        val *= (1.0f / (1.0f + expf(-g)));
    }
    merged_out_f32[out_idx] = val;
}

__global__ __launch_bounds__(128, 10)
void inkling2_f32_to_bf16_sm86(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst_bf16,
    uint32_t n_elem
) {
    const uint32_t i = blockIdx.x * 128u + threadIdx.x;
    if (i < n_elem) dst_bf16[i] = f32_to_bf16_bits_dev(src[i]);
}

__global__ __launch_bounds__(128, 10)
void inkling2_swiglu_softcap_sm86(
    const float* __restrict__ gate_up, // [B, 2*inter]
    float* __restrict__ mid_out,       // [B, inter]
    uint32_t B,
    uint32_t inter_dim
) {
    const uint32_t d = blockIdx.x * 128u + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B || d >= inter_dim) return;
    const uint64_t base = static_cast<uint64_t>(b) * (2u * inter_dim);
    mid_out[static_cast<uint64_t>(b) * inter_dim + d] =
        softcapped_swiglu_dev(gate_up[base + d], gate_up[base + inter_dim + d]);
}

__global__ __launch_bounds__(128, 10)
void inkling2_moe_router_exact_sm86(
    const float* __restrict__ x_in,          // [B, 2304]
    const uint16_t* __restrict__ router_bf16,// [128, 2304]
    const float* __restrict__ bias_f32,      // [128]
    const uint32_t* __restrict__ hot_mask,   // [4] bitmask
    uint32_t* __restrict__ out_ids,          // [B, 8]
    float* __restrict__ out_weights,         // [B, 8]
    uint32_t* __restrict__ out_cold_bitmap,  // [B, 4] or [4] OR-combined
    uint32_t dim,
    float route_scale
) {
    // grid = (B), block = 128 (matches exact PyTorch sigmoid BEFORE +bias, normalize original sigmoid!)
    __shared__ float sm_sig[N_EXPERTS];
    __shared__ float sm_sel[N_EXPERTS];
    __shared__ uint8_t sm_used[N_EXPERTS];
    const uint32_t e = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const float* xb = x_in + static_cast<uint64_t>(b) * dim;
    const uint16_t* w_row = router_bf16 + static_cast<uint64_t>(e) * dim;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) acc += bf16_bits_to_f32_dev(w_row[i]) * xb[i];
    const float sig = 1.0f / (1.0f + expf(-acc));
    sm_sig[e] = sig;
    sm_sel[e] = sig + ((bias_f32 != nullptr) ? bias_f32[e] : 0.0f);
    sm_used[e] = 0u;
    __syncthreads();

    if (e == 0u) {
        uint32_t cold_bits[4] = {0u, 0u, 0u, 0u};
        float wsum = 0.0f;
        uint32_t* dst_id = out_ids + static_cast<uint64_t>(b) * TOP_K_EXPERTS;
        float* dst_w = out_weights + static_cast<uint64_t>(b) * TOP_K_EXPERTS;
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
            float best = -INFINITY;
            uint32_t best_id = 0u;
            for (uint32_t c = 0u; c < N_EXPERTS; ++c) {
                if (sm_used[c] == 0u && sm_sel[c] > best) {
                    best = sm_sel[c];
                    best_id = c;
                }
            }
            sm_used[best_id] = 1u;
            dst_id[k] = best_id;
            const float w = sm_sig[best_id];
            dst_w[k] = w;
            wsum += w;
            const uint32_t wi = best_id >> 5, bi = best_id & 31u;
            const bool is_hot = (hot_mask != nullptr) && ((hot_mask[wi] >> bi) & 1u);
            if (!is_hot) cold_bits[wi] |= (1u << bi);
        }
        const float inv = route_scale / (wsum + 1.0e-20f);
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) dst_w[k] *= inv;
        if (out_cold_bitmap != nullptr) {
            for (uint32_t w = 0u; w < 4u; ++w) out_cold_bitmap[static_cast<uint64_t>(b) * 4u + w] = cold_bits[w];
        }
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_vec_accum_sm86(
    float* __restrict__ accum_io,
    const float* __restrict__ add_vec,
    float scale,
    uint32_t n_elem,
    uint32_t zero_first
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_elem) {
        const float base = (zero_first != 0u) ? 0.0f : accum_io[i];
        accum_io[i] = base + scale * add_vec[i];
    }
}

struct alignas(16) HotExpBatch8 {
    const uint8_t* w13_p[8];
    const uint16_t* w13_s[8];
    const uint8_t* w2_p[8];
    const uint16_t* w2_s[8];
    float weights[8];
    uint32_t count;
};

struct alignas(16) HotExpBatch16 {
    const uint8_t* w13_p[16];
    const uint16_t* w13_s[16];
    const uint8_t* w2_p[16];
    const uint16_t* w2_s[16];
    uint32_t count;
};

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w13_batch8_sm86(
    HotExpBatch8 hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ gu_out, // [count, 2*MOE_INTER]
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    // grid = (out_dim, count), block = 128
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count || r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* rp = hb.w13_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = hb.w13_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = tid; sg < n_grp32; sg += 128u) {
        const uint32_t g = sg >> 2;
        const uint32_t s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
        const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + sg * 32u);
        const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + sg * 32u);
        const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + sg * 32u);
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            ih = dp4a_s32_dev(ih, u_lo, xh32[bi * 2 + 0]);
            im = dp4a_s32_dev(im, u_lo, xm32[bi * 2 + 0]);
            il = dp4a_s32_dev(il, u_lo, xl32[bi * 2 + 0]);
            ih = dp4a_s32_dev(ih, u_hi, xh32[bi * 2 + 1]);
            im = dp4a_s32_dev(im, u_hi, xm32[bi * 2 + 1]);
            il = dp4a_s32_dev(il, u_hi, xl32[bi * 2 + 1]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(x_sumq[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * x_sc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const float out_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
    if (tid == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = out_v;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w2_batch8_sm86(
    HotExpBatch8 hb,
    const int8_t* __restrict__ m_hi,   // [count, MOE_INTER]
    const int8_t* __restrict__ m_md,
    const int8_t* __restrict__ m_lo,
    const float* __restrict__ m_sc,    // [count, MOE_INTER/32]
    const int32_t* __restrict__ m_sumq,
    float* __restrict__ y_batch_out,   // [count, HIDDEN_SIZE]
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count || r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* rp = hb.w2_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = hb.w2_s[e] + static_cast<uint64_t>(r) * n_grp128;
    const int8_t* xh = m_hi + static_cast<uint64_t>(e) * in_dim;
    const int8_t* xm = m_md + static_cast<uint64_t>(e) * in_dim;
    const int8_t* xl = m_lo + static_cast<uint64_t>(e) * in_dim;
    const float* xsc = m_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = m_sumq + static_cast<uint64_t>(e) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = tid; sg < n_grp32; sg += 128u) {
        const uint32_t g = sg >> 2;
        const uint32_t s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
        const int32_t* xh32 = reinterpret_cast<const int32_t*>(xh + sg * 32u);
        const int32_t* xm32 = reinterpret_cast<const int32_t*>(xm + sg * 32u);
        const int32_t* xl32 = reinterpret_cast<const int32_t*>(xl + sg * 32u);
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            ih = dp4a_s32_dev(ih, u_lo, xh32[bi * 2 + 0]);
            im = dp4a_s32_dev(im, u_lo, xm32[bi * 2 + 0]);
            il = dp4a_s32_dev(il, u_lo, xl32[bi * 2 + 0]);
            ih = dp4a_s32_dev(ih, u_hi, xh32[bi * 2 + 1]);
            im = dp4a_s32_dev(im, u_hi, xm32[bi * 2 + 1]);
            il = dp4a_s32_dev(il, u_hi, xl32[bi * 2 + 1]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const float out_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
    if (tid == 0u) y_batch_out[static_cast<uint64_t>(e) * out_dim + r] = out_v * hb.weights[e];
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_45bpw_batch8_sm86(
    HotExpBatch8 hb,
    uint32_t is_w2,
    const int8_t* __restrict__ a_hi,
    const int8_t* __restrict__ a_md,
    const int8_t* __restrict__ a_lo,
    const float* __restrict__ a_sc,
    const int32_t* __restrict__ a_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count || r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* rw = reinterpret_cast<const uint64_t*>(is_w2 ? hb.w2_p[e] : hb.w13_p[e]) +
                         static_cast<uint64_t>(r) * (n_grp32 * 2u);
    const uint16_t* rs = (is_w2 ? hb.w2_s[e] : hb.w13_s[e]) + static_cast<uint64_t>(r) * n_grp32;
    const uint64_t a_off = is_w2 ? (static_cast<uint64_t>(e) * in_dim) : 0ULL;
    const uint64_t s_off = is_w2 ? (static_cast<uint64_t>(e) * n_grp32) : 0ULL;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(a_hi + a_off);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(a_md + a_off);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(a_lo + a_off);
    const float* xsc = a_sc + s_off;
    const int32_t* xsum = a_sumq + s_off;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = tid; g < n_grp32; g += 128u) {
        uint64_t w0 = rw[2u * g + 0u], w1 = rw[2u * g + 1u];
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, xh32[idx]);
                im = dp4a_s32_dev(im, w4, xm32[idx]);
                il = dp4a_s32_dev(il, w4, xl32[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const float out_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
    if (tid == 0u) y_out[static_cast<uint64_t>(e) * out_dim + r] = out_v * (is_w2 ? hb.weights[e] : 1.0f);
}

__global__ __launch_bounds__(128, 10)
void inkling2_swiglu_h4_q22_batch8_sm86(
    const float* __restrict__ gu_in,   // [count, 2*MOE_INTER]
    int8_t* __restrict__ m_hi,         // [count, MOE_INTER]
    int8_t* __restrict__ m_md,
    int8_t* __restrict__ m_lo,
    float* __restrict__ m_sc,          // [count, MOE_INTER/32]
    int32_t* __restrict__ m_sumq,
    uint32_t inter_dim,
    uint32_t count
) {
    // grid = (div_up(inter_dim/32, 16), count), block = 128
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    const uint32_t e = blockIdx.y;
    const uint32_t n_grp32 = inter_dim >> 5;
    if (e >= count || g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t base_loc = g * 32u + sub * 4u;
    const float* gu = gu_in + static_cast<uint64_t>(e) * (2u * inter_dim);

    const float a0 = softcapped_swiglu_dev(gu[base_loc + 0u], gu[inter_dim + base_loc + 0u]);
    const float a1 = softcapped_swiglu_dev(gu[base_loc + 1u], gu[inter_dim + base_loc + 1u]);
    const float a2 = softcapped_swiglu_dev(gu[base_loc + 2u], gu[inter_dim + base_loc + 2u]);
    const float a3 = softcapped_swiglu_dev(gu[base_loc + 3u], gu[inter_dim + base_loc + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    float amax = fmaxf(fmaxf(fabsf(t0), fabsf(t1)), fmaxf(fabsf(t2), fabsf(t3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);

    int32_t q0, q1, q2, q3;
    uint32_t h0, h1, h2, h3, md0, md1, md2, md3, l0, l1, l2, l3;
    quant22_split_f32_to_s8(t0, sc, q0, h0, md0, l0);
    quant22_split_f32_to_s8(t1, sc, q1, h1, md1, l1);
    quant22_split_f32_to_s8(t2, sc, q2, h2, md2, l2);
    quant22_split_f32_to_s8(t3, sc, q3, h3, md3, l3);
    const uint64_t out_off = static_cast<uint64_t>(e) * inter_dim + base_loc;
    *reinterpret_cast<uint32_t*>(m_hi + out_off) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(m_md + out_off) = md0 | (md1 << 8) | (md2 << 16) | (md3 << 24);
    *reinterpret_cast<uint32_t*>(m_lo + out_off) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);

    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        const uint64_t g_off = static_cast<uint64_t>(e) * n_grp32 + g;
        m_sc[g_off] = sc;
        m_sumq[g_off] = qsum;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_reduce_batch8_sum_sm86(
    const float* __restrict__ y_batch, // [count, HIDDEN_SIZE]
    float* __restrict__ y_out,         // [HIDDEN_SIZE]
    uint32_t dim,
    uint32_t count
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= dim) return;
    float s = y_out[d];
    for (uint32_t e = 0u; e < count; ++e) s += y_batch[static_cast<uint64_t>(e) * dim + d];
    y_out[d] = s;
}

struct alignas(16) BatchWeights16 {
    float w[16];
};

__global__ __launch_bounds__(256, 6)
void inkling2_moe_batch_accum_sm86(
    float* __restrict__ accum_b_d,
    const float* __restrict__ add_b_d,
    BatchWeights16 bw,
    uint32_t B,
    uint32_t dim
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B || d >= dim) return;
    const float s = bw.w[b];
    if (s != 0.0f) {
        const uint64_t idx = static_cast<uint64_t>(b) * dim + d;
        accum_b_d[idx] += s * add_b_d[idx];
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_vec_add2_sm86(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n_elem
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_elem) out[i] = a[i] + b[i];
}

__global__ __launch_bounds__(256, 6)
void inkling2_softcap_vec_sm86(
    float* __restrict__ x_io,
    uint32_t n_elem,
    float softcap
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_elem && softcap > 0.0f) {
        x_io[i] = softcap * tanhf(x_io[i] / softcap);
    }
}

// ----------------------------------------------------------------------------
// 3. Coalesced Warp-Per-Row (4-Warp) & Batch-16 Multi-Expert Speed Kernels
// ----------------------------------------------------------------------------

// Coalesced Router Stage 1: grid=(32, B), block=128 (4 experts/block, 1 warp/expert, SMEM x)
__global__ __launch_bounds__(128, 6)
void inkling2_moe_router_scores_fast_sm86(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ router_bf16,
    float* __restrict__ out_scores,
    uint32_t dim
) {
    __shared__ float sm_x[HIDDEN_SIZE];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b = blockIdx.y;
    const uint32_t e = blockIdx.x * 4u + wid;

    const float* xb = x_in + static_cast<uint64_t>(b) * dim;
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = xb[i];
    __syncthreads();
    if (e >= N_EXPERTS) return;

    const uint16_t* w_row = router_bf16 + static_cast<uint64_t>(e) * dim;
    float acc = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        acc += bf16_bits_to_f32_dev(w_row[i]) * sm_x[i];
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) out_scores[static_cast<uint64_t>(b) * N_EXPERTS + e] = acc;
}

__global__ __launch_bounds__(128, 10)
void inkling2_moe_router_topk_fast_sm86(
    const float* __restrict__ raw_scores,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ hot_mask,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t* __restrict__ out_cold_bitmap,
    float route_scale
) {
    __shared__ float sm_sig[N_EXPERTS];
    __shared__ float sm_sel[N_EXPERTS];
    __shared__ uint8_t sm_used[N_EXPERTS];
    const uint32_t e = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const float sig = 1.0f / (1.0f + expf(-raw_scores[static_cast<uint64_t>(b) * N_EXPERTS + e]));
    sm_sig[e] = sig;
    sm_sel[e] = sig + ((bias_f32 != nullptr) ? bias_f32[e] : 0.0f);
    sm_used[e] = 0u;
    __syncthreads();
    if (e == 0u) {
        uint32_t cold_bits[4] = {0u, 0u, 0u, 0u};
        float wsum = 0.0f;
        uint32_t* dst_id = out_ids + static_cast<uint64_t>(b) * TOP_K_EXPERTS;
        float* dst_w = out_weights + static_cast<uint64_t>(b) * TOP_K_EXPERTS;
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
            float best = -INFINITY;
            uint32_t best_id = 0u;
            for (uint32_t c = 0u; c < N_EXPERTS; ++c) {
                if (sm_used[c] == 0u && sm_sel[c] > best) { best = sm_sel[c]; best_id = c; }
            }
            sm_used[best_id] = 1u;
            dst_id[k] = best_id;
            const float w = sm_sig[best_id];
            dst_w[k] = w;
            wsum += w;
            const uint32_t wi = best_id >> 5, bi = best_id & 31u;
            const bool is_hot = (hot_mask != nullptr) && ((hot_mask[wi] >> bi) & 1u);
            if (!is_hot) cold_bits[wi] |= (1u << bi);
        }
        const float inv = route_scale / (wsum + 1.0e-20f);
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) dst_w[k] *= inv;
        if (out_cold_bitmap != nullptr) {
            for (uint32_t w = 0u; w < 4u; ++w) out_cold_bitmap[static_cast<uint64_t>(b) * 4u + w] = cold_bits[w];
        }
    }
}

__global__ __launch_bounds__(128, 6)
void p223a_pred_stage1_fast_sm86(
    const float* __restrict__ h_in,
    const uint16_t* __restrict__ pred_w1_bf16,
    float* __restrict__ out_hid,
    uint32_t dim
) {
    __shared__ float sm_x[HIDDEN_SIZE];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k = blockIdx.x * 4u + wid;
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = h_in[i];
    __syncthreads();
    if (k >= P223A_PRED_HIDDEN) return;
    const uint16_t* w1_row = pred_w1_bf16 + static_cast<uint64_t>(k) * dim;
    float acc = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) acc += bf16_bits_to_f32_dev(w1_row[i]) * sm_x[i];
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) out_hid[k] = fmaxf(0.0f, acc);
}

__global__ __launch_bounds__(128, 10)
void p223a_pred_stage2_fast_sm86(
    const float* __restrict__ hid_in,
    const uint16_t* __restrict__ pred_w2_bf16,
    const uint32_t* __restrict__ next_hot_mask_u32,
    uint32_t* __restrict__ out_prefetch_cold_bitmap
) {
    __shared__ float sm_h[P223A_PRED_HIDDEN];
    __shared__ float sm_sc[N_EXPERTS];
    const uint32_t k = threadIdx.x;
    sm_h[k] = hid_in[k];
    __syncthreads();
    const uint16_t* w2_row = pred_w2_bf16 + static_cast<uint64_t>(k) * P223A_PRED_HIDDEN;
    float acc = 0.0f;
#pragma unroll 8
    for (uint32_t j = 0u; j < P223A_PRED_HIDDEN; ++j) acc += bf16_bits_to_f32_dev(w2_row[j]) * sm_h[j];
    sm_sc[k] = acc;
    __syncthreads();
    if (k == 0u && out_prefetch_cold_bitmap != nullptr) {
        uint32_t sm_cold[4] = {0u, 0u, 0u, 0u};
        for (uint32_t t = 0u; t < 24u; ++t) {
            float best = -INFINITY;
            uint32_t best_id = 0u;
            for (uint32_t c = 0u; c < N_EXPERTS; ++c) {
                if (sm_sc[c] > best) { best = sm_sc[c]; best_id = c; }
            }
            sm_sc[best_id] = -INFINITY;
            const uint32_t wi = best_id >> 5, bi = best_id & 31u;
            const bool is_hot = (next_hot_mask_u32 != nullptr) && ((next_hot_mask_u32[wi] >> bi) & 1u);
            if (!is_hot) sm_cold[wi] |= (1u << bi);
        }
        for (uint32_t w = 0u; w < 4u; ++w) out_prefetch_cold_bitmap[w] = sm_cold[w];
    }
}

// Fast 4-Warp (1 warp/row, SMEM x, optional softcap, <= 48 regs, 0 spill) 4.5 bpw B=1 GEMV
__global__ __launch_bounds__(128, 11)
void gemv_b1_45bpw_4warp_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[Q_DIM / 4u];
    __shared__ int32_t sm_xm[Q_DIM / 4u];
    __shared__ int32_t sm_xl[Q_DIM / 4u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 4u + wid;
    if (r >= out_dim) return;
    const uint64_t* rw = w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u);
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane; g < n_grp32; g += 32u) {
        uint64_t w0 = rw[2u * g + 0u];
        uint64_t w1 = rw[2u * g + 1u];
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(__ldg(&x_sumq[g]));
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * __ldg(&x_sc[g]));
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane == 0u) {
        y_out[r] = (softcap > 0.0f) ? (softcap * tanhf(lane_acc / softcap)) : lane_acc;
    }
}

__global__ __launch_bounds__(128, 8)
void gemv_b1_bf16_4warp_sm86(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim
) {
    __shared__ float sm_x[Q_DIM];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t i = tid; i < in_dim; i += 128u) sm_x[i] = x_f32[i];
    __syncthreads();
    const uint32_t r = blockIdx.x * 4u + wid;
    if (r >= out_dim) return;
    const uint32_t n_u4 = in_dim >> 3;
    const uint4* rw4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r) * in_dim);
    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_u4; blk += 32u) {
        const uint4 wv = rw4[blk];
        const float4 xf0 = *reinterpret_cast<const float4*>(sm_x + blk * 8u);
        const float4 xf1 = *reinterpret_cast<const float4*>(sm_x + blk * 8u + 4u);
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x))       * xf0.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16)) * xf0.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y))       * xf0.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16)) * xf0.w;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z))       * xf1.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z >> 16)) * xf1.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w))       * xf1.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w >> 16)) * xf1.w;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) y_out[r] = acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w13_4warp_batch8_sm86(
    HotExpBatch8 hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ gu_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = x_sc[tid];
        sm_xsum[tid] = x_sumq[tid];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 4u + wid;
    if (r >= out_dim) return;
    const uint8_t* rp = hb.w13_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = hb.w13_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane; sg < n_grp32; sg += 32u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]);
            im = dp4a_s32_dev(im, u_lo, sm_xm[idx]);
            il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]);
            im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]);
            il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w2_4warp_batch8_sm86(
    HotExpBatch8 hb,
    const int8_t* __restrict__ m_hi,
    const int8_t* __restrict__ m_md,
    const int8_t* __restrict__ m_lo,
    const float* __restrict__ m_sc,
    const int32_t* __restrict__ m_sumq,
    float* __restrict__ y_batch_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MOE_INTER / 4u];
    __shared__ int32_t sm_xm[MOE_INTER / 4u];
    __shared__ int32_t sm_xl[MOE_INTER / 4u];
    __shared__ float   sm_xsc[MOE_INTER / 32u];
    __shared__ int32_t sm_xsum[MOE_INTER / 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(m_hi + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(m_md + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(m_lo + static_cast<uint64_t>(e) * in_dim);
    const float* xsc = m_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = m_sumq + static_cast<uint64_t>(e) * n_grp32;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = xsc[tid];
        sm_xsum[tid] = xsum[tid];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 4u + wid;
    if (r >= out_dim) return;
    const uint8_t* rp = hb.w2_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = hb.w2_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane; sg < n_grp32; sg += 32u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]);
            im = dp4a_s32_dev(im, u_lo, sm_xm[idx]);
            il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]);
            im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]);
            il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane == 0u) y_batch_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc * hb.weights[e];
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_45bpw_4warp_batch8_sm86(
    HotExpBatch8 hb,
    uint32_t is_w2,
    const int8_t* __restrict__ a_hi,
    const int8_t* __restrict__ a_md,
    const int8_t* __restrict__ a_lo,
    const float* __restrict__ a_sc,
    const int32_t* __restrict__ a_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const uint64_t a_off = is_w2 ? (static_cast<uint64_t>(e) * in_dim) : 0ULL;
    const uint64_t s_off = is_w2 ? (static_cast<uint64_t>(e) * n_grp32) : 0ULL;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(a_hi + a_off);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(a_md + a_off);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(a_lo + a_off);
    const float* xsc = a_sc + s_off;
    const int32_t* xsum = a_sumq + s_off;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = xsc[tid];
        sm_xsum[tid] = xsum[tid];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 4u + wid;
    if (r >= out_dim) return;
    const uint64_t* rw = reinterpret_cast<const uint64_t*>(is_w2 ? hb.w2_p[e] : hb.w13_p[e]) +
                         static_cast<uint64_t>(r) * (n_grp32 * 2u);
    const uint16_t* rs = (is_w2 ? hb.w2_s[e] : hb.w13_s[e]) + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane; g < n_grp32; g += 32u) {
        uint64_t w0 = rw[2u * g + 0u], w1 = rw[2u * g + 1u];
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane == 0u) y_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc * (is_w2 ? hb.weights[e] : 1.0f);
}

// Fast 2-step coalesced MessageGate down_proj: 1 block computes rms(h), rms(msg) once, stage 0 uses 16x4 warps
__global__ __launch_bounds__(256, 6)
void inkling2_msg_gate_rms_pair_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msg_in,
    float* __restrict__ out_inv2,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;
    const float* mb = msg_in + static_cast<uint64_t>(b) * dim;
    float sh = 0.0f, sm = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float hv = hb[i], mv = mb[i];
        sh += hv * hv;
        sm += mv * mv;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        sh += __shfl_xor_sync(0xffffffffu, sh, st);
        sm += __shfl_xor_sync(0xffffffffu, sm, st);
    }
    if (lane == 0u) sm_w[wid] = sh;
    __syncthreads();
    const float rh = (tid == 0u) ? rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps) : 0.0f;
    if (lane == 0u) sm_w[wid] = sm;
    __syncthreads();
    if (tid == 0u) {
        const float rm = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps);
        out_inv2[b * 2u + 0u] = rh;
        out_inv2[b * 2u + 1u] = rm;
    }
}

__global__ __launch_bounds__(128, 6)
void inkling2_msg_gate_stage0_fast_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msg_in,
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ inv_rms2,
    float* __restrict__ latent_tmp,
    uint32_t dim
) {
    // grid=(16, B), block=128 (4 rows/block, SMEM cached normed h & msg)
    __shared__ float sm_hn[HIDDEN_SIZE];
    __shared__ float sm_mn[HIDDEN_SIZE];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + wid;
    const float rh = inv_rms2[b * 2u + 0u];
    const float rm = inv_rms2[b * 2u + 1u];
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;
    const float* mb = msg_in + static_cast<uint64_t>(b) * dim;
    for (uint32_t i = tid; i < dim; i += 128u) {
        sm_hn[i] = hb[i] * rh;
        sm_mn[i] = mb[i] * rm;
    }
    __syncthreads();
    if (r >= 64u) return;
    const uint16_t* wr = down_bf16 + static_cast<uint64_t>(r) * (2u * dim);
    float acc = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        acc += sm_hn[i] * bf16_bits_to_f32_dev(wr[i]);
        acc += sm_mn[i] * bf16_bits_to_f32_dev(wr[dim + i]);
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) latent_tmp[static_cast<uint64_t>(b) * 64u + r] = acc;
}

// ----------------------------------------------------------------------------
// 4. Batched Multi-Expert (up to 16 Experts/Launch) B=16 Tensor-Core MoE Kernels
// ----------------------------------------------------------------------------

struct alignas(16) HotExpBatch16W {
    const uint8_t* w13_p[16];
    const uint16_t* w13_s[16];
    const uint8_t* w2_p[16];
    const uint16_t* w2_s[16];
    float w_tok[16][16];
    uint16_t b_mask[16];
    uint32_t count;
};

__global__ __launch_bounds__(128, 11)
void inkling2_b16_3bpw_w13_batch16_mma_sm86(
    HotExpBatch16W hb,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ gu_batch_out, // [count, B, 2*MOE_INTER]
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint16_t bm = hb.b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_planes = hb.w13_p[e];
    const uint16_t* w_sc = hb.w13_s[e];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint8_t* gp = w_planes + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
            uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
            memcpy(&w_p0, gp + s * 4u, 4u);
            memcpy(&w_p1, gp + 16u + s * 4u, 4u);
            memcpy(&w_p2, gp + 32u + s * 4u, 4u);
            uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
            heal_u16_dev(h0, local_sec, local_ded);
            heal_u16_dev(h1, local_sec, local_ded);
            w_p0 = h0 | (h1 << 16);
            w_p2 = ~w_p2;
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
            const uint32_t bit_off = mh * 16u;
            const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu;
            const uint32_t b1 = (w_p1 >> bit_off) & 0xFFFFu;
            const uint32_t b2 = (w_p2 >> bit_off) & 0xFFFFu;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                    (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                    (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* g_e = gu_batch_out + static_cast<uint64_t>(e) * B * out_dim;
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_45bpw_w13_batch16_mma_sm86(
    HotExpBatch16W hb,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ gu_batch_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint16_t bm = hb.b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(hb.w13_p[e]);
    const uint16_t* w_sc = hb.w13_s[e];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* g_e = gu_batch_out + static_cast<uint64_t>(e) * B * out_dim;
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 8)
void inkling2_b16_swiglu_h4_batch16_sm86(
    HotExpBatch16W hb,
    const float* __restrict__ gu_batch,
    __half* __restrict__ a_hi_batch,
    __half* __restrict__ a_lo_batch,
    uint32_t inter_dim,
    uint32_t B
) {
    // grid=(div_up(inter/32, 16), B, count), block=128 (4 lanes/quad perform H4 directly!)
    const uint32_t e = blockIdx.z;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t g = blockIdx.x * 16u + (tid >> 3);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (e >= hb.count || b >= B || g >= n_grp32) return;
    if (((hb.b_mask[e] >> b) & 1u) == 0u) return;

    const uint32_t sub = tid & 7u;
    const uint64_t gu_off = (static_cast<uint64_t>(e) * B + b) * (2u * inter_dim) + g * 32u + sub * 4u;
    const float a0 = softcapped_swiglu_dev(gu_batch[gu_off + 0u], gu_batch[gu_off + inter_dim + 0u]);
    const float a1 = softcapped_swiglu_dev(gu_batch[gu_off + 1u], gu_batch[gu_off + inter_dim + 1u]);
    const float a2 = softcapped_swiglu_dev(gu_batch[gu_off + 2u], gu_batch[gu_off + inter_dim + 2u]);
    const float a3 = softcapped_swiglu_dev(gu_batch[gu_off + 3u], gu_batch[gu_off + inter_dim + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    const uint64_t out_off = (static_cast<uint64_t>(e) * B + b) * inter_dim + g * 32u + sub * 4u;
    const __half h0 = __float2half_rn(t0), h1 = __float2half_rn(t1);
    const __half h2 = __float2half_rn(t2), h3 = __float2half_rn(t3);
    a_hi_batch[out_off + 0u] = h0; a_hi_batch[out_off + 1u] = h1;
    a_hi_batch[out_off + 2u] = h2; a_hi_batch[out_off + 3u] = h3;
    a_lo_batch[out_off + 0u] = __float2half_rn(t0 - __half2float(h0));
    a_lo_batch[out_off + 1u] = __float2half_rn(t1 - __half2float(h1));
    a_lo_batch[out_off + 2u] = __float2half_rn(t2 - __half2float(h2));
    a_lo_batch[out_off + 3u] = __float2half_rn(t3 - __half2float(h3));
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_3bpw_w2_batch16_mma_sm86(
    HotExpBatch16W hb,
    const __half* __restrict__ a_hi_batch,
    const __half* __restrict__ a_lo_batch,
    float* __restrict__ mlp_out_accum, // [B, HIDDEN_SIZE] atomicAdd!
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint16_t bm = hb.b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_planes = hb.w2_p[e];
    const uint16_t* w_sc = hb.w2_s[e];
    const __half* ahi_e = a_hi_batch + static_cast<uint64_t>(e) * B * in_dim;
    const __half* alo_e = a_lo_batch + static_cast<uint64_t>(e) * B * in_dim;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint8_t* gp = w_planes + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
            uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
            memcpy(&w_p0, gp + s * 4u, 4u);
            memcpy(&w_p1, gp + 16u + s * 4u, 4u);
            memcpy(&w_p2, gp + 32u + s * 4u, 4u);
            uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
            heal_u16_dev(h0, local_sec, local_ded);
            heal_u16_dev(h1, local_sec, local_ded);
            w_p0 = h0 | (h1 << 16);
            w_p2 = ~w_p2;
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
            const uint32_t bit_off = mh * 16u;
            const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu;
            const uint32_t b1 = (w_p1 >> bit_off) & 0xFFFFu;
            const uint32_t b2 = (w_p2 >> bit_off) & 0xFFFFu;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                    (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                    (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? ahi_e[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? alo_e[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && hb.w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r0], d0 * hb.w_tok[e][c0]);
    if (r0 < out_dim && c1 < B && hb.w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r0], d1 * hb.w_tok[e][c1]);
    if (r1 < out_dim && c0 < B && hb.w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r1], d2 * hb.w_tok[e][c0]);
    if (r1 < out_dim && c1 < B && hb.w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r1], d3 * hb.w_tok[e][c1]);
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && hb.w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r0], d4 * hb.w_tok[e][c0 + 8u]);
        if (r0 < out_dim && (c1 + 8u) < B && hb.w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r0], d5 * hb.w_tok[e][c1 + 8u]);
        if (r1 < out_dim && (c0 + 8u) < B && hb.w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r1], d6 * hb.w_tok[e][c0 + 8u]);
        if (r1 < out_dim && (c1 + 8u) < B && hb.w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r1], d7 * hb.w_tok[e][c1 + 8u]);
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_45bpw_w2_batch16_mma_sm86(
    HotExpBatch16W hb,
    const __half* __restrict__ a_hi_batch,
    const __half* __restrict__ a_lo_batch,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= hb.count) return;
    const uint16_t bm = hb.b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(hb.w2_p[e]);
    const uint16_t* w_sc = hb.w2_s[e];
    const __half* ahi_e = a_hi_batch + static_cast<uint64_t>(e) * B * in_dim;
    const __half* alo_e = a_lo_batch + static_cast<uint64_t>(e) * B * in_dim;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh];
            heal_w64_dev(w64, local_sec, local_ded);
            const float sc = fp16_bits_to_f32_dev(w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int32_t sv = (static_cast<int32_t>((w64 >> (k * 4)) & 0xFULL) << 28) >> 28;
                sm_w[mr][mh * 16u + static_cast<uint32_t>(k)] = __float2half_rn(static_cast<float>(sv) * sc);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) sm_w[mr][mh * 16u + static_cast<uint32_t>(k)] = __float2half_rn(0.0f);
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? ahi_e[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? alo_e[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[gid][k0])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[gid][k0 + 1u])) << 16);
                const uint32_t b1h = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[gid][k1])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[gid][k1 + 1u])) << 16);
                mma_m16n8k16_f16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[gid][k0])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[gid][k0 + 1u])) << 16);
                const uint32_t b1l = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[gid][k1])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[gid][k1 + 1u])) << 16);
                mma_m16n8k16_f16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[c2][k0])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[c2][k0 + 1u])) << 16);
                const uint32_t b3h = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[c2][k1])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_ahi[c2][k1 + 1u])) << 16);
                mma_m16n8k16_f16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[c2][k0])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[c2][k0 + 1u])) << 16);
                const uint32_t b3l = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[c2][k1])) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_alo[c2][k1 + 1u])) << 16);
                mma_m16n8k16_f16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && hb.w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r0], d0 * hb.w_tok[e][c0]);
    if (r0 < out_dim && c1 < B && hb.w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r0], d1 * hb.w_tok[e][c1]);
    if (r1 < out_dim && c0 < B && hb.w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r1], d2 * hb.w_tok[e][c0]);
    if (r1 < out_dim && c1 < B && hb.w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r1], d3 * hb.w_tok[e][c1]);
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && hb.w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r0], d4 * hb.w_tok[e][c0 + 8u]);
        if (r0 < out_dim && (c1 + 8u) < B && hb.w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r0], d5 * hb.w_tok[e][c1 + 8u]);
        if (r1 < out_dim && (c0 + 8u) < B && hb.w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r1], d6 * hb.w_tok[e][c0 + 8u]);
        if (r1 < out_dim && (c1 + 8u) < B && hb.w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r1], d7 * hb.w_tok[e][c1 + 8u]);
    }
}

// ----------------------------------------------------------------------------
// 5. Low-Sync Async Batch & 8-Lane/4-Lane Zero-Idle Speed Kernels
// ----------------------------------------------------------------------------

struct alignas(16) LayerHotEntry {
    const uint8_t* w13_p;
    const uint16_t* w13_s;
    const uint8_t* w2_p;
    const uint16_t* w2_s;
};

struct alignas(16) PinRoutePacket {
    uint32_t cold_cnt;
    uint32_t hot_cnt;
    uint32_t eids[8];
    float ews[8];
    uint32_t pred_bm[4];
};

struct alignas(16) HotExpBatch64W {
    const uint8_t* w13_p[64];
    const uint16_t* w13_s[64];
    const uint8_t* w2_p[64];
    const uint16_t* w2_s[64];
    float w_tok[64][16];
    uint16_t b_mask[64];
    uint32_t count;
};

__global__ __launch_bounds__(128, 11)
void prepare_hot_batch8_sm86(
    const uint32_t* __restrict__ d_exp_ids,
    const float* __restrict__ d_exp_w,
    const uint32_t* __restrict__ d_pred_bm,
    const LayerHotEntry* __restrict__ d_layer_hot,
    HotExpBatch8* __restrict__ d_hb_out,
    PinRoutePacket* __restrict__ d_pkt_out
) {
    if (threadIdx.x != 0u) return;
    uint32_t hc = 0u;
    uint32_t cc = 0u;
#pragma unroll 1
    for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
        const uint32_t eid = d_exp_ids[k];
        const float ew = d_exp_w[k];
        d_pkt_out->eids[k] = eid;
        d_pkt_out->ews[k] = ew;
        const LayerHotEntry ent = d_layer_hot[eid];
        if (ent.w13_p != nullptr) {
            d_hb_out->w13_p[hc] = ent.w13_p;
            d_hb_out->w13_s[hc] = ent.w13_s;
            d_hb_out->w2_p[hc] = ent.w2_p;
            d_hb_out->w2_s[hc] = ent.w2_s;
            d_hb_out->weights[hc] = ew;
            ++hc;
        } else {
            ++cc;
        }
    }
    d_hb_out->count = hc;
    d_pkt_out->hot_cnt = hc;
    d_pkt_out->cold_cnt = cc;
#pragma unroll 1
    for (uint32_t w = 0u; w < 4u; ++w) {
        d_pkt_out->pred_bm[w] = (d_pred_bm != nullptr) ? d_pred_bm[w] : 0u;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_attn_res_msg4_sm86(
    const float* __restrict__ prev_b12_b_d,
    const float* __restrict__ prev_exit_b_d,
    const float* __restrict__ mq_4_d,
    float* __restrict__ out_msgs_4_b_d,
    uint32_t B,
    uint32_t dim,
    float eps
) {
    // grid = (B, 1), block = 256 -> computes all 4 message AttnRes mixtures in 1 pass
    __shared__ float sm_w[8];
    __shared__ float sm_inv0;
    __shared__ float sm_inv1;
    __shared__ float sm_p0[4];
    __shared__ float sm_p1[4];

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    const float scale_q = rsqrtf(static_cast<float>(dim));
    const float* x0 = prev_b12_b_d + static_cast<uint64_t>(b) * dim;
    const float* x1 = prev_exit_b_d + static_cast<uint64_t>(b) * dim;

    float ss0 = 0.0f, ss1 = 0.0f;
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float a = x0[i], bv = x1[i];
        ss0 += a * a;
        ss1 += bv * bv;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const float qv = mq_4_d[static_cast<uint64_t>(m) * dim + i];
            d0[m] += a * qv;
            d1[m] += bv * qv;
        }
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, st);
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, st);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            d0[m] += __shfl_xor_sync(0xffffffffu, d0[m], st);
            d1[m] += __shfl_xor_sync(0xffffffffu, d1[m], st);
        }
    }
    if (lane == 0u) sm_w[wid] = ss0;
    __syncthreads();
    if (tid == 0u) sm_inv0 = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps);
    if (lane == 0u) sm_w[wid] = ss1;
    __syncthreads();
    if (tid == 0u) sm_inv1 = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps);

    for (uint32_t m = 0u; m < 4u; ++m) {
        if (lane == 0u) sm_w[wid] = d0[m];
        __syncthreads();
        const float dot0 = (tid == 0u) ? ((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) : 0.0f;
        if (lane == 0u) sm_w[wid] = d1[m];
        __syncthreads();
        if (tid == 0u) {
            const float dot1 = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
            const float z0 = dot0 * sm_inv0 * scale_q;
            const float z1 = dot1 * sm_inv1 * scale_q;
            const float mx = fmaxf(z0, z1);
            const float e0 = expf(z0 - mx), e1 = expf(z1 - mx);
            const float invl = 1.0f / fmaxf(e0 + e1, 1.0e-12f);
            sm_p0[m] = e0 * invl * sm_inv0;
            sm_p1[m] = e1 * invl * sm_inv1;
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < dim; i += 256u) {
        const float a = x0[i], bv = x1[i];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            out_msgs_4_b_d[(static_cast<uint64_t>(m) * B + b) * dim + i] = sm_p0[m] * a + sm_p1[m] * bv;
        }
    }
}

__global__ __launch_bounds__(128, 10)
void cayley_woodbury_apply_batch_sm86(
    float* __restrict__ h_vec,
    const float* __restrict__ u_8xd,
    const float* __restrict__ v_8xd,
    uint32_t dim,
    float alpha
) {
    // grid = (B, 1), block = 128
    __shared__ float sm_warp4[4];
    __shared__ float sm_z[8];
    __shared__ float sm_y[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float* hb = h_vec + static_cast<uint64_t>(b) * dim;

    for (uint32_t r = 0u; r < 8u; ++r) {
        const float* vr = v_8xd + static_cast<uint64_t>(r) * dim;
        float acc = 0.0f;
        for (uint32_t i = tid; i < dim; i += 128u) acc += vr[i] * hb[i];
        const float dot = tree_reduce_128_sm86(acc, sm_warp4);
        if (tid == 0u) sm_z[r] = dot;
        __syncthreads();
    }
    if (tid < 8u) {
        float y = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) y += c_wb_inv_256b[tid * 8u + c] * sm_z[c];
        sm_y[tid] = y;
    }
    __syncthreads();
    for (uint32_t i = tid; i < dim; i += 128u) {
        float corr = 0.0f;
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) corr += u_8xd[static_cast<uint64_t>(r) * dim + i] * sm_y[r];
        hb[i] += alpha * corr;
    }
}

SILQ_DEV_INLINE void unpack4_nib32_prmt_dev(uint32_t w32, int32_t& w4_lo, int32_t& w4_hi) {
    const uint32_t we = w32 & 0x0F0F0F0Fu;
    const uint32_t wo = (w32 >> 4) & 0x0F0F0F0Fu;
    w4_lo = static_cast<int32_t>(__byte_perm(we, wo, 0x5140u));
    w4_hi = static_cast<int32_t>(__byte_perm(we, wo, 0x7362u));
}

// 8-lane/row (16 rows/block) 4.5 bpw GEMV specialized for HIDDEN_SIZE=2304 (n_grp32=72 -> 72/8=9 zero idle lanes!)
__global__ __launch_bounds__(128, 11)
void gemv_b1_45bpw_8lane_hid_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];

    const uint32_t tid = threadIdx.x;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    for (uint32_t i = tid; i < (HIDDEN_SIZE >> 2); i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < (HIDDEN_SIZE >> 5)) {
        sm_xsc[tid] = x_sc[tid];
        sm_xsum[tid] = x_sumq[tid];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t r = blockIdx.x * 16u + row_in_blk;
    if (r >= out_dim) return;

    const uint32_t n_grp32 = HIDDEN_SIZE >> 5;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane8; g < n_grp32; g += 8u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
        const uint32_t base_idx = g * 8u;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                int32_t w4_a = 0, w4_b = 0;
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(uw >> (c * 32)), w4_a, w4_b);
                const uint32_t idx = base_idx + static_cast<uint32_t>(h * 4 + c * 2);
                ih = dp4a_s32_dev(ih, w4_a, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4_a, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4_a, sm_xl[idx]);
                ih = dp4a_s32_dev(ih, w4_b, sm_xh[idx + 1u]);
                im = dp4a_s32_dev(im, w4_b, sm_xm[idx + 1u]);
                il = dp4a_s32_dev(il, w4_b, sm_xl[idx + 1u]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) {
        y_out[r] = (softcap > 0.0f) ? (softcap * tanhf(lane_acc / softcap)) : lane_acc;
    }
}

// 8-lane/row (16 rows/block) 4.5 bpw GEMV general in_dim <= 3072 (e.g. O_proj in_dim=3072 -> n_grp32=96 -> 96/8=12!)
__global__ __launch_bounds__(128, 11)
void gemv_b1_45bpw_8lane_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[Q_DIM / 4u];
    __shared__ int32_t sm_xm[Q_DIM / 4u];
    __shared__ int32_t sm_xl[Q_DIM / 4u];

    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t r = blockIdx.x * 16u + row_in_blk;
    if (r >= out_dim) return;

    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane8; g < n_grp32; g += 8u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(__ldg(&x_sumq[g]));
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * __ldg(&x_sc[g]));
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) {
        y_out[r] = (softcap > 0.0f) ? (softcap * tanhf(lane_acc / softcap)) : lane_acc;
    }
}

__global__ __launch_bounds__(128, 8)
void gemv_b1_bf16_8lane_sm86(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim
) {
    __shared__ float sm_x[Q_DIM];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < in_dim; i += 128u) sm_x[i] = x_f32[i];
    __syncthreads();
    const uint32_t row_in_blk = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t r = blockIdx.x * 16u + row_in_blk;
    if (r >= out_dim) return;
    const uint32_t n_u4 = in_dim >> 3;
    const uint4* rw4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r) * in_dim);
    float acc = 0.0f;
    for (uint32_t blk = lane8; blk < n_u4; blk += 8u) {
        const uint4 wv = __ldg(&rw4[blk]);
        const float4 xf0 = *reinterpret_cast<const float4*>(sm_x + blk * 8u);
        const float4 xf1 = *reinterpret_cast<const float4*>(sm_x + blk * 8u + 4u);
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x))       * xf0.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16)) * xf0.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y))       * xf0.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16)) * xf0.w;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z))       * xf1.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z >> 16)) * xf1.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w))       * xf1.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w >> 16)) * xf1.w;
    }
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane8 == 0u) y_out[r] = acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w13_8lane_batch8_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ gu_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = x_sc[tid];
        sm_xsum[tid] = x_sumq[tid];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t r = blockIdx.x * 16u + row_in_blk;
    if (r >= out_dim) return;
    const uint8_t* rp = d_hb->w13_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = d_hb->w13_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane8; sg < n_grp32; sg += 8u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]);
            im = dp4a_s32_dev(im, u_lo, sm_xm[idx]);
            il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]);
            im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]);
            il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_3bpw_w2_4lane_batch8_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const int8_t* __restrict__ m_hi,
    const int8_t* __restrict__ m_md,
    const int8_t* __restrict__ m_lo,
    const float* __restrict__ m_sc,
    const int32_t* __restrict__ m_sumq,
    float* __restrict__ y_batch_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MOE_INTER / 4u];
    __shared__ int32_t sm_xm[MOE_INTER / 4u];
    __shared__ int32_t sm_xl[MOE_INTER / 4u];
    __shared__ float   sm_xsc[MOE_INTER / 32u];
    __shared__ int32_t sm_xsum[MOE_INTER / 32u];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(m_hi + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(m_md + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(m_lo + static_cast<uint64_t>(e) * in_dim);
    const float* xsc = m_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = m_sumq + static_cast<uint64_t>(e) * n_grp32;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = xsc[tid];
        sm_xsum[tid] = xsum[tid];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 2;
    const uint32_t lane4 = tid & 3u;
    const uint32_t r = blockIdx.x * 32u + row_in_blk;
    if (r >= out_dim) return;
    const uint8_t* rp = d_hb->w2_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = d_hb->w2_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane4; sg < n_grp32; sg += 4u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const uint32_t sh_hi = sh + 4u;
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) |
                (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) |
                (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]);
            im = dp4a_s32_dev(im, u_lo, sm_xm[idx]);
            il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]);
            im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]);
            il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 1);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 2);
    if (lane4 == 0u) y_batch_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc * d_hb->weights[e];
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_45bpw_8lane_batch8_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const int8_t* __restrict__ a_hi,
    const int8_t* __restrict__ a_md,
    const int8_t* __restrict__ a_lo,
    const float* __restrict__ a_sc,
    const int32_t* __restrict__ a_sumq,
    float* __restrict__ gu_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(a_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(a_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(a_lo);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = a_sc[tid];
        sm_xsum[tid] = a_sumq[tid];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t r = blockIdx.x * 16u + row_in_blk;
    if (r >= out_dim) return;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(
        reinterpret_cast<const uint64_t*>(d_hb->w13_p[e]) + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = d_hb->w13_s[e] + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane8; g < n_grp32; g += 8u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b1_45bpw_4lane_batch8_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const int8_t* __restrict__ a_hi,
    const int8_t* __restrict__ a_md,
    const int8_t* __restrict__ a_lo,
    const float* __restrict__ a_sc,
    const int32_t* __restrict__ a_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MOE_INTER / 4u];
    __shared__ int32_t sm_xm[MOE_INTER / 4u];
    __shared__ int32_t sm_xl[MOE_INTER / 4u];
    __shared__ float   sm_xsc[MOE_INTER / 32u];
    __shared__ int32_t sm_xsum[MOE_INTER / 32u];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(a_hi + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(a_md + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(a_lo + static_cast<uint64_t>(e) * in_dim);
    const float* xsc = a_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = a_sumq + static_cast<uint64_t>(e) * n_grp32;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i];
        sm_xm[i] = xm32[i];
        sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        sm_xsc[tid] = xsc[tid];
        sm_xsum[tid] = xsum[tid];
    }
    __syncthreads();

    const uint32_t row_in_blk = tid >> 2;
    const uint32_t lane4 = tid & 3u;
    const uint32_t r = blockIdx.x * 32u + row_in_blk;
    if (r >= out_dim) return;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(
        reinterpret_cast<const uint64_t*>(d_hb->w2_p[e]) + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = d_hb->w2_s[e] + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane4; g < n_grp32; g += 4u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 1);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 2);
    if (lane4 == 0u) y_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc * d_hb->weights[e];
}

__global__ __launch_bounds__(128, 10)
void inkling2_swiglu_h4_q22_batch8_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const float* __restrict__ gu_in,
    int8_t* __restrict__ m_hi,
    int8_t* __restrict__ m_md,
    int8_t* __restrict__ m_lo,
    float* __restrict__ m_sc,
    int32_t* __restrict__ m_sumq,
    uint32_t inter_dim
) {
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t base_loc = g * 32u + sub * 4u;
    const float* gu = gu_in + static_cast<uint64_t>(e) * (2u * inter_dim);

    const float a0 = softcapped_swiglu_dev(gu[base_loc + 0u], gu[inter_dim + base_loc + 0u]);
    const float a1 = softcapped_swiglu_dev(gu[base_loc + 1u], gu[inter_dim + base_loc + 1u]);
    const float a2 = softcapped_swiglu_dev(gu[base_loc + 2u], gu[inter_dim + base_loc + 2u]);
    const float a3 = softcapped_swiglu_dev(gu[base_loc + 3u], gu[inter_dim + base_loc + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    float amax = fmaxf(fmaxf(fabsf(t0), fabsf(t1)), fmaxf(fabsf(t2), fabsf(t3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);

    int32_t q0, q1, q2, q3;
    uint32_t h0, h1, h2, h3, md0, md1, md2, md3, l0, l1, l2, l3;
    quant22_split_f32_to_s8(t0, sc, q0, h0, md0, l0);
    quant22_split_f32_to_s8(t1, sc, q1, h1, md1, l1);
    quant22_split_f32_to_s8(t2, sc, q2, h2, md2, l2);
    quant22_split_f32_to_s8(t3, sc, q3, h3, md3, l3);
    const uint64_t out_off = static_cast<uint64_t>(e) * inter_dim + base_loc;
    *reinterpret_cast<uint32_t*>(m_hi + out_off) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(m_md + out_off) = md0 | (md1 << 8) | (md2 << 16) | (md3 << 24);
    *reinterpret_cast<uint32_t*>(m_lo + out_off) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);

    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        const uint64_t g_off = static_cast<uint64_t>(e) * n_grp32 + g;
        m_sc[g_off] = sc;
        m_sumq[g_off] = qsum;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_reduce_batch8_sum_auto_sm86(
    const HotExpBatch8* __restrict__ d_hb,
    const float* __restrict__ y_batch,
    float* __restrict__ y_out,
    uint32_t dim
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= dim) return;
    const uint32_t cnt = d_hb->count;
    float s = y_out[d];
    for (uint32_t e = 0u; e < cnt; ++e) s += y_batch[static_cast<uint64_t>(e) * dim + d];
    y_out[d] = s;
}

__global__ __launch_bounds__(128, 11)
void gemm_b16_45bpw_mma_fast_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            sm_ahi[bb][kk] = (bb < B) ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = (bb < B) ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (B > 8u) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    auto cap = [&](float v) -> float { return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v; };
    if (r0 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r0] = cap(d0);
    if (r0 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r0] = cap(d1);
    if (r1 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r1] = cap(d2);
    if (r1 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r1] = cap(d3);
    if (B > 8u) {
        if (r0 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = cap(d4);
        if (r0 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = cap(d5);
        if (r1 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = cap(d6);
        if (r1 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = cap(d7);
    }
}

// 16-row Split-K BF16 Dual-Pair MMA (3.0 blocks/SM across 48 SMs on HIDDEN_SIZE=2304, zero SMEM bank waste!)
__global__ __launch_bounds__(128, 10)
void gemm_b16_bf16_pair_splitk_mma_sm86(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ a_hi_bf16,
    const uint16_t* __restrict__ a_lo_bf16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B
) {
    __shared__ uint16_t sm_w[16][128];
    __shared__ uint16_t sm_ahi[16][128];
    __shared__ uint16_t sm_alo[16][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 16u;
    const uint32_t n_u8_k = in_dim >> 7;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    for (uint32_t kblk = 0u; kblk < n_u8_k; ++kblk) {
        const uint32_t k_off = kblk * 128u;
#pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t u = tid + pass * 128u;
            const uint32_t mr = u >> 4;
            const uint32_t kk = (u & 15u) * 8u;
            const uint32_t row_idx = m_base + mr;
            *reinterpret_cast<uint4*>(&sm_w[mr][kk]) = (row_idx < out_dim)
                ? __ldg(reinterpret_cast<const uint4*>(&w_bf16[static_cast<uint64_t>(row_idx) * in_dim + k_off + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_ahi[mr][kk]) = (mr < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_hi_bf16[static_cast<uint64_t>(mr) * in_dim + k_off + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_alo[mr][kk]) = (mr < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_lo_bf16[static_cast<uint64_t>(mr) * in_dim + k_off + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint32_t w_col = wid * 32u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = w_col + ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[gid][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[gid + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[gid][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[gid + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0l, b1l);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        __syncthreads();
    }
    // Reduce 4 warps in SMEM aliasing sm_w[16][128] (4 warps * 16 rows * 16 cols * 4B = 4096 B == sizeof(sm_w)!)
    float* sm_red = reinterpret_cast<float*>(&sm_w[0][0]); // [4][16][16]
    const uint32_t r0 = gid, r1 = gid + 8u, c0 = tid4 * 2u, c1 = c0 + 1u;
    auto sw = [&](uint32_t rr, uint32_t cc, float val) {
        sm_red[(wid * 16u + rr) * 16u + cc] = val;
    };
    sw(r0, c0, d0); sw(r0, c1, d1); sw(r1, c0, d2); sw(r1, c1, d3);
    if (B > 8u) {
        sw(r0, c0 + 8u, d4); sw(r0, c1 + 8u, d5); sw(r1, c0 + 8u, d6); sw(r1, c1 + 8u, d7);
    }
    __syncthreads();
    if (tid < 128u) {
        // First 128 threads handle first [0..7] rows x [0..15] cols, then [8..15] rows x [0..15] cols
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t rr = half * 8u + (tid >> 4);
            const uint32_t cc = tid & 15u;
            const uint32_t gr = m_base + rr;
            if (gr < out_dim && cc < B) {
                const float v0 = sm_red[(0u * 16u + rr) * 16u + cc];
                const float v1 = sm_red[(1u * 16u + rr) * 16u + cc];
                const float v2 = sm_red[(2u * 16u + rr) * 16u + cc];
                const float v3 = sm_red[(3u * 16u + rr) * 16u + cc];
                y_out[static_cast<uint64_t>(cc) * out_dim + gr] = (v0 + v1) + (v2 + v3);
            }
        }
    }
}

__global__ __launch_bounds__(128, 11)
void gemm_b16_bf16_pair_mma_sm86(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ a_hi_bf16,
    const uint16_t* __restrict__ a_lo_bf16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B
) {
    __shared__ uint16_t sm_w[64][32];
    __shared__ uint16_t sm_ahi[16][32];
    __shared__ uint16_t sm_alo[16][32];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        for (uint32_t u = tid; u < 256u; u += 128u) {
            const uint32_t mr = u >> 2, kk = (u & 3u) * 8u, row_idx = m_base + mr;
            *reinterpret_cast<uint4*>(&sm_w[mr][kk]) = (row_idx < out_dim)
                ? __ldg(reinterpret_cast<const uint4*>(&w_bf16[static_cast<uint64_t>(row_idx) * in_dim + g * 32u + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint32_t bb = tid >> 2, kk = (tid & 3u) * 8u;
            *reinterpret_cast<uint4*>(&sm_ahi[bb][kk]) = (bb < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_hi_bf16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_alo[bb][kk]) = (bb < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_lo_bf16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0l, b1l);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        __syncthreads();
    }
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (B > 8u) {
        if (r0 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 11)
void gemm_b16_bf16_mma_fast_sm86(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ a_bf16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B
) {
    __shared__ uint16_t sm_w[64][32];
    __shared__ uint16_t sm_a[16][32];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        for (uint32_t u = tid; u < 256u; u += 128u) {
            const uint32_t mr = u >> 2, kk = (u & 3u) * 8u, row_idx = m_base + mr;
            *reinterpret_cast<uint4*>(&sm_w[mr][kk]) = (row_idx < out_dim)
                ? __ldg(reinterpret_cast<const uint4*>(&w_bf16[static_cast<uint64_t>(row_idx) * in_dim + g * 32u + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint32_t bb = tid >> 2, kk = (tid & 3u) * 8u;
            *reinterpret_cast<uint4*>(&sm_a[bb][kk]) = (bb < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_bf16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sm_a[c2][k0]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sm_a[c2][k1]);
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (B > 8u) {
        if (r0 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B) y_out[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B) y_out[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_3bpw_w13_batch64_mma_sm86(
    const HotExpBatch64W* __restrict__ d_hb,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ gu_batch_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint16_t bm = d_hb->b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_planes = d_hb->w13_p[e];
    const uint16_t* w_sc = d_hb->w13_s[e];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint8_t* gp = w_planes + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
            uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
            memcpy(&w_p0, gp + s * 4u, 4u);
            memcpy(&w_p1, gp + 16u + s * 4u, 4u);
            memcpy(&w_p2, gp + 32u + s * 4u, 4u);
            uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
            heal_u16_dev(h0, local_sec, local_ded);
            heal_u16_dev(h1, local_sec, local_ded);
            w_p0 = h0 | (h1 << 16);
            w_p2 = ~w_p2;
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
            const uint32_t bit_off = mh * 16u;
            const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu;
            const uint32_t b1 = (w_p1 >> bit_off) & 0xFFFFu;
            const uint32_t b2 = (w_p2 >> bit_off) & 0xFFFFu;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                    (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                    (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* g_e = gu_batch_out + static_cast<uint64_t>(e) * B * out_dim;
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_45bpw_w13_batch64_mma_sm86(
    const HotExpBatch64W* __restrict__ d_hb,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ gu_batch_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint16_t bm = d_hb->b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(d_hb->w13_p[e]);
    const uint16_t* w_sc = d_hb->w13_s[e];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* g_e = gu_batch_out + static_cast<uint64_t>(e) * B * out_dim;
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < B && ((bm >> c0) & 1u)) g_e[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < B && ((bm >> c1) & 1u)) g_e[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
        if (r0 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
        if (r1 < out_dim && (c0 + 8u) < B && ((bm >> (c0 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
        if (r1 < out_dim && (c1 + 8u) < B && ((bm >> (c1 + 8u)) & 1u)) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(128, 10)
void inkling2_b16_swiglu_h4_batch64_sm86(
    const HotExpBatch64W* __restrict__ d_hb,
    const float* __restrict__ gu_batch,
    __half* __restrict__ a_hi_batch,
    __half* __restrict__ a_lo_batch,
    uint32_t inter_dim,
    uint32_t B
) {
    const uint32_t e = blockIdx.z;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t g = blockIdx.x * 16u + (tid >> 3);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (e >= d_hb->count || b >= B || g >= n_grp32) return;
    if (((d_hb->b_mask[e] >> b) & 1u) == 0u) return;

    const uint32_t sub = tid & 7u;
    const uint64_t gu_off = (static_cast<uint64_t>(e) * B + b) * (2u * inter_dim) + g * 32u + sub * 4u;
    const float a0 = softcapped_swiglu_dev(gu_batch[gu_off + 0u], gu_batch[gu_off + inter_dim + 0u]);
    const float a1 = softcapped_swiglu_dev(gu_batch[gu_off + 1u], gu_batch[gu_off + inter_dim + 1u]);
    const float a2 = softcapped_swiglu_dev(gu_batch[gu_off + 2u], gu_batch[gu_off + inter_dim + 2u]);
    const float a3 = softcapped_swiglu_dev(gu_batch[gu_off + 3u], gu_batch[gu_off + inter_dim + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    const uint64_t out_off = (static_cast<uint64_t>(e) * B + b) * inter_dim + g * 32u + sub * 4u;
    const __half h0 = __float2half_rn(t0), h1 = __float2half_rn(t1);
    const __half h2 = __float2half_rn(t2), h3 = __float2half_rn(t3);
    *reinterpret_cast<__half2*>(a_hi_batch + out_off + 0u) = __halves2half2(h0, h1);
    *reinterpret_cast<__half2*>(a_hi_batch + out_off + 2u) = __halves2half2(h2, h3);
    *reinterpret_cast<__half2*>(a_lo_batch + out_off + 0u) = __halves2half2(__float2half_rn(t0 - __half2float(h0)), __float2half_rn(t1 - __half2float(h1)));
    *reinterpret_cast<__half2*>(a_lo_batch + out_off + 2u) = __halves2half2(__float2half_rn(t2 - __half2float(h2)), __float2half_rn(t3 - __half2float(h3)));
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_3bpw_w2_batch64_mma_sm86(
    const HotExpBatch64W* __restrict__ d_hb,
    const __half* __restrict__ a_hi_batch,
    const __half* __restrict__ a_lo_batch,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint16_t bm = d_hb->b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_planes = d_hb->w2_p[e];
    const uint16_t* w_sc = d_hb->w2_s[e];
    const __half* ahi_e = a_hi_batch + static_cast<uint64_t>(e) * B * in_dim;
    const __half* alo_e = a_lo_batch + static_cast<uint64_t>(e) * B * in_dim;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint8_t* gp = w_planes + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
            uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
            memcpy(&w_p0, gp + s * 4u, 4u);
            memcpy(&w_p1, gp + 16u + s * 4u, 4u);
            memcpy(&w_p2, gp + 32u + s * 4u, 4u);
            uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
            heal_u16_dev(h0, local_sec, local_ded);
            heal_u16_dev(h1, local_sec, local_ded);
            w_p0 = h0 | (h1 << 16);
            w_p2 = ~w_p2;
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
            const uint32_t bit_off = mh * 16u;
            const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu;
            const uint32_t b1 = (w_p1 >> bit_off) & 0xFFFFu;
            const uint32_t b2 = (w_p2 >> bit_off) & 0xFFFFu;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                    (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                    (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? ahi_e[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? alo_e[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && d_hb->w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r0], d0 * d_hb->w_tok[e][c0]);
    if (r0 < out_dim && c1 < B && d_hb->w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r0], d1 * d_hb->w_tok[e][c1]);
    if (r1 < out_dim && c0 < B && d_hb->w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r1], d2 * d_hb->w_tok[e][c0]);
    if (r1 < out_dim && c1 < B && d_hb->w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r1], d3 * d_hb->w_tok[e][c1]);
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && d_hb->w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r0], d4 * d_hb->w_tok[e][c0 + 8u]);
        if (r0 < out_dim && (c1 + 8u) < B && d_hb->w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r0], d5 * d_hb->w_tok[e][c1 + 8u]);
        if (r1 < out_dim && (c0 + 8u) < B && d_hb->w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r1], d6 * d_hb->w_tok[e][c0 + 8u]);
        if (r1 < out_dim && (c1 + 8u) < B && d_hb->w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r1], d7 * d_hb->w_tok[e][c1 + 8u]);
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_45bpw_w2_batch64_mma_sm86(
    const HotExpBatch64W* __restrict__ d_hb,
    const __half* __restrict__ a_hi_batch,
    const __half* __restrict__ a_lo_batch,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint16_t bm = d_hb->b_mask[e];
    const bool use_nb1 = (B > 8u) && ((bm & 0xFF00u) != 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(d_hb->w2_p[e]);
    const uint16_t* w_sc = d_hb->w2_s[e];
    const __half* ahi_e = a_hi_batch + static_cast<uint64_t>(e) * B * in_dim;
    const __half* alo_e = a_lo_batch + static_cast<uint64_t>(e) * B * in_dim;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            const bool active_b = (bb < B) && ((bm >> bb) & 1u);
            sm_ahi[bb][kk] = active_b ? ahi_e[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = active_b ? alo_e[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            if (bm & 0x00FFu) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
                mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            }
            if (use_nb1) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (use_nb1) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < B && d_hb->w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r0], d0 * d_hb->w_tok[e][c0]);
    if (r0 < out_dim && c1 < B && d_hb->w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r0], d1 * d_hb->w_tok[e][c1]);
    if (r1 < out_dim && c0 < B && d_hb->w_tok[e][c0] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0) * out_dim + r1], d2 * d_hb->w_tok[e][c0]);
    if (r1 < out_dim && c1 < B && d_hb->w_tok[e][c1] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1) * out_dim + r1], d3 * d_hb->w_tok[e][c1]);
    if (use_nb1) {
        if (r0 < out_dim && (c0 + 8u) < B && d_hb->w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r0], d4 * d_hb->w_tok[e][c0 + 8u]);
        if (r0 < out_dim && (c1 + 8u) < B && d_hb->w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r0], d5 * d_hb->w_tok[e][c1 + 8u]);
        if (r1 < out_dim && (c0 + 8u) < B && d_hb->w_tok[e][c0 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c0 + 8u) * out_dim + r1], d6 * d_hb->w_tok[e][c0 + 8u]);
        if (r1 < out_dim && (c1 + 8u) < B && d_hb->w_tok[e][c1 + 8u] != 0.0f) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(c1 + 8u) * out_dim + r1], d7 * d_hb->w_tok[e][c1 + 8u]);
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_msg_gate_stage0_vec_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msg_in,
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ inv_rms2,
    float* __restrict__ latent_tmp,
    uint32_t dim
) {
    __shared__ float sm_x[HIDDEN_SIZE];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + wid;
    const uint32_t n_u2 = dim >> 2;
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;
    const float rh = inv_rms2[b * 2u + 0u];
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = hb[i] * rh;
    __syncthreads();
    float acc = 0.0f;
    if (r < 64u) {
        const uint2* w_h2 = reinterpret_cast<const uint2*>(down_bf16 + static_cast<uint64_t>(r) * (2u * dim));
        for (uint32_t i = lane; i < n_u2; i += 32u) {
            const uint2 wh = __ldg(&w_h2[i]);
            const float4 h0 = *reinterpret_cast<const float4*>(sm_x + i * 4u);
            acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.x))       * h0.x
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.x >> 16)) * h0.y
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.y))       * h0.z
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.y >> 16)) * h0.w;
        }
    }
    __syncthreads();
    const float* mb = msg_in + static_cast<uint64_t>(b) * dim;
    const float rm = inv_rms2[b * 2u + 1u];
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = mb[i] * rm;
    __syncthreads();
    if (r >= 64u) return;
    const uint2* w_m2 = reinterpret_cast<const uint2*>(down_bf16 + static_cast<uint64_t>(r) * (2u * dim) + dim);
    for (uint32_t i = lane; i < n_u2; i += 32u) {
        const uint2 wm = __ldg(&w_m2[i]);
        const float4 m0 = *reinterpret_cast<const float4*>(sm_x + i * 4u);
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x))       * m0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x >> 16)) * m0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y))       * m0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y >> 16)) * m0.w;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) latent_tmp[static_cast<uint64_t>(b) * 64u + r] = acc;
}

__global__ __launch_bounds__(128, 10)
void inkling2_msg_gate_stage1_coalesced_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msg_in,
    const uint16_t* __restrict__ f_bf16,
    const uint16_t* __restrict__ m_bf16,
    float* __restrict__ h_out,
    const float* __restrict__ latent_tmp,
    uint32_t dim,
    float msg_beta
) {
    // grid = (div_up(dim, 16), B), block = 128 -> 8 coalesced lanes/row reading uint4 (16B) across [dim, 64]!
    __shared__ float sm_lat[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (tid < 64u) sm_lat[tid] = latent_tmp[static_cast<uint64_t>(b) * 64u + tid];
    __syncthreads();

    const uint32_t d = blockIdx.x * 16u + (tid >> 3);
    if (d >= dim) return;
    const uint32_t lane8 = tid & 7u;
    const uint4 wf = __ldg(reinterpret_cast<const uint4*>(f_bf16 + static_cast<uint64_t>(d) * 64u) + lane8);
    const uint4 wm = __ldg(reinterpret_cast<const uint4*>(m_bf16 + static_cast<uint64_t>(d) * 64u) + lane8);
    const float4 z0 = *reinterpret_cast<const float4*>(sm_lat + lane8 * 8u);
    const float4 z1 = *reinterpret_cast<const float4*>(sm_lat + lane8 * 8u + 4u);

    float fg = bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.x))       * z0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.x >> 16)) * z0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.y))       * z0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.y >> 16)) * z0.w
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.z))       * z1.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.z >> 16)) * z1.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.w))       * z1.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.w >> 16)) * z1.w;
    float mg = bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x))       * z0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x >> 16)) * z0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y))       * z0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y >> 16)) * z0.w
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.z))       * z1.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.z >> 16)) * z1.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.w))       * z1.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.w >> 16)) * z1.w;

#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) {
        fg += __shfl_xor_sync(0xffffffffu, fg, st);
        mg += __shfl_xor_sync(0xffffffffu, mg, st);
    }
    if (lane8 == 0u) {
        const uint64_t idx = static_cast<uint64_t>(b) * dim + d;
        const float h_val = h_in[idx];
        const float m_val = msg_in[idx];
        const float mixed = (1.0f - tanhf(fg)) * h_val + tanhf(mg) * m_val;
        h_out[idx] = (1.0f - msg_beta) * h_val + msg_beta * mixed;
    }
}

__global__ __launch_bounds__(128, 11)
void gemm_b16_45bpw_qkvrg_mma_sm86(
    const uint64_t* __restrict__ w_cat_u64,
    const uint16_t* __restrict__ w_cat_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    uint32_t in_dim,
    uint32_t B,
    HoloSphereRazorCanary64* canary
) {
    // 8576 contiguous rows: [0..3071]=Q, [3072..4095]=K, [4096..5119]=V, [5120..5503]=R, [5504..8575]=G
    // Note all 5 segment boundaries (0, 3072, 4096, 5120, 5504, 8576) are multiples of 64!
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[16][32];
    __shared__ __half sm_alo[16][32];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < 8576u) {
            uint64_t w64 = __ldg(&w_cat_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_cat_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            sm_ahi[bb][kk] = (bb < B) ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = (bb < B) ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if (B > 8u) {
            d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
            d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* seg_ptr = nullptr;
    uint32_t seg_off = 0u, seg_dim = 0u;
    if (m_base < 3072u) { seg_ptr = q_out; seg_off = 0u; seg_dim = Q_DIM; }
    else if (m_base < 4096u) { seg_ptr = k_out; seg_off = 3072u; seg_dim = KV_DIM; }
    else if (m_base < 5120u) { seg_ptr = v_out; seg_off = 4096u; seg_dim = KV_DIM; }
    else if (m_base < 5504u) { seg_ptr = r_out; seg_off = 5120u; seg_dim = REL_DIM; }
    else { seg_ptr = g_out; seg_off = 5504u; seg_dim = Q_DIM; }

    const uint32_t r0 = (m_base - seg_off) + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (c0 < B) seg_ptr[static_cast<uint64_t>(c0) * seg_dim + r0] = d0;
    if (c1 < B) seg_ptr[static_cast<uint64_t>(c1) * seg_dim + r0] = d1;
    if (c0 < B) seg_ptr[static_cast<uint64_t>(c0) * seg_dim + r1] = d2;
    if (c1 < B) seg_ptr[static_cast<uint64_t>(c1) * seg_dim + r1] = d3;
    if (B > 8u) {
        if ((c0 + 8u) < B) seg_ptr[static_cast<uint64_t>(c0 + 8u) * seg_dim + r0] = d4;
        if ((c1 + 8u) < B) seg_ptr[static_cast<uint64_t>(c1 + 8u) * seg_dim + r0] = d5;
        if ((c0 + 8u) < B) seg_ptr[static_cast<uint64_t>(c0 + 8u) * seg_dim + r1] = d6;
        if ((c1 + 8u) < B) seg_ptr[static_cast<uint64_t>(c1 + 8u) * seg_dim + r1] = d7;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_msg_gate_rms4_x_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msgs_4_b_d,
    float* __restrict__ out_inv4,
    uint32_t B,
    uint32_t dim,
    float eps
) {
    // grid = (B, 1), block = 256 -> computes inv_rms of h_in and msgs[0..2] in 1 launch
    __shared__ float sm_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;
    const float* m0 = msgs_4_b_d + (0ULL * B + b) * dim;
    const float* m1 = msgs_4_b_d + (1ULL * B + b) * dim;
    const float* m2 = msgs_4_b_d + (2ULL * B + b) * dim;
    float s_h = 0.0f, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float vh = hb[i], v0 = m0[i], v1 = m1[i], v2 = m2[i];
        s_h += vh * vh;
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        s_h += __shfl_xor_sync(0xffffffffu, s_h, st);
        s0  += __shfl_xor_sync(0xffffffffu, s0,  st);
        s1  += __shfl_xor_sync(0xffffffffu, s1,  st);
        s2  += __shfl_xor_sync(0xffffffffu, s2,  st);
    }
    auto finish = [&](float s, uint32_t slot) {
        if (lane == 0u) sm_w[wid] = s;
        __syncthreads();
        if (tid == 0u) {
            out_inv4[b * 4u + slot] = rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps);
        }
        __syncthreads();
    };
    finish(s_h, 0u);
    finish(s0,  1u);
    finish(s1,  2u);
    finish(s2,  3u);
}

__global__ __launch_bounds__(128, 11)
void inkling2_msg_gate_stage0_vec3_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msgs_4_b_d,
    const uint16_t* __restrict__ down0,
    const uint16_t* __restrict__ down1,
    const uint16_t* __restrict__ down2,
    const float* __restrict__ inv_rms4,
    float* __restrict__ latent3_tmp,
    uint32_t B,
    uint32_t dim
) {
    // grid = (16, B, 3), block = 128
    __shared__ float sm_x[HIDDEN_SIZE];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m = blockIdx.z;
    const uint32_t b = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + wid;
    const uint32_t n_u2 = dim >> 2;
    const uint16_t* down_bf16 = (m == 0u) ? down0 : ((m == 1u) ? down1 : down2);
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;
    const float rh = inv_rms4[b * 4u + 0u];
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = hb[i] * rh;
    __syncthreads();
    float acc = 0.0f;
    if (r < 64u) {
        const uint2* w_h2 = reinterpret_cast<const uint2*>(down_bf16 + static_cast<uint64_t>(r) * (2u * dim));
        for (uint32_t i = lane; i < n_u2; i += 32u) {
            const uint2 wh = __ldg(&w_h2[i]);
            const float4 h0 = *reinterpret_cast<const float4*>(sm_x + i * 4u);
            acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.x))       * h0.x
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.x >> 16)) * h0.y
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.y))       * h0.z
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wh.y >> 16)) * h0.w;
        }
    }
    __syncthreads();
    const float* mb = msgs_4_b_d + (static_cast<uint64_t>(m) * B + b) * dim;
    const float rm = inv_rms4[b * 4u + 1u + m];
    for (uint32_t i = tid; i < dim; i += 128u) sm_x[i] = mb[i] * rm;
    __syncthreads();
    if (r >= 64u) return;
    const uint2* w_m2 = reinterpret_cast<const uint2*>(down_bf16 + static_cast<uint64_t>(r) * (2u * dim) + dim);
    for (uint32_t i = lane; i < n_u2; i += 32u) {
        const uint2 wm = __ldg(&w_m2[i]);
        const float4 m0 = *reinterpret_cast<const float4*>(sm_x + i * 4u);
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x))       * m0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x >> 16)) * m0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y))       * m0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y >> 16)) * m0.w;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
    if (lane == 0u) latent3_tmp[(static_cast<uint64_t>(m) * B + b) * 64u + r] = acc;
}

__global__ __launch_bounds__(128, 10)
void inkling2_msg_gate_stage1_3x_sm86(
    const float* __restrict__ h_in,
    const float* __restrict__ msgs_4_b_d,
    const uint16_t* __restrict__ f0, const uint16_t* __restrict__ m0,
    const uint16_t* __restrict__ f1, const uint16_t* __restrict__ m1,
    const uint16_t* __restrict__ f2, const uint16_t* __restrict__ m2,
    float* __restrict__ out3_b_d,
    const float* __restrict__ latent3_tmp,
    uint32_t B,
    uint32_t dim,
    float msg_beta
) {
    // grid = (div_up(dim, 16), B, 3), block = 128
    __shared__ float sm_lat[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (tid < 64u) sm_lat[tid] = latent3_tmp[(static_cast<uint64_t>(m) * B + b) * 64u + tid];
    __syncthreads();

    const uint32_t d = blockIdx.x * 16u + (tid >> 3);
    if (d >= dim) return;
    const uint32_t lane8 = tid & 7u;
    const uint16_t* f_bf16 = (m == 0u) ? f0 : ((m == 1u) ? f1 : f2);
    const uint16_t* m_bf16 = (m == 0u) ? m0 : ((m == 1u) ? m1 : m2);
    const uint4 wf = __ldg(reinterpret_cast<const uint4*>(f_bf16 + static_cast<uint64_t>(d) * 64u) + lane8);
    const uint4 wm = __ldg(reinterpret_cast<const uint4*>(m_bf16 + static_cast<uint64_t>(d) * 64u) + lane8);
    const float4 z0 = *reinterpret_cast<const float4*>(sm_lat + lane8 * 8u);
    const float4 z1 = *reinterpret_cast<const float4*>(sm_lat + lane8 * 8u + 4u);

    float fg = bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.x))       * z0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.x >> 16)) * z0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.y))       * z0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.y >> 16)) * z0.w
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.z))       * z1.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.z >> 16)) * z1.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.w))       * z1.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wf.w >> 16)) * z1.w;
    float mg = bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x))       * z0.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.x >> 16)) * z0.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y))       * z0.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.y >> 16)) * z0.w
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.z))       * z1.x
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.z >> 16)) * z1.y
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.w))       * z1.z
             + bf16_bits_to_f32_dev(static_cast<uint16_t>(wm.w >> 16)) * z1.w;
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) {
        fg += __shfl_xor_sync(0xffffffffu, fg, st);
        mg += __shfl_xor_sync(0xffffffffu, mg, st);
    }
    if (lane8 == 0u) {
        const uint64_t idx = static_cast<uint64_t>(b) * dim + d;
        const uint64_t m_idx = (static_cast<uint64_t>(m) * B + b) * dim + d;
        const float h_val = h_in[idx];
        const float m_val = msgs_4_b_d[m_idx];
        const float mixed = (1.0f - tanhf(fg)) * h_val + tanhf(mg) * m_val;
        out3_b_d[m_idx] = (1.0f - msg_beta) * h_val + msg_beta * mixed;
    }
}

__global__ __launch_bounds__(256, 6)
void inkling2_norm_f32_3x_sm86(
    const float* __restrict__ in3_b_d,
    const uint16_t* __restrict__ gamma_bf16,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    float* __restrict__ dst2,
    uint32_t B,
    uint32_t dim,
    float eps
) {
    // grid = (B, 3), block = 256
    __shared__ float sm_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* xb = in3_b_d + (static_cast<uint64_t>(m) * B + b) * dim;
    float* yb = ((m == 0u) ? dst0 : ((m == 1u) ? dst1 : dst2)) + static_cast<uint64_t>(b) * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float x = xb[i];
        ss += x * x;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    if (lane == 0u) sm_w[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
        sm_w[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm_w[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float g = (gamma_bf16 != nullptr) ? bf16_bits_to_f32_dev(gamma_bf16[i]) : 1.0f;
        yb[i] = xb[i] * inv * g;
    }
}

// ----------------------------------------------------------------------------
// 6. Stage-2 FP32 KV Write/Read (CUDA-Graph d_seq_pos), Fast 2-Row GEMVs, & B=16 MoE Buckets
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 6)
void inkling2_kv_write_f32_sm86(
    const float* __restrict__ k_io,
    const float* __restrict__ v_io,
    float* __restrict__ kv_cache_f32,
    uint32_t B,
    const uint32_t* __restrict__ d_seq_pos,
    uint32_t seq_pos_imm,
    uint32_t cache_slots
) {
    // grid = (B, 1), block = 256 -> writes 1024 K + 1024 V floats using 256 float4s
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (b >= B || kv_cache_f32 == nullptr || cache_slots == 0u) return;
    const uint32_t seq_pos = (d_seq_pos != nullptr) ? *d_seq_pos : seq_pos_imm;
    const uint32_t slot = seq_pos % cache_slots;
    const uint64_t kv_stride = static_cast<uint64_t>(KV_DIM) * 2u;
    float* dst_k = kv_cache_f32 + (static_cast<uint64_t>(b) * cache_slots + slot) * kv_stride;
    *reinterpret_cast<float4*>(dst_k + tid * 4u) =
        *reinterpret_cast<const float4*>(k_io + static_cast<uint64_t>(b) * KV_DIM + tid * 4u);
    *reinterpret_cast<float4*>(dst_k + KV_DIM + tid * 4u) =
        *reinterpret_cast<const float4*>(v_io + static_cast<uint64_t>(b) * KV_DIM + tid * 4u);
}

__global__ __launch_bounds__(128, 10)
void inkling2_attention_relbias_sink_split_f32_sm86(
    const float* __restrict__ q_head,
    const float* __restrict__ rel_head,
    const float* __restrict__ d_sinks,
    const float* __restrict__ kv_cache_f32,
    const uint16_t* __restrict__ rel_proj_bf16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    uint32_t B,
    const uint32_t* __restrict__ d_seq_pos,
    uint32_t seq_pos_imm,
    uint32_t win_len,
    uint32_t cache_slots,
    uint32_t split_cnt
) {
    // grid = (N_Q_HEADS, split_cnt, B), block = 128
    __shared__ float sm_warp4[4];
    const uint32_t qh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t d = threadIdx.x;
    if (b >= B) return;
    const uint32_t seq_pos = (d_seq_pos != nullptr) ? *d_seq_pos : seq_pos_imm;
    const uint32_t kvh = qh / GQA_GROUP;

    const uint32_t t_end = seq_pos + 1u;
    const uint32_t t_begin = (win_len > 0u && t_end > win_len) ? (t_end - win_len) : 0u;
    const uint32_t span = t_end - t_begin;
    const uint32_t per = (span + split_cnt - 1u) / split_cnt;
    const uint32_t lo = t_begin + sp * per;
    const uint32_t hi = min(t_end, lo + per);

    const float qd = q_head[(static_cast<uint64_t>(b) * N_Q_HEADS + qh) * HEAD_DIM + d] * 0.08838834764831845f;
    float m_max = (sp == 0u && d_sinks != nullptr) ? d_sinks[static_cast<uint64_t>(b) * N_Q_HEADS + qh] : -INFINITY;
    float l_sum = (sp == 0u && d_sinks != nullptr) ? 1.0f : 0.0f;
    float acc_v = 0.0f;
    const uint64_t kv_stride = static_cast<uint64_t>(KV_DIM) * 2u;
    const float* kv_b = kv_cache_f32 + static_cast<uint64_t>(b) * cache_slots * kv_stride;
    const float* rel_b = (rel_head != nullptr) ? (rel_head + (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * D_REL) : nullptr;

    for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t slot = t % cache_slots;
        const float* kv_t = kv_b + static_cast<uint64_t>(slot) * kv_stride;
        const float kd = kv_t[kvh * HEAD_DIM + d];
        float rb = 0.0f;
        const uint32_t dist = seq_pos - t;
        if (rel_b != nullptr && rel_proj_bf16 != nullptr && dist < REL_EXTENT && d < D_REL) {
            rb = rel_b[d] * bf16_bits_to_f32_dev(__ldg(&rel_proj_bf16[static_cast<uint64_t>(dist) * D_REL + d]));
        }
        const float score = tree_reduce_128_sm86(qd * kd + rb, sm_warp4);
        const float m_new = fmaxf(m_max, score);
        const float p_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p_cur = expf(score - m_new);
        const float vd = kv_t[KV_DIM + kvh * HEAD_DIM + d];
        acc_v = acc_v * p_old + p_cur * vd;
        l_sum = l_sum * p_old + p_cur;
        m_max = m_new;
    }

    const uint64_t idx_sp = (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * split_cnt + sp;
    partial_out[idx_sp * HEAD_DIM + d] = acc_v;
    if (d == 0u) {
        partial_m[idx_sp] = m_max;
        partial_l[idx_sp] = l_sum;
    }
}

// 12 KiB-SMEM 4-row/warp BF16 GEMV (144 blocks on out_dim=2304 -> exact 3.0 blocks/SM + 4x SMEM x reuse!)
__global__ __launch_bounds__(128, 8)
void gemv_b1_bf16_4row_sm86(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim
) {
    __shared__ float sm_x[Q_DIM];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < in_dim; i += 128u) sm_x[i] = x_f32[i];
    __syncthreads();

    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 16u + wid * 4u;
    if (r0 >= out_dim) return;

    const uint32_t n_u4 = in_dim >> 3;
    const uint4* rw0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r0) * in_dim);
    const uint4* rw1 = (r0 + 1u < out_dim) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r0 + 1u) * in_dim) : rw0;
    const uint4* rw2 = (r0 + 2u < out_dim) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r0 + 2u) * in_dim) : rw0;
    const uint4* rw3 = (r0 + 3u < out_dim) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r0 + 3u) * in_dim) : rw0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t blk = lane; blk < n_u4; blk += 32u) {
        const float4 xf0 = *reinterpret_cast<const float4*>(sm_x + blk * 8u + 0u);
        const float4 xf1 = *reinterpret_cast<const float4*>(sm_x + blk * 8u + 4u);
        auto dot8 = [&](const uint4 wv) -> float {
            return bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x))       * xf0.x
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16)) * xf0.y
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y))       * xf0.z
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16)) * xf0.w
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z))       * xf1.x
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z >> 16)) * xf1.y
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w))       * xf1.z
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w >> 16)) * xf1.w;
        };
        a0 += dot8(__ldg(&rw0[blk]));
        if (r0 + 1u < out_dim) a1 += dot8(__ldg(&rw1[blk]));
        if (r0 + 2u < out_dim) a2 += dot8(__ldg(&rw2[blk]));
        if (r0 + 3u < out_dim) a3 += dot8(__ldg(&rw3[blk]));
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, st);
        a1 += __shfl_xor_sync(0xffffffffu, a1, st);
        a2 += __shfl_xor_sync(0xffffffffu, a2, st);
        a3 += __shfl_xor_sync(0xffffffffu, a3, st);
    }
    if (lane == 0u) {
        y_out[r0] = a0;
        if (r0 + 1u < out_dim) y_out[r0 + 1u] = a1;
        if (r0 + 2u < out_dim) y_out[r0 + 2u] = a2;
        if (r0 + 3u < out_dim) y_out[r0 + 3u] = a3;
    }
}

// 0-SMEM 100%-occupancy 2-row/warp BF16 GEMV (reuses float4 x loads from L1 cache)
__global__ __launch_bounds__(128, 12)
void gemv_b1_bf16_2row_sm86(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 8u + wid * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= out_dim) return;

    const uint32_t n_u4 = in_dim >> 3;
    const uint4* rw0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r0) * in_dim);
    const uint4* rw1 = (r1 < out_dim) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r1) * in_dim) : rw0;
    const float4* xf = reinterpret_cast<const float4*>(x_f32);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t blk = lane; blk < n_u4; blk += 32u) {
        const float4 xf0 = __ldg(&xf[blk * 2u + 0u]);
        const float4 xf1 = __ldg(&xf[blk * 2u + 1u]);
        const uint4 wv0 = __ldg(&rw0[blk]);
        acc0 += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.x))       * xf0.x
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.x >> 16)) * xf0.y
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.y))       * xf0.z
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.y >> 16)) * xf0.w
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.z))       * xf1.x
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.z >> 16)) * xf1.y
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.w))       * xf1.z
              + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv0.w >> 16)) * xf1.w;
        if (r1 < out_dim) {
            const uint4 wv1 = __ldg(&rw1[blk]);
            acc1 += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.x))       * xf0.x
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.x >> 16)) * xf0.y
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.y))       * xf0.z
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.y >> 16)) * xf0.w
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.z))       * xf1.x
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.z >> 16)) * xf1.y
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.w))       * xf1.z
                  + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv1.w >> 16)) * xf1.w;
        }
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, st);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, st);
    }
    if (lane == 0u) {
        y_out[r0] = acc0;
        if (r1 < out_dim) y_out[r1] = acc1;
    }
}

// 0-SMEM 8-lane/row 4.5bpw GEMV (reads Q22 from L1 cache -> maximum occupancy!)
__global__ __launch_bounds__(128, 12)
void gemv_b1_45bpw_8lane_l1_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x * 16u + (tid >> 3);
    const uint32_t lane8 = tid & 7u;
    if (r >= out_dim) return;

    const uint32_t n_grp32 = in_dim >> 5;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane8; g < n_grp32; g += 8u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                int32_t w4_a = 0, w4_b = 0;
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(uw >> (c * 32)), w4_a, w4_b);
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c * 2);
                ih = dp4a_s32_dev(ih, w4_a, __ldg(&xh32[idx]));
                im = dp4a_s32_dev(im, w4_a, __ldg(&xm32[idx]));
                il = dp4a_s32_dev(il, w4_a, __ldg(&xl32[idx]));
                ih = dp4a_s32_dev(ih, w4_b, __ldg(&xh32[idx + 1u]));
                im = dp4a_s32_dev(im, w4_b, __ldg(&xm32[idx + 1u]));
                il = dp4a_s32_dev(il, w4_b, __ldg(&xl32[idx + 1u]));
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(__ldg(&x_sumq[g]));
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * __ldg(&x_sc[g]));
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) y_out[r] = (softcap > 0.0f) ? (softcap * tanhf(lane_acc / softcap)) : lane_acc;
}

// Batched H4 + Q22 quantization across [B, dim] (for B=16 Bucket-1 single-token dp4a22 experts)
__global__ __launch_bounds__(128, 12)
void inkling2_h4_q22_batch_sm86(
    const float* __restrict__ x_in,
    int8_t* __restrict__ x_hi,
    int8_t* __restrict__ x_md,
    int8_t* __restrict__ x_lo,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sumq,
    uint32_t B,
    uint32_t dim
) {
    // grid = (div_up(n_grp32, 16), B), block = 128
    const uint32_t b = blockIdx.y;
    const uint32_t n_grp32 = dim >> 5;
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    if (b >= B || g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint64_t off = static_cast<uint64_t>(b) * dim + g * 32u + sub * 4u;
    const float4 v = *reinterpret_cast<const float4*>(x_in + off);
    const float s01 = v.x + v.y, d01 = v.x - v.y;
    const float s23 = v.z + v.w, d23 = v.z - v.w;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    float amax = fmaxf(fmaxf(fabsf(t0), fabsf(t1)), fmaxf(fabsf(t2), fabsf(t3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);
    int32_t q0, q1, q2, q3;
    uint32_t h0, h1, h2, h3, m0, m1, m2, m3, l0, l1, l2, l3;
    quant22_split_f32_to_s8(t0, sc, q0, h0, m0, l0);
    quant22_split_f32_to_s8(t1, sc, q1, h1, m1, l1);
    quant22_split_f32_to_s8(t2, sc, q2, h2, m2, l2);
    quant22_split_f32_to_s8(t3, sc, q3, h3, m3, l3);
    *reinterpret_cast<uint32_t*>(x_hi + off) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(x_md + off) = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
    *reinterpret_cast<uint32_t*>(x_lo + off) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        const uint64_t g_off = static_cast<uint64_t>(b) * n_grp32 + g;
        x_sc[g_off] = sc;
        x_sumq[g_off] = qsum;
    }
}

// B=16 Bucket-1 (cnt==1 experts -> 1x dp4a22 instead of 16x MMA!)
struct alignas(16) HotExpBucket1W {
    const uint8_t* w13_p[128];
    const uint16_t* w13_s[128];
    const uint8_t* w2_p[128];
    const uint16_t* w2_s[128];
    float ew[128];
    uint8_t tok_idx[128];
    uint32_t count;
};

// B=16 Compact Bucket (cnt in [2..8] or [9..16] dense tok_list!)
struct alignas(16) HotExpBucketBatchW {
    const uint8_t* w13_p[64];
    const uint16_t* w13_s[64];
    const uint8_t* w2_p[64];
    const uint16_t* w2_s[64];
    float tok_w[64][16];
    uint8_t tok_idx[64][16];
    uint8_t tok_cnt[64];
    uint32_t count;
};

__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket1_3bpw_w13_sm86(
    const HotExpBucket1W* __restrict__ d_hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ gu_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t b = d_hb->tok_idx[e];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5, n_grp128 = in_dim >> 7, n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + static_cast<uint64_t>(b) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + static_cast<uint64_t>(b) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + static_cast<uint64_t>(b) * in_dim);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i]; sm_xm[i] = xm32[i]; sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        const uint64_t g_off = static_cast<uint64_t>(b) * n_grp32 + tid;
        sm_xsc[tid] = x_sc[g_off]; sm_xsum[tid] = x_sumq[g_off];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 16u + (tid >> 3);
    const uint32_t lane8 = tid & 7u;
    if (r >= out_dim) return;
    const uint8_t* rp = d_hb->w13_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = d_hb->w13_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane8; sg < n_grp32; sg += 8u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8), sh_hi = sh + 4u;
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) | (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) | (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) | (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) | (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]); im = dp4a_s32_dev(im, u_lo, sm_xm[idx]); il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]); im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]); il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc;
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket1_45bpw_w13_sm86(
    const HotExpBucket1W* __restrict__ d_hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ gu_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4u];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4u];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32u];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32u];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t b = d_hb->tok_idx[e];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5, n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + static_cast<uint64_t>(b) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + static_cast<uint64_t>(b) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + static_cast<uint64_t>(b) * in_dim);
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i]; sm_xm[i] = xm32[i]; sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) {
        const uint64_t g_off = static_cast<uint64_t>(b) * n_grp32 + tid;
        sm_xsc[tid] = x_sc[g_off]; sm_xsum[tid] = x_sumq[g_off];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x * 16u + (tid >> 3);
    const uint32_t lane8 = tid & 7u;
    if (r >= out_dim) return;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(reinterpret_cast<const uint64_t*>(d_hb->w13_p[e]) + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = d_hb->w13_s[e] + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = lane8; g < n_grp32; g += 8u) {
        const ulonglong2 ww = __ldg(&rw2[g]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL, u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]); im = dp4a_s32_dev(im, w4, sm_xm[idx]); il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, st);
    if (lane8 == 0u) gu_out[static_cast<uint64_t>(e) * out_dim + r] = lane_acc;
}

__global__ __launch_bounds__(128, 12)
void inkling2_b16_bucket1_swiglu_h4_q22_sm86(
    const HotExpBucket1W* __restrict__ d_hb,
    const float* __restrict__ gu_in,
    int8_t* __restrict__ m_hi,
    int8_t* __restrict__ m_md,
    int8_t* __restrict__ m_lo,
    float* __restrict__ m_sc,
    int32_t* __restrict__ m_sumq,
    uint32_t inter_dim
) {
    const uint32_t e = blockIdx.y;
    const uint32_t n_grp32 = inter_dim >> 5;
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    if (e >= d_hb->count || g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t base_loc = g * 32u + sub * 4u;
    const float* gu = gu_in + static_cast<uint64_t>(e) * (2u * inter_dim);

    const float a0 = softcapped_swiglu_dev(gu[base_loc + 0u], gu[inter_dim + base_loc + 0u]);
    const float a1 = softcapped_swiglu_dev(gu[base_loc + 1u], gu[inter_dim + base_loc + 1u]);
    const float a2 = softcapped_swiglu_dev(gu[base_loc + 2u], gu[inter_dim + base_loc + 2u]);
    const float a3 = softcapped_swiglu_dev(gu[base_loc + 3u], gu[inter_dim + base_loc + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1, s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    float amax = fmaxf(fmaxf(fabsf(t0), fabsf(t1)), fmaxf(fabsf(t2), fabsf(t3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);

    int32_t q0, q1, q2, q3;
    uint32_t h0, h1, h2, h3, md0, md1, md2, md3, l0, l1, l2, l3;
    quant22_split_f32_to_s8(t0, sc, q0, h0, md0, l0);
    quant22_split_f32_to_s8(t1, sc, q1, h1, md1, l1);
    quant22_split_f32_to_s8(t2, sc, q2, h2, md2, l2);
    quant22_split_f32_to_s8(t3, sc, q3, h3, md3, l3);
    const uint64_t out_off = static_cast<uint64_t>(e) * inter_dim + base_loc;
    *reinterpret_cast<uint32_t*>(m_hi + out_off) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(m_md + out_off) = md0 | (md1 << 8) | (md2 << 16) | (md3 << 24);
    *reinterpret_cast<uint32_t*>(m_lo + out_off) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        const uint64_t g_off = static_cast<uint64_t>(e) * n_grp32 + g;
        m_sc[g_off] = sc; m_sumq[g_off] = qsum;
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket1_3bpw_w2_sm86(
    const HotExpBucket1W* __restrict__ d_hb,
    const int8_t* __restrict__ m_hi,
    const int8_t* __restrict__ m_md,
    const int8_t* __restrict__ m_lo,
    const float* __restrict__ m_sc,
    const int32_t* __restrict__ m_sumq,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MOE_INTER / 4u];
    __shared__ int32_t sm_xm[MOE_INTER / 4u];
    __shared__ int32_t sm_xl[MOE_INTER / 4u];
    __shared__ float   sm_xsc[MOE_INTER / 32u];
    __shared__ int32_t sm_xsum[MOE_INTER / 32u];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5, n_grp128 = in_dim >> 7, n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(m_hi + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(m_md + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(m_lo + static_cast<uint64_t>(e) * in_dim);
    const float* xsc = m_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = m_sumq + static_cast<uint64_t>(e) * n_grp32;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i]; sm_xm[i] = xm32[i]; sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) { sm_xsc[tid] = xsc[tid]; sm_xsum[tid] = xsum[tid]; }
    __syncthreads();

    const uint32_t r = blockIdx.x * 32u + (tid >> 2);
    const uint32_t lane4 = tid & 3u;
    if (r >= out_dim) return;
    const uint8_t* rp = d_hb->w2_p[e] + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = d_hb->w2_s[e] + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane4; sg < n_grp32; sg += 4u) {
        const uint32_t g = sg >> 2, s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);
        uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8), sh_hi = sh + 4u;
            const int32_t u_lo = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh) | (expand_4bits_to_bytes_dev(w_p1 >> sh) << 1) | (expand_4bits_to_bytes_dev(w_p2 >> sh) << 2));
            const int32_t u_hi = static_cast<int32_t>(
                expand_4bits_to_bytes_dev(w_p0 >> sh_hi) | (expand_4bits_to_bytes_dev(w_p1 >> sh_hi) << 1) | (expand_4bits_to_bytes_dev(w_p2 >> sh_hi) << 2));
            const uint32_t idx = sg * 8u + static_cast<uint32_t>(bi * 2);
            ih = dp4a_s32_dev(ih, u_lo, sm_xh[idx]); im = dp4a_s32_dev(im, u_lo, sm_xm[idx]); il = dp4a_s32_dev(il, u_lo, sm_xl[idx]);
            ih = dp4a_s32_dev(ih, u_hi, sm_xh[idx + 1u]); im = dp4a_s32_dev(im, u_hi, sm_xm[idx + 1u]); il = dp4a_s32_dev(il, u_hi, sm_xl[idx + 1u]);
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 4LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[g])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 1);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 2);
    if (lane4 == 0u) {
        const uint32_t b = d_hb->tok_idx[e];
        atomicAdd(&mlp_out_accum[static_cast<uint64_t>(b) * out_dim + r], lane_acc * d_hb->ew[e]);
    }
}

__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket1_45bpw_w2_sm86(
    const HotExpBucket1W* __restrict__ d_hb,
    const int8_t* __restrict__ m_hi,
    const int8_t* __restrict__ m_md,
    const int8_t* __restrict__ m_lo,
    const float* __restrict__ m_sc,
    const int32_t* __restrict__ m_sumq,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MOE_INTER / 4u];
    __shared__ int32_t sm_xm[MOE_INTER / 4u];
    __shared__ int32_t sm_xl[MOE_INTER / 4u];
    __shared__ float   sm_xsc[MOE_INTER / 32u];
    __shared__ int32_t sm_xsum[MOE_INTER / 32u];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5, n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(m_hi + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(m_md + static_cast<uint64_t>(e) * in_dim);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(m_lo + static_cast<uint64_t>(e) * in_dim);
    const float* xsc = m_sc + static_cast<uint64_t>(e) * n_grp32;
    const int32_t* xsum = m_sumq + static_cast<uint64_t>(e) * n_grp32;
    for (uint32_t i = tid; i < n_i32; i += 128u) {
        sm_xh[i] = xh32[i]; sm_xm[i] = xm32[i]; sm_xl[i] = xl32[i];
    }
    if (tid < n_grp32) { sm_xsc[tid] = xsc[tid]; sm_xsum[tid] = xsum[tid]; }
    __syncthreads();

    const uint32_t r = blockIdx.x * 32u + (tid >> 2);
    const uint32_t lane4 = tid & 3u;
    if (r >= out_dim) return;
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(reinterpret_cast<const uint64_t*>(d_hb->w2_p[e]) + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = d_hb->w2_s[e] + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = lane4; sg < n_grp32; sg += 4u) {
        const ulonglong2 ww = __ldg(&rw2[sg]);
        uint64_t w0 = ww.x, w1 = ww.y;
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL, u1 = w1 ^ 0x8888888888888888ULL;
        int32_t ih = 0, im = 0, il = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24));
                const uint32_t idx = sg * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]); im = dp4a_s32_dev(im, w4, sm_xm[idx]); il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[sg]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(__ldg(&rs[sg])) * sm_xsc[sg]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 1);
    lane_acc += __shfl_xor_sync(0xffffffffu, lane_acc, 2);
    if (lane4 == 0u) {
        const uint32_t b = d_hb->tok_idx[e];
        atomicAdd(&mlp_out_accum[static_cast<uint64_t>(b) * out_dim + r], lane_acc * d_hb->ew[e]);
    }
}

// Compact Multi-Token MMA Buckets (col_cap == 8 for cnt in [2..8], col_cap == 16 for cnt in [9..16])
template <bool IS_45BPW, uint32_t COL_CAP>
__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket_w13_mma_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ gu_batch_out, // [count, COL_CAP, out_dim]
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[COL_CAP][32];
    __shared__ __half sm_alo[COL_CAP][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t cnt = d_hb->tok_cnt[e];
    const bool use_nb1 = (COL_CAP > 8u) && (cnt > 8u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_p = d_hb->w13_p[e];
    const uint16_t* w_sc = d_hb->w13_s[e];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            if constexpr (IS_45BPW) {
                const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(w_p);
                uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * sg + mh]);
                heal_w64_dev(w64, local_sec, local_ded);
                if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + sg]));
                const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
                for (int k = 0; k < 8; ++k) dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            } else {
                const uint32_t g = sg >> 2, s = sg & 3u;
                const uint8_t* gp = w_p + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
                uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
                memcpy(&w_p0, gp + s * 4u, 4u);
                memcpy(&w_p1, gp + 16u + s * 4u, 4u);
                memcpy(&w_p2, gp + 32u + s * 4u, 4u);
                uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
                heal_u16_dev(h0, local_sec, local_ded);
                heal_u16_dev(h1, local_sec, local_ded);
                w_p0 = h0 | (h1 << 16);
                w_p2 = ~w_p2;
                if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
                const uint32_t bit_off = mh * 16u;
                const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu, b1 = (w_p1 >> bit_off) & 0xFFFFu, b2 = (w_p2 >> bit_off) & 0xFFFFu;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                        (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                        (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                    dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                    dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
                }
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        const uint32_t total_a = COL_CAP * 32u;
        for (uint32_t idx = tid; idx < total_a; idx += 128u) {
            const uint32_t lb = idx >> 5, kk = idx & 31u;
            if (lb < cnt) {
                const uint32_t rb = d_hb->tok_idx[e][lb];
                sm_ahi[lb][kk] = a_hi_f16[static_cast<uint64_t>(rb) * in_dim + sg * 32u + kk];
                sm_alo[lb][kk] = a_lo_f16[static_cast<uint64_t>(rb) * in_dim + sg * 32u + kk];
            } else {
                sm_ahi[lb][kk] = __float2half_rn(0.0f);
                sm_alo[lb][kk] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            if constexpr (COL_CAP > 8u) {
                if (use_nb1) {
                    const uint32_t c2 = gid + 8u;
                    const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                    const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                    mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                    const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                    const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                    mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
                }
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if constexpr (COL_CAP > 8u) {
            if (use_nb1) {
                d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
                d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    float* g_e = gu_batch_out + static_cast<uint64_t>(e) * COL_CAP * out_dim;
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < cnt) g_e[static_cast<uint64_t>(c0) * out_dim + r0] = d0;
    if (r0 < out_dim && c1 < cnt) g_e[static_cast<uint64_t>(c1) * out_dim + r0] = d1;
    if (r1 < out_dim && c0 < cnt) g_e[static_cast<uint64_t>(c0) * out_dim + r1] = d2;
    if (r1 < out_dim && c1 < cnt) g_e[static_cast<uint64_t>(c1) * out_dim + r1] = d3;
    if constexpr (COL_CAP > 8u) {
        if (use_nb1) {
            if (r0 < out_dim && (c0 + 8u) < cnt) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r0] = d4;
            if (r0 < out_dim && (c1 + 8u) < cnt) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r0] = d5;
            if (r1 < out_dim && (c0 + 8u) < cnt) g_e[static_cast<uint64_t>(c0 + 8u) * out_dim + r1] = d6;
            if (r1 < out_dim && (c1 + 8u) < cnt) g_e[static_cast<uint64_t>(c1 + 8u) * out_dim + r1] = d7;
        }
    }
}

__global__ __launch_bounds__(128, 10)
void inkling2_b16_bucket_swiglu_h4_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const float* __restrict__ gu_batch,
    __half* __restrict__ a_hi_batch,
    __half* __restrict__ a_lo_batch,
    uint32_t inter_dim,
    uint32_t col_cap
) {
    const uint32_t e = blockIdx.z;
    const uint32_t lb = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t g = blockIdx.x * 16u + (tid >> 3);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (e >= d_hb->count || lb >= d_hb->tok_cnt[e] || g >= n_grp32) return;

    const uint32_t sub = tid & 7u;
    const uint64_t gu_off = (static_cast<uint64_t>(e) * col_cap + lb) * (2u * inter_dim) + g * 32u + sub * 4u;
    const float a0 = softcapped_swiglu_dev(gu_batch[gu_off + 0u], gu_batch[gu_off + inter_dim + 0u]);
    const float a1 = softcapped_swiglu_dev(gu_batch[gu_off + 1u], gu_batch[gu_off + inter_dim + 1u]);
    const float a2 = softcapped_swiglu_dev(gu_batch[gu_off + 2u], gu_batch[gu_off + inter_dim + 2u]);
    const float a3 = softcapped_swiglu_dev(gu_batch[gu_off + 3u], gu_batch[gu_off + inter_dim + 3u]);

    const float s01 = a0 + a1, d01 = a0 - a1, s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
    const uint64_t out_off = (static_cast<uint64_t>(e) * col_cap + lb) * inter_dim + g * 32u + sub * 4u;
    const __half h0 = __float2half_rn(t0), h1 = __float2half_rn(t1);
    const __half h2 = __float2half_rn(t2), h3 = __float2half_rn(t3);
    *reinterpret_cast<__half2*>(a_hi_batch + out_off + 0u) = __halves2half2(h0, h1);
    *reinterpret_cast<__half2*>(a_hi_batch + out_off + 2u) = __halves2half2(h2, h3);
    *reinterpret_cast<__half2*>(a_lo_batch + out_off + 0u) = __halves2half2(__float2half_rn(t0 - __half2float(h0)), __float2half_rn(t1 - __half2float(h1)));
    *reinterpret_cast<__half2*>(a_lo_batch + out_off + 2u) = __halves2half2(__float2half_rn(t2 - __half2float(h2)), __float2half_rn(t3 - __half2float(h3)));
}

template <bool IS_45BPW, uint32_t COL_CAP>
__global__ __launch_bounds__(128, 11)
void inkling2_b16_bucket_w2_mma_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const __half* __restrict__ a_hi_batch,
    const __half* __restrict__ a_lo_batch,
    float* __restrict__ mlp_out_accum,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_ahi[COL_CAP][32];
    __shared__ __half sm_alo[COL_CAP][32];
    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t cnt = d_hb->tok_cnt[e];
    const bool use_nb1 = (COL_CAP > 8u) && (cnt > 8u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* w_p = d_hb->w2_p[e];
    const uint16_t* w_sc = d_hb->w2_s[e];
    const __half* ahi_e = a_hi_batch + static_cast<uint64_t>(e) * COL_CAP * in_dim;
    const __half* alo_e = a_lo_batch + static_cast<uint64_t>(e) * COL_CAP * in_dim;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t sg = 0u; sg < n_grp32; ++sg) {
        const uint32_t mr = tid >> 1, mh = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            if constexpr (IS_45BPW) {
                const uint64_t* w_u64 = reinterpret_cast<const uint64_t*>(w_p);
                uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * sg + mh]);
                heal_w64_dev(w64, local_sec, local_ded);
                if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + sg]));
                const uint64_t u64 = w64 ^ 0x8888888888888888ULL;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
                for (int k = 0; k < 8; ++k) dst32[k] = nib2_to_fp16x2_bits_dev(static_cast<uint32_t>(u64 >> (k * 8)), 0x64086408u);
            } else {
                const uint32_t g = sg >> 2, s = sg & 3u;
                const uint8_t* gp = w_p + (static_cast<uint64_t>(row_idx) * n_grp128 + g) * 48u;
                uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
                memcpy(&w_p0, gp + s * 4u, 4u);
                memcpy(&w_p1, gp + 16u + s * 4u, 4u);
                memcpy(&w_p2, gp + 32u + s * 4u, 4u);
                uint32_t h0 = w_p0 & 0xFFFFu, h1 = (w_p0 >> 16) & 0xFFFFu;
                heal_u16_dev(h0, local_sec, local_ded);
                heal_u16_dev(h1, local_sec, local_ded);
                w_p0 = h0 | (h1 << 16);
                w_p2 = ~w_p2;
                if (mh == 0u) sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp128 + g]));
                const uint32_t bit_off = mh * 16u;
                const uint32_t b0 = (w_p0 >> bit_off) & 0xFFFFu, b1 = (w_p1 >> bit_off) & 0xFFFFu, b2 = (w_p2 >> bit_off) & 0xFFFFu;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][bit_off]);
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t u4 = expand_4bits_to_bytes_dev(b0 >> (bi * 4)) |
                                        (expand_4bits_to_bytes_dev(b1 >> (bi * 4)) << 1) |
                                        (expand_4bits_to_bytes_dev(b2 >> (bi * 4)) << 2);
                    dst32[2 * bi + 0] = u4bytes_lo_to_fp16x2_bits_dev(u4, 0x64046404u);
                    dst32[2 * bi + 1] = u4bytes_hi_to_fp16x2_bits_dev(u4, 0x64046404u);
                }
            }
        } else {
            if (mh == 0u) sm_sc[mr] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][mh * 16u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        const uint32_t total_a = COL_CAP * 32u;
        for (uint32_t idx = tid; idx < total_a; idx += 128u) {
            const uint32_t lb = idx >> 5, kk = idx & 31u;
            sm_ahi[lb][kk] = (lb < cnt) ? ahi_e[static_cast<uint64_t>(lb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[lb][kk] = (lb < cnt) ? alo_e[static_cast<uint64_t>(lb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const float sc0 = sm_sc[r0], sc1 = sm_sc[r0 + 8u];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][k1]);
            const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]);
            const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0h, b1h);
            const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]);
            const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0l, b1l);
            if constexpr (COL_CAP > 8u) {
                if (use_nb1) {
                    const uint32_t c2 = gid + 8u;
                    const uint32_t b2h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]);
                    const uint32_t b3h = *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]);
                    mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2h, b3h);
                    const uint32_t b2l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]);
                    const uint32_t b3l = *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]);
                    mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2l, b3l);
                }
            }
        }
        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
        if constexpr (COL_CAP > 8u) {
            if (use_nb1) {
                d4 = fmaf(t4, sc0, d4); d5 = fmaf(t5, sc0, d5);
                d6 = fmaf(t6, sc1, d6); d7 = fmaf(t7, sc1, d7);
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < out_dim && c0 < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c0]) * out_dim + r0], d0 * d_hb->tok_w[e][c0]);
    if (r0 < out_dim && c1 < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c1]) * out_dim + r0], d1 * d_hb->tok_w[e][c1]);
    if (r1 < out_dim && c0 < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c0]) * out_dim + r1], d2 * d_hb->tok_w[e][c0]);
    if (r1 < out_dim && c1 < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c1]) * out_dim + r1], d3 * d_hb->tok_w[e][c1]);
    if constexpr (COL_CAP > 8u) {
        if (use_nb1) {
            if (r0 < out_dim && (c0 + 8u) < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c0 + 8u]) * out_dim + r0], d4 * d_hb->tok_w[e][c0 + 8u]);
            if (r0 < out_dim && (c1 + 8u) < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c1 + 8u]) * out_dim + r0], d5 * d_hb->tok_w[e][c1 + 8u]);
            if (r1 < out_dim && (c0 + 8u) < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c0 + 8u]) * out_dim + r1], d6 * d_hb->tok_w[e][c0 + 8u]);
            if (r1 < out_dim && (c1 + 8u) < cnt) atomicAdd(&mlp_out_accum[static_cast<uint64_t>(d_hb->tok_idx[e][c1 + 8u]) * out_dim + r1], d7 * d_hb->tok_w[e][c1 + 8u]);
        }
    }
}

__global__ __launch_bounds__(128, 12)
void inkling2_save_top8_bm_sm86(
    const uint32_t* __restrict__ exp_ids,
    uint32_t* __restrict__ out_bm,
    uint32_t B
) {
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    if (threadIdx.x == 0u) {
        uint32_t bm[4] = {0u, 0u, 0u, 0u};
        const uint32_t* row = exp_ids + static_cast<uint64_t>(b) * TOP_K_EXPERTS;
#pragma unroll
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
            const uint32_t eid = row[k];
            if (eid < N_EXPERTS) bm[eid >> 5] |= (1u << (eid & 31u));
        }
        uint32_t* dst = out_bm + static_cast<uint64_t>(b) * 4u;
        dst[0] = bm[0]; dst[1] = bm[1]; dst[2] = bm[2]; dst[3] = bm[3];
    }
}

__device__ __forceinline__ float dp4a_dot32_q22_smem_dev(
    int32_t u0, int32_t u1, int32_t u2, int32_t u3,
    int32_t u4, int32_t u5, int32_t u6, int32_t u7,
    const int32_t* xh,
    const int32_t* xm,
    const int32_t* xl,
    float wsc, float xsc, int32_t xsumq, int32_t z_mul
) {
    int32_t ih = dp4a_s32_dev(0,  u0, xh[0]);
    int32_t im = dp4a_s32_dev(0,  u0, xm[0]);
    int32_t il = dp4a_s32_dev(0,  u0, xl[0]);
    ih = dp4a_s32_dev(ih, u1, xh[1]); im = dp4a_s32_dev(im, u1, xm[1]); il = dp4a_s32_dev(il, u1, xl[1]);
    ih = dp4a_s32_dev(ih, u2, xh[2]); im = dp4a_s32_dev(im, u2, xm[2]); il = dp4a_s32_dev(il, u2, xl[2]);
    ih = dp4a_s32_dev(ih, u3, xh[3]); im = dp4a_s32_dev(im, u3, xm[3]); il = dp4a_s32_dev(il, u3, xl[3]);
    ih = dp4a_s32_dev(ih, u4, xh[4]); im = dp4a_s32_dev(im, u4, xm[4]); il = dp4a_s32_dev(il, u4, xl[4]);
    ih = dp4a_s32_dev(ih, u5, xh[5]); im = dp4a_s32_dev(im, u5, xm[5]); il = dp4a_s32_dev(il, u5, xl[5]);
    ih = dp4a_s32_dev(ih, u6, xh[6]); im = dp4a_s32_dev(im, u6, xm[6]); il = dp4a_s32_dev(il, u6, xl[6]);
    ih = dp4a_s32_dev(ih, u7, xh[7]); im = dp4a_s32_dev(im, u7, xm[7]); il = dp4a_s32_dev(il, u7, xl[7]);
    const int32_t tot = (ih << 14) + (im << 7) + il - z_mul * xsumq;
    return static_cast<float>(tot) * (wsc * xsc);
}

__device__ __forceinline__ int32_t unpack4_nib16_dev(uint32_t h) {
    return static_cast<int32_t>((h & 0x000Fu) | ((h & 0x00F0u) << 4) | ((h & 0x0F00u) << 8) | ((h & 0xF000u) << 12));
}

template <bool IS_45BPW, bool IS_W2_ACCUM, uint32_t MAX_C>
__global__ __launch_bounds__(128, 10)
void inkling2_b16_bucket_dp4a_core_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ out_buf,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t tok_start,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[MAX_C][64];
    __shared__ int32_t sm_xm[MAX_C][64];
    __shared__ int32_t sm_xl[MAX_C][64];
    __shared__ float   sm_xsc[MAX_C][8];
    __shared__ int32_t sm_xsum[MAX_C][8];
    __shared__ uint8_t sm_tok[MAX_C];
    __shared__ float   sm_tok_w[MAX_C];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t raw_cnt = static_cast<uint32_t>(d_hb->tok_cnt[e]);
    if (raw_cnt <= tok_start) return;
    const uint32_t cnt = min(MAX_C, raw_cnt - tok_start);
    const uint32_t tid = threadIdx.x;
    if (tid < cnt) {
        sm_tok[tid] = d_hb->tok_idx[e][tok_start + tid];
        if (IS_W2_ACCUM) sm_tok_w[tid] = d_hb->tok_w[e][tok_start + tid];
    }
    const uint8_t* w_base = IS_W2_ACCUM ? d_hb->w2_p[e] : d_hb->w13_p[e];
    const uint16_t* s_base = IS_W2_ACCUM ? d_hb->w2_s[e] : d_hb->w13_s[e];
    __syncthreads();

    const uint32_t r = blockIdx.x * 16u + (tid >> 3);
    const uint32_t lane = tid & 7u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);

    float acc[MAX_C];
#pragma unroll
    for (uint32_t t = 0u; t < MAX_C; ++t) acc[t] = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* row_p = w_base + static_cast<uint64_t>(r) * (IS_45BPW ? (n_grp32 * 16ULL) : (n_grp128 * 48ULL));
    const uint16_t* row_s = s_base + static_cast<uint64_t>(r) * (IS_45BPW ? n_grp32 : n_grp128);

    for (uint32_t tile = 0u; tile < n_grp32; tile += 8u) {
        const uint32_t g_cnt = min(8u, n_grp32 - tile);
#pragma unroll 1
        for (uint32_t idx = tid; idx < cnt * 64u; idx += 128u) {
            const uint32_t t = idx >> 6;
            const uint32_t grp = (idx >> 3) & 7u;
            const uint32_t wk = idx & 7u;
            if (grp < g_cnt) {
                const uint32_t slot_or_tb = IS_W2_ACCUM ? (e * 8u + t) : static_cast<uint32_t>(sm_tok[t]);
                const uint32_t xoff = slot_or_tb * n_i32 + (tile + grp) * 8u + wk;
                sm_xh[t][grp * 8u + wk] = __ldg(&xh32[xoff]);
                sm_xm[t][grp * 8u + wk] = __ldg(&xm32[xoff]);
                sm_xl[t][grp * 8u + wk] = __ldg(&xl32[xoff]);
            }
        }
#pragma unroll 1
        for (uint32_t idx = tid; idx < cnt * 8u; idx += 128u) {
            const uint32_t t = idx >> 3;
            const uint32_t grp = idx & 7u;
            if (grp < g_cnt) {
                const uint32_t slot_or_tb = IS_W2_ACCUM ? (e * 8u + t) : static_cast<uint32_t>(sm_tok[t]);
                const uint32_t soff = slot_or_tb * n_grp32 + tile + grp;
                sm_xsc[t][grp] = __ldg(&x_sc[soff]);
                sm_xsum[t][grp] = __ldg(&x_sumq[soff]);
            }
        }
        __syncthreads();

        const uint32_t sg = tile + lane;
        if (r < out_dim && lane < g_cnt) {
            int32_t u0, u1, u2, u3, u4, u5, u6, u7;
            float wsc;
            if (!IS_45BPW) {
                const uint32_t g128 = sg >> 2;
                const uint32_t s = sg & 3u;
                const uint8_t* gp = row_p + static_cast<uint64_t>(g128) * 48ULL;
                uint32_t wp0 = 0u, wp1 = 0u, wp2 = 0u;
                memcpy(&wp0, gp + s * 4u, 4u);
                memcpy(&wp1, gp + 16u + s * 4u, 4u);
                memcpy(&wp2, gp + 32u + s * 4u, 4u);
                uint32_t h0 = wp0 & 0xFFFFu, h1 = (wp0 >> 16) & 0xFFFFu;
                heal_u16_dev(h0, local_sec, local_ded);
                heal_u16_dev(h1, local_sec, local_ded);
                wp0 = h0 | (h1 << 16);
                wp2 = ~wp2;
                wsc = fp16_bits_to_f32_dev(__ldg(&row_s[g128]));
                u0 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 0)  | (expand_4bits_to_bytes_dev(wp1 >> 0)  << 1) | (expand_4bits_to_bytes_dev(wp2 >> 0)  << 2));
                u1 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 4)  | (expand_4bits_to_bytes_dev(wp1 >> 4)  << 1) | (expand_4bits_to_bytes_dev(wp2 >> 4)  << 2));
                u2 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 8)  | (expand_4bits_to_bytes_dev(wp1 >> 8)  << 1) | (expand_4bits_to_bytes_dev(wp2 >> 8)  << 2));
                u3 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 12) | (expand_4bits_to_bytes_dev(wp1 >> 12) << 1) | (expand_4bits_to_bytes_dev(wp2 >> 12) << 2));
                u4 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 16) | (expand_4bits_to_bytes_dev(wp1 >> 16) << 1) | (expand_4bits_to_bytes_dev(wp2 >> 16) << 2));
                u5 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 20) | (expand_4bits_to_bytes_dev(wp1 >> 20) << 1) | (expand_4bits_to_bytes_dev(wp2 >> 20) << 2));
                u6 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 24) | (expand_4bits_to_bytes_dev(wp1 >> 24) << 1) | (expand_4bits_to_bytes_dev(wp2 >> 24) << 2));
                u7 = static_cast<int32_t>(expand_4bits_to_bytes_dev(wp0 >> 28) | (expand_4bits_to_bytes_dev(wp1 >> 28) << 1) | (expand_4bits_to_bytes_dev(wp2 >> 28) << 2));
            } else {
                const uint64_t* wrow = reinterpret_cast<const uint64_t*>(row_p) + sg * 2u;
                uint64_t w0 = __ldg(&wrow[0]);
                heal_w64_dev(w0, local_sec, local_ded);
                w0 ^= 0x8888888888888888ULL;
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(w0), u0, u1);
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(w0 >> 32), u2, u3);
                uint64_t w1 = __ldg(&wrow[1]);
                heal_w64_dev(w1, local_sec, local_ded);
                w1 ^= 0x8888888888888888ULL;
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(w1), u4, u5);
                unpack4_nib32_prmt_dev(static_cast<uint32_t>(w1 >> 32), u6, u7);
                wsc = fp16_bits_to_f32_dev(__ldg(&row_s[sg]));
            }
#pragma unroll
            for (uint32_t t = 0u; t < MAX_C; ++t) {
                if (t < cnt) {
                    acc[t] += dp4a_dot32_q22_smem_dev(
                        u0, u1, u2, u3, u4, u5, u6, u7,
                        &sm_xh[t][lane * 8u], &sm_xm[t][lane * 8u], &sm_xl[t][lane * 8u],
                        wsc, sm_xsc[t][lane], sm_xsum[t][lane], IS_45BPW ? 8 : 4);
                }
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    if (r >= out_dim) return;

#pragma unroll
    for (uint32_t t = 0u; t < MAX_C; ++t) {
        if (t < cnt) {
            float v = acc[t];
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
            if (lane == 0u) {
                if (IS_W2_ACCUM) {
                    atomicAdd(&out_buf[static_cast<uint64_t>(sm_tok[t]) * out_dim + r],
                              sm_tok_w[t] * v);
                } else {
                    out_buf[(static_cast<uint64_t>(e) * 8u + t) * out_dim + r] = v;
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 10)
void inkling2_b16_bucket_swiglu_q22_batch_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const float* __restrict__ gu_batch,
    int8_t* __restrict__ m_hi,
    int8_t* __restrict__ m_md,
    int8_t* __restrict__ m_lo,
    float* __restrict__ m_sc,
    int32_t* __restrict__ m_sumq,
    uint32_t inter_dim,
    uint32_t tok_start = 0u,
    uint32_t col_cap = 8u
) {
    const uint32_t e = blockIdx.z;
    const uint32_t t = blockIdx.y;
    if (e >= d_hb->count || (tok_start + t) >= d_hb->tok_cnt[e]) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t g32 = blockIdx.x * 4u + (tid >> 5);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (g32 >= n_grp32) return;
    const uint32_t sub = tid & 31u;
    const uint64_t slot = static_cast<uint64_t>(e) * col_cap + t;
    const uint64_t gu_off = slot * (2u * inter_dim) + g32 * 32u + sub;
    const float g = gu_batch[gu_off];
    const float u = gu_batch[gu_off + inter_dim];
    const float val = softcapped_swiglu_dev(g, u);

    const int grp4 = static_cast<int>(sub & ~3u);
    const float x0 = __shfl_sync(0xffffffffu, val, grp4 | 0);
    const float x1 = __shfl_sync(0xffffffffu, val, grp4 | 1);
    const float x2 = __shfl_sync(0xffffffffu, val, grp4 | 2);
    const float x3 = __shfl_sync(0xffffffffu, val, grp4 | 3);
    const uint32_t l4 = sub & 3u;
    const float hv = (l4 == 0u) ? (0.5f * ((x0 + x1) + (x2 + x3)))
                   : ((l4 == 1u) ? (0.5f * ((x0 - x1) + (x2 - x3)))
                   : ((l4 == 2u) ? (0.5f * ((x0 + x1) - (x2 + x3)))
                                 : (0.5f * ((x0 - x1) - (x2 - x3)))));
    float amax = fabsf(hv);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);
    int32_t q_out = 0;
    uint32_t hi = 0u, md = 0u, lo = 0u;
    quant22_split_f32_to_s8(hv, sc, q_out, hi, md, lo);
    int32_t qsum = q_out;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);

    const uint64_t moff = slot * inter_dim + g32 * 32u + sub;
    m_hi[moff] = static_cast<int8_t>(hi);
    m_md[moff] = static_cast<int8_t>(md);
    m_lo[moff] = static_cast<int8_t>(lo);
    if (sub == 0u) {
        const uint64_t soff = slot * n_grp32 + g32;
        m_sc[soff] = sc;
        m_sumq[soff] = qsum;
    }
}

template <bool IS_QKVRG, uint32_t TOK_CAP = 8u>
__global__ __launch_bounds__(128, 10)
void gemm_b16_45bpw_dp4a_q22_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[TOK_CAP][64];
    __shared__ int32_t sm_xm[TOK_CAP][64];
    __shared__ int32_t sm_xl[TOK_CAP][64];
    __shared__ float   sm_xsc[TOK_CAP][8];
    __shared__ int32_t sm_xsum[TOK_CAP][8];

    const uint32_t b_base = blockIdx.y * TOK_CAP;
    if (b_base >= B) return;
    const uint32_t b_cnt = min(TOK_CAP, B - b_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x * 16u + (tid >> 3);
    const uint32_t lane = tid & 7u;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_i32 = in_dim >> 2;
    const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi);
    const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md);
    const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo);
    const ulonglong2* rw2 = reinterpret_cast<const ulonglong2*>(
        w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u));
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;

    float acc[TOK_CAP];
#pragma unroll
    for (uint32_t t = 0u; t < TOK_CAP; ++t) acc[t] = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t tile = 0u; tile < n_grp32; tile += 8u) {
        const uint32_t g_cnt = min(8u, n_grp32 - tile);
        for (uint32_t idx = tid; idx < b_cnt * 64u; idx += 128u) {
            const uint32_t t = idx >> 6;
            const uint32_t grp = (idx >> 3) & 7u;
            const uint32_t wk = idx & 7u;
            if (grp < g_cnt) {
                const uint32_t xoff = (b_base + t) * n_i32 + (tile + grp) * 8u + wk;
                sm_xh[t][grp * 8u + wk] = __ldg(&xh32[xoff]);
                sm_xm[t][grp * 8u + wk] = __ldg(&xm32[xoff]);
                sm_xl[t][grp * 8u + wk] = __ldg(&xl32[xoff]);
            }
        }
        for (uint32_t idx = tid; idx < b_cnt * 8u; idx += 128u) {
            const uint32_t t = idx >> 3;
            const uint32_t grp = idx & 7u;
            if (grp < g_cnt) {
                const uint32_t soff = (b_base + t) * n_grp32 + tile + grp;
                sm_xsc[t][grp] = __ldg(&x_sc[soff]);
                sm_xsum[t][grp] = __ldg(&x_sumq[soff]);
            }
        }
        __syncthreads();

        const uint32_t sg = tile + lane;
        if (r < out_dim && lane < g_cnt) {
            const ulonglong2 ww = __ldg(&rw2[sg]);
            uint64_t w0 = ww.x, w1 = ww.y;
            heal_w64_dev(w0, local_sec, local_ded);
            heal_w64_dev(w1, local_sec, local_ded);
            w0 ^= 0x8888888888888888ULL;
            w1 ^= 0x8888888888888888ULL;
            const float wsc = fp16_bits_to_f32_dev(__ldg(&rs[sg]));
            const int32_t u0 = unpack4_nib16_dev(static_cast<uint32_t>(w0));
            const int32_t u1 = unpack4_nib16_dev(static_cast<uint32_t>(w0 >> 16));
            const int32_t u2 = unpack4_nib16_dev(static_cast<uint32_t>(w0 >> 32));
            const int32_t u3 = unpack4_nib16_dev(static_cast<uint32_t>(w0 >> 48));
            const int32_t u4 = unpack4_nib16_dev(static_cast<uint32_t>(w1));
            const int32_t u5 = unpack4_nib16_dev(static_cast<uint32_t>(w1 >> 16));
            const int32_t u6 = unpack4_nib16_dev(static_cast<uint32_t>(w1 >> 32));
            const int32_t u7 = unpack4_nib16_dev(static_cast<uint32_t>(w1 >> 48));
#pragma unroll
            for (uint32_t t = 0u; t < TOK_CAP; ++t) {
                if (t < b_cnt) {
                    acc[t] += dp4a_dot32_q22_smem_dev(
                        u0, u1, u2, u3, u4, u5, u6, u7,
                        &sm_xh[t][lane * 8u], &sm_xm[t][lane * 8u], &sm_xl[t][lane * 8u],
                        wsc, sm_xsc[t][lane], sm_xsum[t][lane], 8);
                }
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    if (r >= out_dim) return;

    float* seg_ptr = y_out;
    uint32_t seg_off = 0u, seg_dim = out_dim;
    if (IS_QKVRG) {
        if (r < 3072u) { seg_ptr = y_out; seg_off = 0u; seg_dim = Q_DIM; }
        else if (r < 4096u) { seg_ptr = k_out; seg_off = 3072u; seg_dim = KV_DIM; }
        else if (r < 5120u) { seg_ptr = v_out; seg_off = 4096u; seg_dim = KV_DIM; }
        else if (r < 5504u) { seg_ptr = r_out; seg_off = 5120u; seg_dim = REL_DIM; }
        else { seg_ptr = g_out; seg_off = 5504u; seg_dim = Q_DIM; }
    }
    const uint32_t rr = r - seg_off;
#pragma unroll
    for (uint32_t t = 0u; t < TOK_CAP; ++t) {
        if (t < b_cnt) {
            float v = acc[t];
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
            if (lane == 0u) {
                if (!IS_QKVRG && softcap > 0.0f) v = softcap * tanhf(v / softcap);
                seg_ptr[static_cast<uint64_t>(b_base + t) * seg_dim + rr] = v;
            }
        }
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8_dev(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3));
}

__device__ __forceinline__ uint32_t unpack4_s8_nib_dev(uint32_t b2) {
    const uint32_t u4 = (b2 & 0x0Fu) | (((b2 >> 4) & 0x0Fu) << 8) |
                        (((b2 >> 8) & 0x0Fu) << 16) | (((b2 >> 12) & 0x0Fu) << 24);
    return (u4 + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t expand_4bits_fast_dev(uint32_t x) {
    return ((x & 0x0Fu) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ uint32_t unpack4_3bpw_s8_dev(uint32_t wp0_4, uint32_t wp1_4, uint32_t wp2_4) {
    const uint32_t b0 = expand_4bits_fast_dev(wp0_4);
    const uint32_t b1 = expand_4bits_fast_dev(wp1_4);
    const uint32_t b2 = expand_4bits_fast_dev(wp2_4);
    return b0 | (b1 << 1) | (b2 * 0xFCu);
}

template <bool IS_QKVRG>
__global__ __launch_bounds__(128, 10)
void gemm_b16_45bpw_imma_k64_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    float* __restrict__ y_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
    float softcap,
    HoloSphereRazorCanary64* canary,
    uint32_t in_seg_stride_b = 0u,
    uint32_t in_seg_stride_sc = 0u
) {
    __shared__ int8_t sm_w[64][64];
    __shared__ float  sm_sc[64][2];
    __shared__ int8_t sm_xh[16][64];
    __shared__ int8_t sm_xm[16][64];
    __shared__ int8_t sm_xl[16][64];
    __shared__ float  sm_xsc[16][2];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5, lane = tid & 31u, gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    if constexpr (IS_QKVRG) {
        if (in_seg_stride_b > 0u) {
            const uint32_t seg = (m_base >= 3072u && m_base < 4096u) ? 1u
                               : ((m_base >= 4096u && m_base < 5120u) ? 2u : 0u);
            x_hi += static_cast<uint64_t>(seg) * in_seg_stride_b;
            x_md += static_cast<uint64_t>(seg) * in_seg_stride_b;
            x_lo += static_cast<uint64_t>(seg) * in_seg_stride_b;
            x_sc += static_cast<uint64_t>(seg) * in_seg_stride_sc;
        }
    }
    const uint32_t n_grp32 = in_dim >> 5;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g0 = 0u; g0 < n_grp32; g0 += 2u) {
        const uint32_t mr = tid >> 1, gs = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint32_t g = g0 + gs;
            ulonglong2 ww = __ldg(reinterpret_cast<const ulonglong2*>(
                w_u64 + static_cast<uint64_t>(row_idx) * (n_grp32 * 2u)) + g);
            uint64_t w0 = static_cast<uint64_t>(ww.x), w1 = static_cast<uint64_t>(ww.y);
            heal_w64_dev(w0, local_sec, local_ded);
            heal_w64_dev(w1, local_sec, local_ded);
            sm_sc[mr][gs] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
            const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][gs * 32u]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst32[k]     = unpack4_s8_nib_dev(static_cast<uint32_t>(u0 >> (k * 16)));
                dst32[4 + k] = unpack4_s8_nib_dev(static_cast<uint32_t>(u1 >> (k * 16)));
            }
        } else {
            sm_sc[mr][gs] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][gs * 32u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        {
            const uint32_t bb = tid >> 3, wk = (tid & 7u) * 8u;
            if (bb < B) {
                const uint64_t off = static_cast<uint64_t>(bb) * in_dim + g0 * 32u + wk;
                *reinterpret_cast<uint2*>(&sm_xh[bb][wk]) = *reinterpret_cast<const uint2*>(x_hi + off);
                *reinterpret_cast<uint2*>(&sm_xm[bb][wk]) = *reinterpret_cast<const uint2*>(x_md + off);
                *reinterpret_cast<uint2*>(&sm_xl[bb][wk]) = *reinterpret_cast<const uint2*>(x_lo + off);
                if (wk == 0u) {
                    sm_xsc[bb][0] = __ldg(&x_sc[static_cast<uint64_t>(bb) * n_grp32 + g0]);
                    sm_xsc[bb][1] = __ldg(&x_sc[static_cast<uint64_t>(bb) * n_grp32 + g0 + 1u]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm_xh[bb][wk]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_xm[bb][wk]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_xl[bb][wk]) = make_uint2(0u, 0u);
                if (wk == 0u) { sm_xsc[bb][0] = 0.0f; sm_xsc[bb][1] = 0.0f; }
            }
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
#pragma unroll
        for (int gs = 0; gs < 2; ++gs) {
            const uint32_t ko = gs * 32u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][ko + tid4 * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][ko + tid4 * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][ko + 16u + tid4 * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][ko + 16u + tid4 * 4u]);
            int32_t ih0=0,ih1=0,ih2=0,ih3=0, im0=0,im1=0,im2=0,im3=0, il0=0,il1=0,il2=0,il3=0;
            mma_m16n8k32_s8_dev(ih0,ih1,ih2,ih3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xh[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xh[gid][ko + 16u + tid4 * 4u]));
            mma_m16n8k32_s8_dev(im0,im1,im2,im3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xm[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xm[gid][ko + 16u + tid4 * 4u]));
            mma_m16n8k32_s8_dev(il0,il1,il2,il3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xl[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xl[gid][ko + 16u + tid4 * 4u]));
            const float sc0 = sm_sc[r0][gs], sc1 = sm_sc[r0 + 8u][gs];
            const float xsc0 = sm_xsc[tid4 * 2u][gs], xsc1 = sm_xsc[tid4 * 2u + 1u][gs];
            d0 += static_cast<float>((ih0 << 14) + (im0 << 7) + il0) * (sc0 * xsc0);
            d1 += static_cast<float>((ih1 << 14) + (im1 << 7) + il1) * (sc0 * xsc1);
            d2 += static_cast<float>((ih2 << 14) + (im2 << 7) + il2) * (sc1 * xsc0);
            d3 += static_cast<float>((ih3 << 14) + (im3 << 7) + il3) * (sc1 * xsc1);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                ih0=ih1=ih2=ih3=im0=im1=im2=im3=il0=il1=il2=il3=0;
                mma_m16n8k32_s8_dev(ih0,ih1,ih2,ih3, a0,a1,a2,a3,
                    *reinterpret_cast<const uint32_t*>(&sm_xh[c2][ko + tid4 * 4u]),
                    *reinterpret_cast<const uint32_t*>(&sm_xh[c2][ko + 16u + tid4 * 4u]));
                mma_m16n8k32_s8_dev(im0,im1,im2,im3, a0,a1,a2,a3,
                    *reinterpret_cast<const uint32_t*>(&sm_xm[c2][ko + tid4 * 4u]),
                    *reinterpret_cast<const uint32_t*>(&sm_xm[c2][ko + 16u + tid4 * 4u]));
                mma_m16n8k32_s8_dev(il0,il1,il2,il3, a0,a1,a2,a3,
                    *reinterpret_cast<const uint32_t*>(&sm_xl[c2][ko + tid4 * 4u]),
                    *reinterpret_cast<const uint32_t*>(&sm_xl[c2][ko + 16u + tid4 * 4u]));
                const float xsc2 = sm_xsc[8u + tid4 * 2u][gs], xsc3 = sm_xsc[8u + tid4 * 2u + 1u][gs];
                d4 += static_cast<float>((ih0 << 14) + (im0 << 7) + il0) * (sc0 * xsc2);
                d5 += static_cast<float>((ih1 << 14) + (im1 << 7) + il1) * (sc0 * xsc3);
                d6 += static_cast<float>((ih2 << 14) + (im2 << 7) + il2) * (sc1 * xsc2);
                d7 += static_cast<float>((ih3 << 14) + (im3 << 7) + il3) * (sc1 * xsc3);
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);

    float* seg_ptr = y_out;
    uint32_t seg_off = 0u, seg_dim = out_dim;
    if (IS_QKVRG) {
        if (m_base < 3072u) { seg_ptr = y_out; seg_off = 0u; seg_dim = Q_DIM; }
        else if (m_base < 4096u) { seg_ptr = k_out; seg_off = 3072u; seg_dim = KV_DIM; }
        else if (m_base < 5120u) { seg_ptr = v_out; seg_off = 4096u; seg_dim = KV_DIM; }
        else if (m_base < 5504u) { seg_ptr = r_out; seg_off = 5120u; seg_dim = REL_DIM; }
        else { seg_ptr = g_out; seg_off = 5504u; seg_dim = Q_DIM; }
    }
    auto cap = [&](float v) -> float { return (!IS_QKVRG && softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v; };
    const uint32_t gr0 = m_base + wid * 16u + gid, gr1 = gr0 + 8u;
    const uint32_t r0 = gr0 - seg_off, r1 = gr1 - seg_off, c0 = tid4 * 2u, c1 = c0 + 1u;
    if (gr0 < out_dim && c0 < B) seg_ptr[static_cast<uint64_t>(c0) * seg_dim + r0] = cap(d0);
    if (gr0 < out_dim && c1 < B) seg_ptr[static_cast<uint64_t>(c1) * seg_dim + r0] = cap(d1);
    if (gr1 < out_dim && c0 < B) seg_ptr[static_cast<uint64_t>(c0) * seg_dim + r1] = cap(d2);
    if (gr1 < out_dim && c1 < B) seg_ptr[static_cast<uint64_t>(c1) * seg_dim + r1] = cap(d3);
    if (B > 8u) {
        if (gr0 < out_dim && (c0 + 8u) < B) seg_ptr[static_cast<uint64_t>(c0 + 8u) * seg_dim + r0] = cap(d4);
        if (gr0 < out_dim && (c1 + 8u) < B) seg_ptr[static_cast<uint64_t>(c1 + 8u) * seg_dim + r0] = cap(d5);
        if (gr1 < out_dim && (c0 + 8u) < B) seg_ptr[static_cast<uint64_t>(c0 + 8u) * seg_dim + r1] = cap(d6);
        if (gr1 < out_dim && (c1 + 8u) < B) seg_ptr[static_cast<uint64_t>(c1 + 8u) * seg_dim + r1] = cap(d7);
    }
}

template <bool IS_45BPW, bool IS_W2_ACCUM, uint32_t COL_CAP>
__global__ __launch_bounds__(128, 10)
void inkling2_b16_bucket_imma_k64_sm86(
    const HotExpBucketBatchW* __restrict__ d_hb,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    float* __restrict__ out_buf,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int8_t  sm_w[64][64];
    __shared__ float   sm_sc[64][2];
    __shared__ int8_t  sm_xh[COL_CAP][64];
    __shared__ int8_t  sm_xm[COL_CAP][64];
    __shared__ int8_t  sm_xl[COL_CAP][64];
    __shared__ float   sm_xsc[COL_CAP][2];
    __shared__ uint8_t sm_tok[COL_CAP];
    __shared__ float   sm_wgt[COL_CAP];

    const uint32_t e = blockIdx.y;
    if (e >= d_hb->count) return;
    const uint32_t cnt = static_cast<uint32_t>(d_hb->tok_cnt[e]);
    const uint32_t tid = threadIdx.x;
    if (tid < cnt) {
        sm_tok[tid] = d_hb->tok_idx[e][tid];
        if (IS_W2_ACCUM) sm_wgt[tid] = d_hb->tok_w[e][tid];
    }
    __syncthreads();

    const uint32_t wid = tid >> 5, lane = tid & 31u, gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t n_grp32 = in_dim >> 5, n_grp128 = in_dim >> 7;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g0 = 0u; g0 < n_grp32; g0 += 2u) {
        const uint32_t mr = tid >> 1, gs = tid & 1u, row_idx = m_base + mr;
        if (row_idx < out_dim) {
            const uint8_t* w_base = IS_W2_ACCUM ? d_hb->w2_p[e] : d_hb->w13_p[e];
            const uint16_t* s_base = IS_W2_ACCUM ? d_hb->w2_s[e] : d_hb->w13_s[e];
            if constexpr (IS_45BPW) {
                const uint32_t g = g0 + gs;
                const uint64_t* rw64 = reinterpret_cast<const uint64_t*>(w_base);
                ulonglong2 ww = __ldg(reinterpret_cast<const ulonglong2*>(rw64 + static_cast<uint64_t>(row_idx) * (n_grp32 * 2u)) + g);
                uint64_t w0 = static_cast<uint64_t>(ww.x), w1 = static_cast<uint64_t>(ww.y);
                heal_w64_dev(w0, local_sec, local_ded);
                heal_w64_dev(w1, local_sec, local_ded);
                sm_sc[mr][gs] = fp16_bits_to_f32_dev(__ldg(&s_base[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
                const uint64_t u0 = w0 ^ 0x8888888888888888ULL, u1 = w1 ^ 0x8888888888888888ULL;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][gs * 32u]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dst32[k]     = unpack4_s8_nib_dev(static_cast<uint32_t>(u0 >> (k * 16)));
                    dst32[4 + k] = unpack4_s8_nib_dev(static_cast<uint32_t>(u1 >> (k * 16)));
                }
            } else {
                const uint32_t g = g0 >> 2, s = (g0 & 2u) + gs;
                const uint32_t sc_idx = row_idx * n_grp128 + g;
                const uint8_t* gp = w_base + static_cast<uint64_t>(sc_idx) * 48u;
                uint32_t wp0 = *reinterpret_cast<const uint32_t*>(gp + s * 4u);
                uint32_t wp1 = *reinterpret_cast<const uint32_t*>(gp + 16u + s * 4u);
                uint32_t wp2 = *reinterpret_cast<const uint32_t*>(gp + 32u + s * 4u);
                uint32_t h0 = wp0 & 0xFFFFu, h1 = (wp0 >> 16) & 0xFFFFu;
                heal_u16_dev(h0, local_sec, local_ded);
                heal_u16_dev(h1, local_sec, local_ded);
                wp0 = h0 | (h1 << 16);
                sm_sc[mr][gs] = fp16_bits_to_f32_dev(__ldg(&s_base[sc_idx]));
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][gs * 32u]);
#pragma unroll
                for (int bi = 0; bi < 8; ++bi) {
                    const uint32_t sh = static_cast<uint32_t>(bi * 4);
                    dst32[bi] = unpack4_3bpw_s8_dev(wp0 >> sh, wp1 >> sh, wp2 >> sh);
                }
            }
        } else {
            sm_sc[mr][gs] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sm_w[mr][gs * 32u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst32[k] = 0u;
        }
        for (uint32_t idx = tid; idx < COL_CAP * 8u; idx += 128u) {
            const uint32_t bb = idx >> 3, wk = (idx & 7u) * 8u;
            if (bb < cnt) {
                const uint32_t tok = IS_W2_ACCUM ? (e * COL_CAP + bb) : static_cast<uint32_t>(sm_tok[bb]);
                const uint64_t off = static_cast<uint64_t>(tok) * in_dim + g0 * 32u + wk;
                *reinterpret_cast<uint2*>(&sm_xh[bb][wk]) = *reinterpret_cast<const uint2*>(x_hi + off);
                *reinterpret_cast<uint2*>(&sm_xm[bb][wk]) = *reinterpret_cast<const uint2*>(x_md + off);
                *reinterpret_cast<uint2*>(&sm_xl[bb][wk]) = *reinterpret_cast<const uint2*>(x_lo + off);
                if ((idx & 7u) < 2u) sm_xsc[bb][idx & 1u] = __ldg(&x_sc[static_cast<uint64_t>(tok) * n_grp32 + g0 + (idx & 1u)]);
            } else {
                *reinterpret_cast<uint2*>(&sm_xh[bb][wk]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_xm[bb][wk]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_xl[bb][wk]) = make_uint2(0u, 0u);
                if ((idx & 7u) < 2u) sm_xsc[bb][idx & 1u] = 0.0f;
            }
        }
        __syncthreads();
        const uint32_t r0 = wid * 16u + gid;
        const bool use_nb1 = (COL_CAP > 8u) && (cnt > 8u);
#pragma unroll
        for (uint32_t gs = 0u; gs < 2u; ++gs) {
            const uint32_t ko = gs * 32u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][ko + tid4 * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][ko + tid4 * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][ko + 16u + tid4 * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r0 + 8u][ko + 16u + tid4 * 4u]);
            int32_t ih0=0,ih1=0,ih2=0,ih3=0, im0=0,im1=0,im2=0,im3=0, il0=0,il1=0,il2=0,il3=0;
            mma_m16n8k32_s8_dev(ih0,ih1,ih2,ih3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xh[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xh[gid][ko + 16u + tid4 * 4u]));
            mma_m16n8k32_s8_dev(im0,im1,im2,im3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xm[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xm[gid][ko + 16u + tid4 * 4u]));
            mma_m16n8k32_s8_dev(il0,il1,il2,il3, a0,a1,a2,a3,
                *reinterpret_cast<const uint32_t*>(&sm_xl[gid][ko + tid4 * 4u]),
                *reinterpret_cast<const uint32_t*>(&sm_xl[gid][ko + 16u + tid4 * 4u]));
            const float sc0 = sm_sc[r0][gs], sc1 = sm_sc[r0 + 8u][gs];
            const float xsc0 = sm_xsc[tid4 * 2u][gs], xsc1 = sm_xsc[tid4 * 2u + 1u][gs];
            d0 += static_cast<float>((ih0 << 14) + (im0 << 7) + il0) * (sc0 * xsc0);
            d1 += static_cast<float>((ih1 << 14) + (im1 << 7) + il1) * (sc0 * xsc1);
            d2 += static_cast<float>((ih2 << 14) + (im2 << 7) + il2) * (sc1 * xsc0);
            d3 += static_cast<float>((ih3 << 14) + (im3 << 7) + il3) * (sc1 * xsc1);
            if constexpr (COL_CAP > 8u) {
                if (use_nb1) {
                    const uint32_t c2 = gid + 8u;
                    ih0=ih1=ih2=ih3=im0=im1=im2=im3=il0=il1=il2=il3=0;
                    mma_m16n8k32_s8_dev(ih0,ih1,ih2,ih3, a0,a1,a2,a3,
                        *reinterpret_cast<const uint32_t*>(&sm_xh[c2][ko + tid4 * 4u]),
                        *reinterpret_cast<const uint32_t*>(&sm_xh[c2][ko + 16u + tid4 * 4u]));
                    mma_m16n8k32_s8_dev(im0,im1,im2,im3, a0,a1,a2,a3,
                        *reinterpret_cast<const uint32_t*>(&sm_xm[c2][ko + tid4 * 4u]),
                        *reinterpret_cast<const uint32_t*>(&sm_xm[c2][ko + 16u + tid4 * 4u]));
                    mma_m16n8k32_s8_dev(il0,il1,il2,il3, a0,a1,a2,a3,
                        *reinterpret_cast<const uint32_t*>(&sm_xl[c2][ko + tid4 * 4u]),
                        *reinterpret_cast<const uint32_t*>(&sm_xl[c2][ko + 16u + tid4 * 4u]));
                    const float xsc2 = sm_xsc[8u + tid4 * 2u][gs], xsc3 = sm_xsc[8u + tid4 * 2u + 1u][gs];
                    d4 += static_cast<float>((ih0 << 14) + (im0 << 7) + il0) * (sc0 * xsc2);
                    d5 += static_cast<float>((ih1 << 14) + (im1 << 7) + il1) * (sc0 * xsc3);
                    d6 += static_cast<float>((ih2 << 14) + (im2 << 7) + il2) * (sc1 * xsc2);
                    d7 += static_cast<float>((ih3 << 14) + (im3 << 7) + il3) * (sc1 * xsc3);
                }
            }
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);

    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u, c0 = tid4 * 2u, c1 = c0 + 1u;
    auto wr = [&](uint32_t rr, uint32_t cc, float val) {
        if (rr < out_dim && cc < cnt) {
            if (IS_W2_ACCUM) atomicAdd(&out_buf[static_cast<uint64_t>(sm_tok[cc]) * out_dim + rr], sm_wgt[cc] * val);
            else             out_buf[(static_cast<uint64_t>(e) * COL_CAP + cc) * out_dim + rr] = val;
        }
    };
    wr(r0, c0, d0); wr(r0, c1, d1); wr(r1, c0, d2); wr(r1, c1, d3);
    if constexpr (COL_CAP > 8u) {
        wr(r0, c0 + 8u, d4); wr(r0, c1 + 8u, d5); wr(r1, c0 + 8u, d6); wr(r1, c1 + 8u, d7);
    }
}

// ============================================================================
// Silqing 2.0: Triple-BF16 Split-K MMA + Full-128D H_8 x Had.16.3 KV
// ============================================================================

__global__ __launch_bounds__(128, 10)
void gemm_b16_bf16_triple_splitk_mma_sm86(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ a_hi_bf16,
    const uint16_t* __restrict__ a_md_bf16,
    const uint16_t* __restrict__ a_lo_bf16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B
) {
    __shared__ uint16_t sm_w[16][128];
    __shared__ uint16_t sm_ahi[16][128];
    __shared__ uint16_t sm_amd[16][128];
    __shared__ uint16_t sm_alo[16][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t m_base = blockIdx.x * 16u;
    const uint32_t n_u8_k = in_dim >> 7;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    for (uint32_t kblk = 0u; kblk < n_u8_k; ++kblk) {
        const uint32_t k_off = kblk * 128u;
#pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t u = tid + pass * 128u;
            const uint32_t mr = u >> 4;
            const uint32_t kk = (u & 15u) * 8u;
            const uint32_t row_idx = m_base + mr;
            *reinterpret_cast<uint4*>(&sm_w[mr][kk]) = (row_idx < out_dim)
                ? __ldg(reinterpret_cast<const uint4*>(&w_bf16[static_cast<uint64_t>(row_idx) * in_dim + k_off + kk]))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint64_t a_off = static_cast<uint64_t>(mr) * in_dim + k_off + kk;
            *reinterpret_cast<uint4*>(&sm_ahi[mr][kk]) = (mr < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_hi_bf16[a_off])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_amd[mr][kk]) = (mr < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_md_bf16[a_off])) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_alo[mr][kk]) = (mr < B)
                ? __ldg(reinterpret_cast<const uint4*>(&a_lo_bf16[a_off])) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint32_t w_col = wid * 32u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = w_col + ks * 16u + tid4 * 2u, k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[gid][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[gid + 8u][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[gid][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[gid + 8u][k1]);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k0]),
                *reinterpret_cast<const uint32_t*>(&sm_ahi[gid][k1]));
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&sm_amd[gid][k0]),
                *reinterpret_cast<const uint32_t*>(&sm_amd[gid][k1]));
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k0]),
                *reinterpret_cast<const uint32_t*>(&sm_alo[gid][k1]));
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k0]),
                    *reinterpret_cast<const uint32_t*>(&sm_ahi[c2][k1]));
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&sm_amd[c2][k0]),
                    *reinterpret_cast<const uint32_t*>(&sm_amd[c2][k1]));
                mma_m16n8k16_bf16_dev(d4, d5, d6, d7, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k0]),
                    *reinterpret_cast<const uint32_t*>(&sm_alo[c2][k1]));
            }
        }
        __syncthreads();
    }
    float* sm_red = reinterpret_cast<float*>(&sm_w[0][0]);
    const uint32_t r0 = gid, r1 = gid + 8u, c0 = tid4 * 2u, c1 = c0 + 1u;
    auto sw = [&](uint32_t rr, uint32_t cc, float val) {
        sm_red[(wid * 16u + rr) * 16u + cc] = val;
    };
    sw(r0, c0, d0); sw(r0, c1, d1); sw(r1, c0, d2); sw(r1, c1, d3);
    if (B > 8u) {
        sw(r0, c0 + 8u, d4); sw(r0, c1 + 8u, d5); sw(r1, c0 + 8u, d6); sw(r1, c1 + 8u, d7);
    }
    __syncthreads();
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t rr = half * 8u + (tid >> 4);
        const uint32_t cc = tid & 15u;
        const uint32_t gr = m_base + rr;
        if (gr < out_dim && cc < B) {
            const float v0 = sm_red[(0u * 16u + rr) * 16u + cc];
            const float v1 = sm_red[(1u * 16u + rr) * 16u + cc];
            const float v2 = sm_red[(2u * 16u + rr) * 16u + cc];
            const float v3 = sm_red[(3u * 16u + rr) * 16u + cc];
            y_out[static_cast<uint64_t>(cc) * out_dim + gr] = (v0 + v1) + (v2 + v3);
        }
    }
}

__constant__ uint16_t c_had163_row_neg[16] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x17E8u, 0x8B74u, 0x639Cu, 0x2DD2u, 0xC53Au, 0x59A6u, 0xB14Eu
};

__constant__ uint16_t c_had163_col_neg[16] = {
    0x0000u, 0xF0AAu, 0xCCCCu, 0xAA66u, 0x3CF0u, 0x665Au, 0x963Cu, 0x5A96u,
    0xFF00u, 0x0FAAu, 0x33CCu, 0x5566u, 0xC3F0u, 0x995Au, 0x693Cu, 0xA596u
};

__constant__ float c_kv_k_cent[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};

__constant__ float c_kv_v_cent[8] = {
    -1.5104176f, -0.4527800f,  0.4527800f,  1.5104176f,
     0.0f,        0.0f,        0.0f,        0.0f
};

__constant__ uint32_t c_kv_k_dmask[24][4];
__constant__ uint32_t c_kv_k_smask[24][4];
__constant__ uint32_t c_kv_v_dmask[24][4];
__constant__ uint32_t c_kv_v_smask[24][4];

SILQ_DEV_INLINE float fp8_e4m3fn_to_f32_dev(uint8_t b) {
    if (b == 0u) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 15u && m == 7u) return nanf("");
    if (e == 0u) return static_cast<float>(m) * 0.001953125f; // 2^-9
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

SILQ_DEV_INLINE uint8_t f32_to_fp8_e4m3fn_pos_dev(float x) {
    if (!(x > 0.0f)) return 0u;
    x = fminf(fmaxf(x, 0.001953125f), 448.0f);
    const uint32_t bits = __float_as_uint(x);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    if (exp < -6) {
        const uint32_t q = static_cast<uint32_t>(__float2int_rn(x * 512.0f));
        return static_cast<uint8_t>(q);
    }
    uint32_t fp8_e = static_cast<uint32_t>(exp + 7);
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t m3 = mant >> 20;
    const uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++m3;
        if (m3 == 8u) { m3 = 0u; ++fp8_e; }
    }
    if (fp8_e > 15u || (fp8_e == 15u && m3 > 6u)) return 0x7Eu;
    return static_cast<uint8_t>((fp8_e << 3) | m3);
}

SILQ_DEV_INLINE float fp8_e5m2_to_f32_dev(uint8_t b) {
    if (b == 0u) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(b) >> 2) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x3u;
    if (e == 31u) return (m == 0u) ? INFINITY : nanf("");
    if (e == 0u) return static_cast<float>(m) * 1.52587890625e-5f; // 2^-16
    return __uint_as_float(((e + 112u) << 23) | (m << 21));
}

SILQ_DEV_INLINE uint8_t f32_to_fp8_e5m2_pos_dev(float x) {
    if (!(x > 0.0f)) return 0u;
    x = fminf(fmaxf(x, 1.52587890625e-5f), 57344.0f);
    const uint32_t bits = __float_as_uint(x);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    if (exp < -14) {
        const uint32_t q = static_cast<uint32_t>(__float2int_rn(x * 65536.0f));
        return static_cast<uint8_t>(q);
    }
    uint32_t fp8_e = static_cast<uint32_t>(exp + 15);
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t m2 = mant >> 21;
    const uint32_t rem = mant & 0x1FFFFFu;
    if (rem > 0x100000u || (rem == 0x100000u && (m2 & 1u) != 0u)) {
        ++m2;
        if (m2 == 4u) { m2 = 0u; ++fp8_e; }
    }
    if (fp8_e > 30u) return 0x7Bu;
    return static_cast<uint8_t>((fp8_e << 2) | m2);
}

SILQ_DEV_INLINE float h8_had163_fwd_128_dev(
    float val, uint32_t d, const uint32_t d_mask[4], const uint32_t s_mask[4], float sm[128]
) {
    const uint32_t w = d >> 5, bit = d & 31u;
    sm[d] = (((d_mask[w] >> bit) & 1u) != 0u) ? -val : val;
    __syncthreads();
    const uint32_t blk = d >> 4;
    const uint32_t r = d & 15u;
    const uint16_t rmask = c_had163_row_neg[r];
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t c = 0u; c < 16u; ++c) {
        const float v = sm[blk * 16u + c];
        acc += (((rmask >> c) & 1u) != 0u) ? -v : v;
    }
    acc = (((s_mask[w] >> bit) & 1u) != 0u) ? -acc : acc;
    __syncthreads();
    sm[d] = acc;
    __syncthreads();
    float y = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const float v = sm[c * 16u + r];
        y += ((__popc(blk & c) & 1) != 0) ? -v : v;
    }
    __syncthreads();
    return y * 0.08838834764831845f;
}

SILQ_DEV_INLINE float h8_had163_inv_128_dev(
    float val, uint32_t d, const uint32_t d_mask[4], const uint32_t s_mask[4], float sm[128]
) {
    const uint32_t w = d >> 5, bit = d & 31u;
    sm[d] = val;
    __syncthreads();
    const uint32_t blk = d >> 4;
    const uint32_t r = d & 15u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const float v = sm[c * 16u + r];
        acc += ((__popc(blk & c) & 1) != 0) ? -v : v;
    }
    acc = (((s_mask[w] >> bit) & 1u) != 0u) ? -acc : acc;
    __syncthreads();
    sm[d] = acc;
    __syncthreads();
    const uint16_t cmask = c_had163_col_neg[r];
    float x = 0.0f;
#pragma unroll 4
    for (uint32_t c = 0u; c < 16u; ++c) {
        const float v = sm[blk * 16u + c];
        x += (((cmask >> c) & 1u) != 0u) ? -v : v;
    }
    x = (((d_mask[w] >> bit) & 1u) != 0u) ? -x : x;
    __syncthreads();
    return x * 0.08838834764831845f;
}

SILQ_DEV_INLINE uint32_t quant3_index_dev(float yn, const float c[8]) {
    uint32_t q = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 7u; ++i) {
        q += (yn >= 0.5f * (c[i] + c[i + 1u])) ? 1u : 0u;
    }
    return q;
}

SILQ_DEV_INLINE uint32_t quant2_index_dev(float yn, const float c[4]) {
    const float t_mid = 0.5f * (c[2] + c[3]);
    return ((yn >= -t_mid) ? 1u : 0u) + ((yn >= 0.0f) ? 1u : 0u) + ((yn >= t_mid) ? 1u : 0u);
}

// Fused Q/Rel/K/V norm + Full-128D H_8 x Had.16.3 bit-packed KV ring write (v_bits in {2, 3})
__global__ __launch_bounds__(128, 10)
void inkling2_qkv_norm_kv_write_h8had163_sm86(
    float* __restrict__ q_io,
    const uint16_t* __restrict__ q_sc_bf16,
    float* __restrict__ k_io,
    float* __restrict__ v_io,
    float* __restrict__ rel_io,
    const uint16_t* __restrict__ r_sc_bf16,
    uint8_t* __restrict__ kv_quant_buf,
    uint32_t B,
    uint32_t seq_pos,
    const uint32_t* __restrict__ d_seq_pos_ptr,
    uint32_t cache_slots_per_b,
    uint32_t apply_log_scale,
    uint32_t phys_layer,
    uint32_t v_bits,
    float* __restrict__ cal_k_rot_out = nullptr,
    float* __restrict__ cal_v_rot_out = nullptr
) {
    __shared__ float sm_w[4];
    __shared__ float sm_rot[128];
    __shared__ uint8_t sm_q[128];
    const uint32_t tid = threadIdx.x;
    const uint32_t bidx = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B) return;

    const uint32_t pos = (d_seq_pos_ptr != nullptr) ? *d_seq_pos_ptr : seq_pos;
    const float pos_ratio = fmaxf(static_cast<float>(pos + 1u) / LOG_SCALE_N_FLOOR, 1.0f);
    const float log_sc = (apply_log_scale != 0u) ? (1.0f + LOG_SCALE_ALPHA * logf(pos_ratio)) : 1.0f;

    if (bidx < N_Q_HEADS) {
        const uint32_t h = bidx;
        float* qb = q_io + static_cast<uint64_t>(b) * Q_DIM + h * HEAD_DIM;
        const float qv = qb[tid] * bf16_bits_to_f32_dev(q_sc_bf16[h * HEAD_DIM + tid]);
        const float ss = tree_reduce_128_sm86(qv * qv, sm_w);
        const float clip_sc = fminf(1.0f, static_cast<float>(QK_L2_CLIP_THRESH) / (sqrtf(ss) + 1.0e-6f));
        qb[tid] = __fmul_rn(__fmul_rn(qv, clip_sc), log_sc);

        if (tid < D_REL) {
            float* rb = rel_io + static_cast<uint64_t>(b) * REL_DIM + h * D_REL;
            const float rv = rb[tid] * bf16_bits_to_f32_dev(r_sc_bf16[h * D_REL + tid]);
            float rss = rv * rv;
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) rss += __shfl_xor_sync(0x0000FFFFu, rss, st);
            const float r_clip = fminf(1.0f, static_cast<float>(REL_L2_CLIP_THRESH) / (sqrtf(rss) + 1.0e-6f));
            rb[tid] = __fmul_rn(__fmul_rn(rv, r_clip), log_sc);
        }
    } else if (bidx < (N_Q_HEADS + N_KV_HEADS)) {
        const uint32_t kvh = bidx - N_Q_HEADS;
        float* kb = k_io + static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM;
        float* vb = v_io + static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM;
        const float kv = kb[tid];
        const float vv = vb[tid];
        const float k_ss = tree_reduce_128_sm86(kv * kv, sm_w);
        __syncthreads();
        const float v_ss = tree_reduce_128_sm86(vv * vv, sm_w);
        __syncthreads();
        const float k_clip = fminf(1.0f, static_cast<float>(QK_L2_CLIP_THRESH) / (sqrtf(k_ss) + 1.0e-6f));
        const float v_inv = rsqrtf(v_ss / static_cast<float>(HEAD_DIM) + 1.0e-6f);
        const float k_out = __fmul_rn(kv, k_clip);
        const float v_out = __fmul_rn(vv, v_inv);
        kb[tid] = k_out;
        vb[tid] = v_out;

        const float yk = h8_had163_fwd_128_dev(k_out, tid, c_kv_k_dmask[phys_layer], c_kv_k_smask[phys_layer], sm_rot);
        const float yv = h8_had163_fwd_128_dev(v_out, tid, c_kv_v_dmask[phys_layer], c_kv_v_smask[phys_layer], sm_rot);
        if (cal_k_rot_out != nullptr) cal_k_rot_out[static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM + tid] = yk;
        if (cal_v_rot_out != nullptr) cal_v_rot_out[static_cast<uint64_t>(b) * KV_DIM + kvh * HEAD_DIM + tid] = yv;

        if (kv_quant_buf != nullptr && cache_slots_per_b > 0u) {
            const uint32_t slot = pos % cache_slots_per_b;
            const uint32_t tok_bytes = (v_bits == 2u) ? KV_3B2B_TOK_BYTES : KV_3B3B_TOK_BYTES;
            const uint64_t slot_off = (static_cast<uint64_t>(b) * cache_slots_per_b + slot) * tok_bytes;
            uint8_t* slot_ptr = kv_quant_buf + slot_off;

            // 1. Quantize & pack 3-bit K (48 B + 1 B FP8 E4M3FN = 49 B/head)
            {
                const float y2 = tree_reduce_128_sm86(yk * yk, sm_w);
                __syncthreads();
                float s = fmaxf(sqrtf(y2 * (1.0f / 128.0f)), 1.0e-8f);
                for (int it = 0; it < 2; ++it) {
                    const uint32_t q = quant3_index_dev(yk / fmaxf(s, 1.0e-8f), c_kv_k_cent);
                    const float cv = c_kv_k_cent[q];
                    const float num = tree_reduce_128_sm86(yk * cv, sm_w);
                    __syncthreads();
                    const float den = fmaxf(tree_reduce_128_sm86(cv * cv, sm_w), 1.0e-8f);
                    __syncthreads();
                    s = num / den;
                }
                const uint8_t sc_u8 = (y2 > 0.0f) ? f32_to_fp8_e4m3fn_pos_dev(s) : 0u;
                const float s_deq = fp8_e4m3fn_to_f32_dev(sc_u8);
                const float s_q = (s_deq > 0.0f) ? s_deq : 1.0f;
                sm_q[tid] = static_cast<uint8_t>(quant3_index_dev(yk / s_q, c_kv_k_cent));
                __syncthreads();
                uint8_t* kp = slot_ptr + kvh * KV_K3_HEAD_BYTES;
                if (tid < 16u) {
                    const uint32_t g = tid * 8u;
                    const uint32_t b24 = static_cast<uint32_t>(sm_q[g + 0u])
                        | (static_cast<uint32_t>(sm_q[g + 1u]) << 3)
                        | (static_cast<uint32_t>(sm_q[g + 2u]) << 6)
                        | (static_cast<uint32_t>(sm_q[g + 3u]) << 9)
                        | (static_cast<uint32_t>(sm_q[g + 4u]) << 12)
                        | (static_cast<uint32_t>(sm_q[g + 5u]) << 15)
                        | (static_cast<uint32_t>(sm_q[g + 6u]) << 18)
                        | (static_cast<uint32_t>(sm_q[g + 7u]) << 21);
                    kp[tid * 3u + 0u] = static_cast<uint8_t>(b24 & 0xFFu);
                    kp[tid * 3u + 1u] = static_cast<uint8_t>((b24 >> 8) & 0xFFu);
                    kp[tid * 3u + 2u] = static_cast<uint8_t>((b24 >> 16) & 0xFFu);
                }
                if (tid == 0u) kp[48] = sc_u8;
                __syncthreads();
            }

            // 2. Quantize & pack 2-bit (33 B) or 3-bit (49 B) V
            {
                const float y2 = tree_reduce_128_sm86(yv * yv, sm_w);
                __syncthreads();
                float s = fmaxf(sqrtf(y2 * (1.0f / 128.0f)), 1.0e-8f);
                if (v_bits == 2u) {
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t q = quant2_index_dev(yv / fmaxf(s, 1.0e-8f), c_kv_v_cent);
                        const float cv = c_kv_v_cent[q];
                        const float num = tree_reduce_128_sm86(yv * cv, sm_w);
                        __syncthreads();
                        const float den = fmaxf(tree_reduce_128_sm86(cv * cv, sm_w), 1.0e-8f);
                        __syncthreads();
                        s = num / den;
                    }
                    const uint8_t sc_u8 = (y2 > 0.0f) ? f32_to_fp8_e5m2_pos_dev(s) : 0u;
                    const float s_deq = fp8_e5m2_to_f32_dev(sc_u8);
                    const float s_q = (s_deq > 0.0f) ? s_deq : 1.0f;
                    sm_q[tid] = static_cast<uint8_t>(quant2_index_dev(yv / s_q, c_kv_v_cent));
                    __syncthreads();
                    uint8_t* vp = slot_ptr + N_KV_HEADS * KV_K3_HEAD_BYTES + kvh * KV_V2_HEAD_BYTES;
                    if (tid < 32u) {
                        const uint32_t g = tid * 4u;
                        vp[tid] = static_cast<uint8_t>(
                            sm_q[g + 0u] | (sm_q[g + 1u] << 2) | (sm_q[g + 2u] << 4) | (sm_q[g + 3u] << 6));
                    }
                    if (tid == 0u) vp[32] = sc_u8;
                } else {
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t q = quant3_index_dev(yv / fmaxf(s, 1.0e-8f), c_kv_v_cent);
                        const float cv = c_kv_v_cent[q];
                        const float num = tree_reduce_128_sm86(yv * cv, sm_w);
                        __syncthreads();
                        const float den = fmaxf(tree_reduce_128_sm86(cv * cv, sm_w), 1.0e-8f);
                        __syncthreads();
                        s = num / den;
                    }
                    const uint8_t sc_u8 = (y2 > 0.0f) ? f32_to_fp8_e4m3fn_pos_dev(s) : 0u;
                    const float s_deq = fp8_e4m3fn_to_f32_dev(sc_u8);
                    const float s_q = (s_deq > 0.0f) ? s_deq : 1.0f;
                    sm_q[tid] = static_cast<uint8_t>(quant3_index_dev(yv / s_q, c_kv_v_cent));
                    __syncthreads();
                    uint8_t* vp = slot_ptr + N_KV_HEADS * KV_K3_HEAD_BYTES + kvh * KV_V3_HEAD_BYTES;
                    if (tid < 16u) {
                        const uint32_t g = tid * 8u;
                        const uint32_t b24 = static_cast<uint32_t>(sm_q[g + 0u])
                            | (static_cast<uint32_t>(sm_q[g + 1u]) << 3)
                            | (static_cast<uint32_t>(sm_q[g + 2u]) << 6)
                            | (static_cast<uint32_t>(sm_q[g + 3u]) << 9)
                            | (static_cast<uint32_t>(sm_q[g + 4u]) << 12)
                            | (static_cast<uint32_t>(sm_q[g + 5u]) << 15)
                            | (static_cast<uint32_t>(sm_q[g + 6u]) << 18)
                            | (static_cast<uint32_t>(sm_q[g + 7u]) << 21);
                        vp[tid * 3u + 0u] = static_cast<uint8_t>(b24 & 0xFFu);
                        vp[tid * 3u + 1u] = static_cast<uint8_t>((b24 >> 8) & 0xFFu);
                        vp[tid * 3u + 2u] = static_cast<uint8_t>((b24 >> 16) & 0xFFu);
                    }
                    if (tid == 0u) vp[48] = sc_u8;
                }
            }
        }
    }
}

// Rotated-domain split-KV attention directly over packed H_8 x Had.16.3 KV ring
__global__ __launch_bounds__(128, 10)
void inkling2_attention_h8had163_split_sm86(
    const float* __restrict__ q_head,
    const float* __restrict__ rel_head,
    const float* __restrict__ d_sinks,
    const uint8_t* __restrict__ kv_quant_buf,
    const uint16_t* __restrict__ rel_proj_bf16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    uint32_t B,
    const uint32_t* __restrict__ d_seq_pos,
    uint32_t seq_pos_imm,
    uint32_t win_len,
    uint32_t cache_slots,
    uint32_t split_cnt,
    uint32_t phys_layer,
    uint32_t v_bits
) {
    __shared__ float sm_warp4[4];
    __shared__ float sm_rot[128];
    const uint32_t qh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t d = threadIdx.x;
    if (b >= B) return;
    const uint32_t seq_pos = (d_seq_pos != nullptr) ? *d_seq_pos : seq_pos_imm;
    const uint32_t kvh = qh / GQA_GROUP;

    const uint32_t t_end = seq_pos + 1u;
    const uint32_t t_begin = (win_len > 0u && t_end > win_len) ? (t_end - win_len) : 0u;
    const uint32_t span = t_end - t_begin;
    const uint32_t per = (span + split_cnt - 1u) / split_cnt;
    const uint32_t lo = t_begin + sp * per;
    const uint32_t hi = min(t_end, lo + per);

    // Rotate q ONCE before the token loop: q_rot = R_K (q / sqrt(128))
    const float qd = q_head[(static_cast<uint64_t>(b) * N_Q_HEADS + qh) * HEAD_DIM + d] * 0.08838834764831845f;
    const float q_rot = h8_had163_fwd_128_dev(qd, d, c_kv_k_dmask[phys_layer], c_kv_k_smask[phys_layer], sm_rot);

    float m_max = (sp == 0u && d_sinks != nullptr) ? d_sinks[static_cast<uint64_t>(b) * N_Q_HEADS + qh] : -INFINITY;
    float l_sum = (sp == 0u && d_sinks != nullptr) ? 1.0f : 0.0f;
    float acc_yv = 0.0f;
    const uint32_t tok_bytes = (v_bits == 2u) ? KV_3B2B_TOK_BYTES : KV_3B3B_TOK_BYTES;
    const uint8_t* kv_b = kv_quant_buf + static_cast<uint64_t>(b) * cache_slots * tok_bytes;
    const float* rel_b = (rel_head != nullptr) ? (rel_head + (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * D_REL) : nullptr;
    const uint32_t g8 = d >> 3;
    const uint32_t sh3 = (d & 7u) * 3u;

    for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t slot = t % cache_slots;
        const uint8_t* slot_ptr = kv_b + static_cast<uint64_t>(slot) * tok_bytes;
        const uint8_t* kp = slot_ptr + kvh * KV_K3_HEAD_BYTES;
        const uint32_t b24k = static_cast<uint32_t>(__ldg(&kp[g8 * 3u]))
            | (static_cast<uint32_t>(__ldg(&kp[g8 * 3u + 1u])) << 8)
            | (static_cast<uint32_t>(__ldg(&kp[g8 * 3u + 2u])) << 16);
        const float yk_hat = c_kv_k_cent[(b24k >> sh3) & 7u] * fp8_e4m3fn_to_f32_dev(__ldg(&kp[48]));

        float rb = 0.0f;
        const uint32_t dist = seq_pos - t;
        if (rel_b != nullptr && rel_proj_bf16 != nullptr && dist < REL_EXTENT && d < D_REL) {
            rb = rel_b[d] * bf16_bits_to_f32_dev(__ldg(&rel_proj_bf16[static_cast<uint64_t>(dist) * D_REL + d]));
        }
        const float score = tree_reduce_128_sm86(q_rot * yk_hat + rb, sm_warp4);
        const float m_new = fmaxf(m_max, score);
        const float p_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p_cur = expf(score - m_new);

        float yv_hat = 0.0f;
        if (v_bits == 2u) {
            const uint8_t* vp = slot_ptr + N_KV_HEADS * KV_K3_HEAD_BYTES + kvh * KV_V2_HEAD_BYTES;
            const uint32_t q2 = (static_cast<uint32_t>(__ldg(&vp[d >> 2])) >> ((d & 3u) * 2u)) & 3u;
            yv_hat = c_kv_v_cent[q2] * fp8_e5m2_to_f32_dev(__ldg(&vp[32]));
        } else {
            const uint8_t* vp = slot_ptr + N_KV_HEADS * KV_K3_HEAD_BYTES + kvh * KV_V3_HEAD_BYTES;
            const uint32_t b24v = static_cast<uint32_t>(__ldg(&vp[g8 * 3u]))
                | (static_cast<uint32_t>(__ldg(&vp[g8 * 3u + 1u])) << 8)
                | (static_cast<uint32_t>(__ldg(&vp[g8 * 3u + 2u])) << 16);
            yv_hat = c_kv_v_cent[(b24v >> sh3) & 7u] * fp8_e4m3fn_to_f32_dev(__ldg(&vp[48]));
        }
        acc_yv = acc_yv * p_old + p_cur * yv_hat;
        l_sum = l_sum * p_old + p_cur;
        m_max = m_new;
    }

    const uint64_t idx_sp = (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * split_cnt + sp;
    partial_out[idx_sp * HEAD_DIM + d] = acc_yv;
    if (d == 0u) {
        partial_m[idx_sp] = m_max;
        partial_l[idx_sp] = l_sum;
    }
}

// FP64-accumulated split merge + single post-merge R_V^T inverse transform + attn_gate
__global__ __launch_bounds__(128, 10)
void inkling2_attn_merge_gate_h8had163_sm86(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_gate,
    float* __restrict__ merged_out_f32,
    uint32_t split_cnt,
    uint32_t phys_layer
) {
    __shared__ float sm_rot[128];
    const uint32_t qh = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint64_t base_q = (static_cast<uint64_t>(b) * N_Q_HEADS + qh) * split_cnt;
    float m_max = -INFINITY;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) m_max = fmaxf(m_max, partial_m[base_q + sp]);
    double num = 0.0, den = 0.0;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) {
        const float l = partial_l[base_q + sp];
        if (l > 0.0f) {
            const double w = static_cast<double>(expf(partial_m[base_q + sp] - m_max));
            num += static_cast<double>(partial_out[(base_q + sp) * HEAD_DIM + d]) * w;
            den += static_cast<double>(l) * w;
        }
    }
    const float val_rot = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
    float val = h8_had163_inv_128_dev(val_rot, d, c_kv_v_dmask[phys_layer], c_kv_v_smask[phys_layer], sm_rot);
    const uint64_t out_idx = static_cast<uint64_t>(b) * Q_DIM + qh * HEAD_DIM + d;
    if (attn_gate != nullptr) {
        const float g = attn_gate[out_idx];
        val *= (1.0f / (1.0f + expf(-g)));
    }
    merged_out_f32[out_idx] = val;
}

// Micro-selftest kernel: verifies H_8 x Had.16.3 fwd -> inv exact orthogonality + FP8 E4M3FN/E5M2 on sm_86
__global__ __launch_bounds__(128, 10)
void selftest_h8had163_kv_roundtrip_sm86(
    const float* __restrict__ x_in,
    float* __restrict__ y_rot_out,
    float* __restrict__ x_rec_out,
    uint8_t* __restrict__ fp8_e4_rt,
    uint8_t* __restrict__ fp8_e5_rt,
    uint32_t phys_layer
) {
    __shared__ float sm_rot[128];
    const uint32_t d = threadIdx.x;
    const float x = x_in[d];
    const float y = h8_had163_fwd_128_dev(x, d, c_kv_k_dmask[phys_layer], c_kv_k_smask[phys_layer], sm_rot);
    const float xr = h8_had163_inv_128_dev(y, d, c_kv_k_dmask[phys_layer], c_kv_k_smask[phys_layer], sm_rot);
    y_rot_out[d] = y;
    x_rec_out[d] = xr;
    if (d >= 1u && d <= 0x7Eu && fp8_e4_rt != nullptr) {
        fp8_e4_rt[d] = f32_to_fp8_e4m3fn_pos_dev(fp8_e4m3fn_to_f32_dev(static_cast<uint8_t>(d)));
    }
    if (d >= 1u && d <= 0x7Bu && fp8_e5_rt != nullptr) {
        fp8_e5_rt[d] = f32_to_fp8_e5m2_pos_dev(fp8_e5m2_to_f32_dev(static_cast<uint8_t>(d)));
    }
}

} // namespace silqing

#endif // SILQING_RUNTIME_SM86_CUH_INCLUDED
