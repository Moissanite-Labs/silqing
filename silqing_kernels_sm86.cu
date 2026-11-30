// SPDX-License-Identifier: Apache-2.0
// Silqing 2.0: Bare-Metal CUDA sm_86 Compute & Safety Kernels.
//
// Ported from SiliGemma 1.0 and extended for Inkling-2-Mini Loop + Form B:
//   - Canonical 128-lane 0-ULP binary tree reduction matching AVX-512 & CPU bit-for-bit
//   - Zero-table A_16 3.125 bpw bit-planed & 4.5 bpw g=32 [16,11,4] SECDED + IRIS SafeHalt
//   - Fused RMSNorm + H_4 + 22-bit radix-128 3-limb dp4a22 & sm_86 mma.sync.m16n8k16
//   - Hoisted 256 B c_wb_inv_256b 8x8 Cayley-Woodbury state transform
//   - Inkling2Loop sconv_k4, QK/Rel L2Clip + LogScale, RelBias + AttnSink split attention,
//     attn_res, router+predictor prefetch, Cayley-damped loop gate, & Riccati halt
//   - Enforces <= 48 regs, 0 B stack, 0 B spill, 0 SASS LDL/STL across ALL kernels.

#ifndef SILQING_KERNELS_SM86_CU_INCLUDED
#define SILQING_KERNELS_SM86_CU_INCLUDED

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#include "silqing_arena.hpp"

namespace silqing {

// ----------------------------------------------------------------------------
// 1. Constant Memory Hoists (Woodbury 256 B + IRIS Golden Signatures)
// ----------------------------------------------------------------------------

__constant__ float    c_wb_inv_256b[64];
__constant__ uint32_t c_iris_expected_sig_u32[16];

// ----------------------------------------------------------------------------
// 2. Device Inline Primitives (Zero Local Arrays, 1-LOP3+5-POPC SECDED, Trees)
// ----------------------------------------------------------------------------

#define SILQ_DEV_INLINE __device__ __forceinline__

SILQ_DEV_INLINE float bf16_bits_to_f32_dev(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

SILQ_DEV_INLINE uint16_t f32_to_bf16_bits_dev(float v) {
    __nv_bfloat16 h = __float2bfloat16(v);
    uint16_t out = 0u;
    memcpy(&out, &h, sizeof(out));
    return out;
}

SILQ_DEV_INLINE float fp16_bits_to_f32_dev(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

SILQ_DEV_INLINE uint16_t f32_to_fp16_bits_dev(float v) {
    __half hh = __float2half_rn(v);
    uint16_t out = 0u;
    memcpy(&out, &hh, sizeof(out));
    return out;
}

SILQ_DEV_INLINE uint32_t lop3_0x28_dev(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t out;
    // Truth table 0x60 computes a & (b ^ c) cleanly on sm_86 LOP3.B32
    asm("lop3.b32 %0, %1, %2, %3, 0x60;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    return (a & (b ^ c));
#endif
}

SILQ_DEV_INLINE int32_t dp4a_s32_dev(int32_t src_c, int32_t a, int32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, src_c);
#else
    int32_t acc = src_c;
    for (int i = 0; i < 4; ++i) {
        int32_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        int32_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        acc += ai * bi;
    }
    return acc;
#endif
}

SILQ_DEV_INLINE uint32_t secded_syn_u16_dev(uint32_t odd16) {
    const uint32_t x = odd16 & 0xFFFFu;
    const uint32_t p0 = static_cast<uint32_t>(__popc(x)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__popc(x & 0xAAAAu)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__popc(x & 0xCCCCu)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__popc(x & 0xF0F0u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__popc(x & 0xFF00u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

SILQ_DEV_INLINE uint32_t secded_syn_w64_dev(uint64_t w64) {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    const uint32_t px = lop3_0x28_dev(0x11111111u, w0, w1);
    const uint32_t p0 = static_cast<uint32_t>(__popc(px)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__popc(px & 0x10101010u)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__popc(px & 0x11001100u)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__popc(px & 0x11110000u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__popc(w1 & 0x11111111u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

SILQ_DEV_INLINE void heal_u16_dev(uint32_t& w16, uint32_t& local_sec, uint32_t& local_ded) {
    const uint32_t syn = secded_syn_u16_dev(w16);
    if (syn != 0u) {
        if ((syn & 1u) != 0u) {
            const uint32_t pos = (syn >> 1) & 15u;
            w16 ^= (1u << pos);
            local_sec += 1u;
        } else {
            local_ded += 1u;
        }
    }
}

SILQ_DEV_INLINE void heal_w64_dev(uint64_t& w64, uint32_t& local_sec, uint32_t& local_ded) {
    const uint32_t syn = secded_syn_w64_dev(w64);
    if (syn != 0u) {
        if ((syn & 1u) != 0u) {
            const uint32_t pos = (syn >> 1) & 15u;
            w64 ^= (1ULL << (pos * 4u));
            local_sec += 1u;
        } else {
            local_ded += 1u;
        }
    }
}

SILQ_DEV_INLINE void commit_canary_counts_dev(
    HoloSphereRazorCanary64* canary,
    uint32_t local_sec,
    uint32_t local_ded
) {
    if (canary == nullptr) return;
    if (local_sec != 0u) atomicAdd(&canary->sec_count_u32, local_sec);
    if (local_ded != 0u) {
        atomicAdd(&canary->ded_count_u32, local_ded);
        atomicOr(&canary->poisoned_u32, 1u);
    }
}

SILQ_DEV_INLINE uint32_t iris_mix_word_dev(uint32_t state, uint32_t word) {
    uint32_t x = state ^ (word + IRIS_WEYL_MIX + (state << 6) + (state >> 2));
    x ^= (x >> 16);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16);
    return x;
}

// 0-ULP canonical 128-lane binary tree reduction matching AVX-512 & CPU bit-for-bit
SILQ_DEV_INLINE float tree_reduce_128_sm86(float val, float* sm_warp4) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    }
    if (lane == 0u) sm_warp4[wid] = val;
    __syncthreads();
    if (tid == 0u) {
        sm_warp4[0] = (sm_warp4[0] + sm_warp4[1]) + (sm_warp4[2] + sm_warp4[3]);
    }
    __syncthreads();
    return sm_warp4[0];
}

SILQ_DEV_INLINE void quant22_split_f32_to_s8(
    float val,
    float sc,
    int32_t& q_out,
    uint32_t& hi_u8,
    uint32_t& md_u8,
    uint32_t& lo_u8
) {
    const int32_t q = __float2int_rn(val / sc);
    const int32_t q_hi = (q >= 0) ? ((q + 8192) >> 14) : -((-q + 8192) >> 14);
    const int32_t r1 = q - (q_hi * 16384);
    const int32_t q_md = (r1 >= 0) ? ((r1 + 64) >> 7) : -((-r1 + 64) >> 7);
    const int32_t q_lo = r1 - (q_md * 128);
    q_out = q;
    hi_u8 = static_cast<uint32_t>(q_hi) & 0xFFu;
    md_u8 = static_cast<uint32_t>(q_md) & 0xFFu;
    lo_u8 = static_cast<uint32_t>(q_lo) & 0xFFu;
}

SILQ_DEV_INLINE float softcapped_swiglu_dev(float g, float u) {
    const float sg = MLP_GATE_SOFTCAP * tanhf(g * 0.25f);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float su = MLP_UP_SOFTCAP * tanhf(u * 0.04f);
    return sg * sig * su;
}

SILQ_DEV_INLINE void mma_m16n8k16_f16_dev(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

SILQ_DEV_INLINE void mma_m16n8k16_bf16_dev(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Pack 4 LSBs of low nibble `nib4` into 4 byte lanes (bits 0 of each byte) in 1 IMUL + 1 AND!
SILQ_DEV_INLINE uint32_t expand_4bits_to_bytes_dev(uint32_t nib4) {
    return ((nib4 & 0xFu) * 0x00204081u) & 0x01010101u;
}

// ----------------------------------------------------------------------------
// 3. Ported SiliGemma sm_86 Kernels (Canonical Tree, Norms, H4+Q22, GEMV, GEMM)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(128, 12)
void tree_reduce_canonical128_sm86_kernel(
    const float* __restrict__ xs,
    float* __restrict__ out,
    uint32_t n_blocks
) {
    __shared__ float sm_warp4[4];
    const uint32_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const float v = xs[blk * 128u + threadIdx.x];
    const float s = tree_reduce_128_sm86(v, sm_warp4);
    if (threadIdx.x == 0u) out[blk] = s;
}

__global__ __launch_bounds__(256, 6)
void embed_lookup_bf16_norm_sm86(
    const uint16_t* __restrict__ embed_bf16,
    uint32_t token_id,
    float* __restrict__ h_out,
    uint32_t dim,
    float rms_eps
) {
    __shared__ float sm_warp[8];
    const uint32_t tid = threadIdx.x;
    const uint16_t* row = embed_bf16 + static_cast<uint64_t>(token_id) * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float v = bf16_bits_to_f32_dev(row[i]);
        ss += v * v;
    }
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    if (lane == 0u) sm_warp[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = ((sm_warp[0] + sm_warp[1]) + (sm_warp[2] + sm_warp[3])) +
                    ((sm_warp[4] + sm_warp[5]) + (sm_warp[6] + sm_warp[7]));
        sm_warp[0] = rsqrtf(tot / static_cast<float>(dim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sm_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        h_out[i] = bf16_bits_to_f32_dev(row[i]) * inv_rms;
    }
}

__global__ __launch_bounds__(256, 6)
void stageA_norm_res_sm86(
    const float* __restrict__ x_res,
    const float* __restrict__ branch_out,
    float* __restrict__ res_out,
    const uint16_t* __restrict__ norm_bf16,
    float* __restrict__ x_norm_out,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_warp[8];
    const uint32_t tid = threadIdx.x;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float r = x_res[i] + branch_out[i];
        res_out[i] = r;
        ss += r * r;
    }
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    if (lane == 0u) sm_warp[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = ((sm_warp[0] + sm_warp[1]) + (sm_warp[2] + sm_warp[3])) +
                    ((sm_warp[4] + sm_warp[5]) + (sm_warp[6] + sm_warp[7]));
        sm_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float w = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i]) : 1.0f;
        x_norm_out[i] = res_out[i] * inv_rms * w;
    }
}

// StageB parallel H_4 + Q22: 8 lanes per group32 (4 floats/lane) -> 16 groups per 128-thread block
__global__ __launch_bounds__(128, 12)
void stageB_parallel_h4_q22_sm86(
    const float* __restrict__ x_norm,
    int8_t* __restrict__ q_hi,
    int8_t* __restrict__ q_md,
    int8_t* __restrict__ q_lo,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sumq,
    uint32_t n_grp32
) {
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    if (g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t base = g * 32u + sub * 4u;
    const float a0 = x_norm[base + 0u];
    const float a1 = x_norm[base + 1u];
    const float a2 = x_norm[base + 2u];
    const float a3 = x_norm[base + 3u];
    const float s01 = a0 + a1, d01 = a0 - a1;
    const float s23 = a2 + a3, d23 = a2 - a3;
    const float t0 = 0.5f * (s01 + s23);
    const float t1 = 0.5f * (d01 + d23);
    const float t2 = 0.5f * (s01 - s23);
    const float t3 = 0.5f * (d01 - d23);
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

    *reinterpret_cast<uint32_t*>(q_hi + base) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(q_md + base) = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
    *reinterpret_cast<uint32_t*>(q_lo + base) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);

    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        x_sc[g] = sc;
        x_sumq[g] = qsum;
    }
}

// Single-block fused RMSNorm + H_4 + Q22 (dim <= 2304, 1 block of 128 threads, SMEM cached)
__global__ __launch_bounds__(128, 10)
void fused_norm_1024_smem_h4_q22_sm86(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ norm_bf16,
    int8_t* __restrict__ q_hi,
    int8_t* __restrict__ q_md,
    int8_t* __restrict__ q_lo,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sumq,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_x[HIDDEN_SIZE];
    __shared__ float sm_warp4[4];
    const uint32_t tid = threadIdx.x;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float v = x_in[i];
        sm_x[i] = v;
        ss += v * v;
    }
    const float tot = tree_reduce_128_sm86(ss, sm_warp4);
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
    __syncthreads();

    for (uint32_t i = tid; i < dim; i += 128u) {
        const float w = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i]) : 1.0f;
        sm_x[i] = sm_x[i] * inv_rms * w;
    }
    __syncthreads();

    const uint32_t n_grp32 = dim >> 5;
    for (uint32_t g_base = 0u; g_base < n_grp32; g_base += 16u) {
        const uint32_t g = g_base + (tid >> 3);
        if (g < n_grp32) {
            const uint32_t sub = tid & 7u;
            const uint32_t base = g * 32u + sub * 4u;
            const float a0 = sm_x[base + 0u], a1 = sm_x[base + 1u];
            const float a2 = sm_x[base + 2u], a3 = sm_x[base + 3u];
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
            uint32_t h0, h1, h2, h3, m0, m1, m2, m3, l0, l1, l2, l3;
            quant22_split_f32_to_s8(t0, sc, q0, h0, m0, l0);
            quant22_split_f32_to_s8(t1, sc, q1, h1, m1, l1);
            quant22_split_f32_to_s8(t2, sc, q2, h2, m2, l2);
            quant22_split_f32_to_s8(t3, sc, q3, h3, m3, l3);
            *reinterpret_cast<uint32_t*>(q_hi + base) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
            *reinterpret_cast<uint32_t*>(q_md + base) = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
            *reinterpret_cast<uint32_t*>(q_lo + base) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
            int32_t qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            if (sub == 0u) {
                x_sc[g] = sc;
                x_sumq[g] = qsum;
            }
        }
    }
}

__global__ __launch_bounds__(128, 10)
void fused_norm_b16_h4_fp16split_sm86(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ norm_bf16,
    __half* __restrict__ a_hi_f16,
    __half* __restrict__ a_lo_f16,
    uint32_t B,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_warp4[4];
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t tid = threadIdx.x;
    const float* xb = x_in + static_cast<uint64_t>(b) * dim;
    __half* ahi = a_hi_f16 + static_cast<uint64_t>(b) * dim;
    __half* alo = a_lo_f16 + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float v = xb[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(tree_reduce_128_sm86(ss, sm_warp4) / static_cast<float>(dim) + eps);
    __syncthreads();

    for (uint32_t q = tid; q < (dim >> 2); q += 128u) {
        const uint32_t i = q * 4u;
        const float w0 = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i + 0u]) : 1.0f;
        const float w1 = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i + 1u]) : 1.0f;
        const float w2 = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i + 2u]) : 1.0f;
        const float w3 = (norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(norm_bf16[i + 3u]) : 1.0f;
        const float a0 = xb[i + 0u] * inv_rms * w0;
        const float a1 = xb[i + 1u] * inv_rms * w1;
        const float a2 = xb[i + 2u] * inv_rms * w2;
        const float a3 = xb[i + 3u] * inv_rms * w3;
        const float s01 = a0 + a1, d01 = a0 - a1;
        const float s23 = a2 + a3, d23 = a2 - a3;
        const float t0 = 0.5f * (s01 + s23), t1 = 0.5f * (d01 + d23);
        const float t2 = 0.5f * (s01 - s23), t3 = 0.5f * (d01 - d23);
        const __half h0 = __float2half_rn(t0), h1 = __float2half_rn(t1);
        const __half h2 = __float2half_rn(t2), h3 = __float2half_rn(t3);
        ahi[i + 0u] = h0; ahi[i + 1u] = h1; ahi[i + 2u] = h2; ahi[i + 3u] = h3;
        alo[i + 0u] = __float2half_rn(t0 - __half2float(h0));
        alo[i + 1u] = __float2half_rn(t1 - __half2float(h1));
        alo[i + 2u] = __float2half_rn(t2 - __half2float(h2));
        alo[i + 3u] = __float2half_rn(t3 - __half2float(h3));
    }
}

// 4.5 bpw g=32 dp4a22 GEMV with SECDED & 0-ULP canonical 128-lane tree (1 row per block)
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_sm86(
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
    HoloSphereRazorCanary64* canary
) {
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    if (r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint64_t* rw = w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u);
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = tid; g < n_grp32; g += 128u) {
        uint64_t w0 = rw[2u * g + 0u];
        uint64_t w1 = rw[2u * g + 1u];
        heal_w64_dev(w0, local_sec, local_ded);
        heal_w64_dev(w1, local_sec, local_ded);
        const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
        const uint64_t u1 = w1 ^ 0x8888888888888888ULL;

        int32_t ih = 0, im = 0, il = 0;
        const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + g * 32u);
        const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + g * 32u);
        const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + g * 32u);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                const int32_t w4 = static_cast<int32_t>(
                    ((sub16 & 0x000Fu)) |
                    (((sub16 >> 4) & 0x0Fu) << 8) |
                    (((sub16 >> 8) & 0x0Fu) << 16) |
                    (((sub16 >> 12) & 0x0Fu) << 24)
                );
                const int idx = h * 4 + c;
                ih = dp4a_s32_dev(ih, w4, xh32[idx]);
                im = dp4a_s32_dev(im, w4, xm32[idx]);
                il = dp4a_s32_dev(il, w4, xl32[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(x_sumq[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * x_sc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const float out_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
    if (tid == 0u) y_out[r] = out_v;
}

__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_2row_sk_sm86(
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
    uint32_t split_k,
    HoloSphereRazorCanary64* canary
) {
    __shared__ float sm_warp4[4];
    const uint32_t sk = blockIdx.y;
    const uint32_t row_base = blockIdx.x * 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t g_per_sk = (n_grp32 + split_k - 1u) / split_k;
    const uint32_t g0 = sk * g_per_sk;
    const uint32_t g1 = min(n_grp32, g0 + g_per_sk);

    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t r = row_base + rr;
        if (r >= out_dim) continue;
        const uint64_t* rw = w_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u);
        const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp32;
        float lane_acc = 0.0f;
        for (uint32_t g = g0 + tid; g < g1; g += 128u) {
            uint64_t w0 = rw[2u * g + 0u];
            uint64_t w1 = rw[2u * g + 1u];
            heal_w64_dev(w0, local_sec, local_ded);
            heal_w64_dev(w1, local_sec, local_ded);
            const uint64_t u0 = w0 ^ 0x8888888888888888ULL;
            const uint64_t u1 = w1 ^ 0x8888888888888888ULL;
            int32_t ih = 0, im = 0, il = 0;
            const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + g * 32u);
            const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + g * 32u);
            const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + g * 32u);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint64_t uw = (h == 0) ? u0 : u1;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t sub16 = static_cast<uint32_t>(uw >> (c * 16));
                    const int32_t w4 = static_cast<int32_t>(
                        (sub16 & 0x0Fu) | (((sub16 >> 4) & 0x0Fu) << 8) |
                        (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24)
                    );
                    const int idx = h * 4 + c;
                    ih = dp4a_s32_dev(ih, w4, xh32[idx]);
                    im = dp4a_s32_dev(im, w4, xm32[idx]);
                    il = dp4a_s32_dev(il, w4, xl32[idx]);
                }
            }
            const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                                static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(x_sumq[g]);
            lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * x_sc[g]);
        }
        const float sum_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
        if (tid == 0u) {
            if (split_k == 1u) y_out[r] = sum_v;
            else atomicAdd(&y_out[r], sum_v);
        }
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
}

// Fused Q(3072)+K(1024)+V(1024)+R(384)+Gate(3072) GEMV sharing Q22 SMEM activations
__global__ __launch_bounds__(128, 10)
void gemv_b1_qkv_fused_sm86(
    const uint64_t* __restrict__ w_cat_u64,
    const uint16_t* __restrict__ w_cat_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_cat_out,
    uint32_t total_rows,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ int32_t sm_xh[HIDDEN_SIZE / 4];
    __shared__ int32_t sm_xm[HIDDEN_SIZE / 4];
    __shared__ int32_t sm_xl[HIDDEN_SIZE / 4];
    __shared__ float   sm_xsc[HIDDEN_SIZE / 32];
    __shared__ int32_t sm_xsum[HIDDEN_SIZE / 32];
    __shared__ float   sm_warp4[4];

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
    if (tid < n_grp32) {
        sm_xsc[tid] = x_sc[tid];
        sm_xsum[tid] = x_sumq[tid];
    }
    __syncthreads();

    const uint32_t r = blockIdx.x;
    if (r >= total_rows) return;
    const uint64_t* rw = w_cat_u64 + static_cast<uint64_t>(r) * (n_grp32 * 2u);
    const uint16_t* rs = w_cat_sc + static_cast<uint64_t>(r) * n_grp32;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t g = tid; g < n_grp32; g += 128u) {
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
                    (((sub16 >> 8) & 0x0Fu) << 16) | (((sub16 >> 12) & 0x0Fu) << 24)
                );
                const uint32_t idx = g * 8u + static_cast<uint32_t>(h * 4 + c);
                ih = dp4a_s32_dev(ih, w4, sm_xh[idx]);
                im = dp4a_s32_dev(im, w4, sm_xm[idx]);
                il = dp4a_s32_dev(il, w4, sm_xl[idx]);
            }
        }
        const int64_t tot = (static_cast<int64_t>(ih) << 14) + (static_cast<int64_t>(im) << 7) +
                            static_cast<int64_t>(il) - 8LL * static_cast<int64_t>(sm_xsum[g]);
        lane_acc += static_cast<float>(tot) * (fp16_bits_to_f32_dev(rs[g]) * sm_xsc[g]);
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);
    const float out_v = tree_reduce_128_sm86(lane_acc, sm_warp4);
    if (tid == 0u) y_cat_out[r] = out_v;
}

SILQ_DEV_INLINE uint32_t nib2_to_fp16x2_bits_dev(uint32_t u_lowbits, uint32_t sub_packed) {
    const uint32_t raw = ((u_lowbits & 0x000Fu) | ((u_lowbits & 0x00F0u) << 12)) | 0x64006400u;
    __half2 h_raw, h_sub;
    memcpy(&h_raw, &raw, 4u);
    memcpy(&h_sub, &sub_packed, 4u);
    const __half2 h_dec = __hsub2(h_raw, h_sub);
    uint32_t out = 0u;
    memcpy(&out, &h_dec, 4u);
    return out;
}

// 4.5 bpw g=32 batched (B <= 16) Tensor-Core MMA m16n8k16 GEMM (unscaled integer SMEM + post-MMA FP32 scale)
__global__ __launch_bounds__(128, 10)
void gemm_b16_mma_fast_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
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

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
    uint32_t local_sec = 0u, local_ded = 0u;

    for (uint32_t g = 0u; g < n_grp32; ++g) {
        const uint32_t mr = tid >> 1;
        const uint32_t mh = tid & 1u;
        const uint32_t row_idx = m_base + mr;
        if (row_idx < out_dim) {
            uint64_t w64 = __ldg(&w_u64[static_cast<uint64_t>(row_idx) * (n_grp32 * 2u) + 2u * g + mh]);
            heal_w64_dev(w64, local_sec, local_ded);
            if (mh == 0u) {
                sm_sc[mr] = fp16_bits_to_f32_dev(__ldg(&w_sc[static_cast<uint64_t>(row_idx) * n_grp32 + g]));
            }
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
            const uint32_t bb = idx >> 5;
            const uint32_t kk = idx & 31u;
            if (bb < B) {
                sm_ahi[bb][kk] = a_hi_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk];
                sm_alo[bb][kk] = a_lo_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk];
            } else {
                sm_ahi[bb][kk] = __float2half_rn(0.0f);
                sm_alo[bb][kk] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        const uint32_t r0 = wid * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float sc0 = sm_sc[r0];
        const float sc1 = sm_sc[r1];
        float t0[2] = {0.0f, 0.0f}, t1[2] = {0.0f, 0.0f};
        float t2[2] = {0.0f, 0.0f}, t3[2] = {0.0f, 0.0f};
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = ks * 16u + tid4 * 2u;
            const uint32_t k1 = k0 + 8u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[r1][k0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[r0][k1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[r1][k1]);

#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                if (nb == 1 && B <= 8u) continue;
                const uint32_t col = static_cast<uint32_t>(nb * 8) + gid;
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&sm_ahi[col][k0]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&sm_ahi[col][k1]);
                mma_m16n8k16_f16_dev(t0[nb], t1[nb], t2[nb], t3[nb], a0, a1, a2, a3, b0h, b1h);

                const uint32_t b0l = *reinterpret_cast<const uint32_t*>(&sm_alo[col][k0]);
                const uint32_t b1l = *reinterpret_cast<const uint32_t*>(&sm_alo[col][k1]);
                mma_m16n8k16_f16_dev(t0[nb], t1[nb], t2[nb], t3[nb], a0, a1, a2, a3, b0l, b1l);
            }
        }
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            if (nb == 1 && B <= 8u) continue;
            d0[nb] = fmaf(t0[nb], sc0, d0[nb]);
            d1[nb] = fmaf(t1[nb], sc0, d1[nb]);
            d2[nb] = fmaf(t2[nb], sc1, d2[nb]);
            d3[nb] = fmaf(t3[nb], sc1, d3[nb]);
        }
        __syncthreads();
    }
    commit_canary_counts_dev(canary, local_sec, local_ded);

    const uint32_t out_r0 = m_base + wid * 16u + gid;
    const uint32_t out_r1 = out_r0 + 8u;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        if (nb == 1 && B <= 8u) continue;
        const uint32_t c0 = static_cast<uint32_t>(nb * 8) + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;
        if (out_r0 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + out_r0] = d0[nb];
        if (out_r0 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + out_r0] = d1[nb];
        if (out_r1 < out_dim && c0 < B) y_out[static_cast<uint64_t>(c0) * out_dim + out_r1] = d2[nb];
        if (out_r1 < out_dim && c1 < B) y_out[static_cast<uint64_t>(c1) * out_dim + out_r1] = d3[nb];
    }
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_mma_64x16_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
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
        const uint32_t mr = tid >> 1;
        const uint32_t mh = tid & 1u;
        const uint32_t row_idx = m_base + mr;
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

// Batched LM head 4.5 bpw GEMM (unscaled integer SMEM + post-MMA FP32 scale) + final logit softcap(30.0)
__global__ __launch_bounds__(128, 10)
void lm_head_b16_bf16_mma_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_f16,
    float* __restrict__ logits_out,
    uint32_t vocab_size,
    uint32_t in_dim,
    uint32_t B,
    float softcap,
    HoloSphereRazorCanary64* canary
) {
    __shared__ __half sm_w[64][32];
    __shared__ float  sm_sc[64];
    __shared__ __half sm_a[16][32];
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
        if (row_idx < vocab_size) {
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
            sm_a[bb][kk] = (bb < B) ? a_f16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : __float2half_rn(0.0f);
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
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][k1]);
            mma_m16n8k16_f16_dev(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sm_a[c2][k0]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sm_a[c2][k1]);
                mma_m16n8k16_f16_dev(t4, t5, t6, t7, a0, a1, a2, a3, b2, b3);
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

    auto cap = [&](float v) { return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v; };
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < vocab_size && c0 < B) logits_out[static_cast<uint64_t>(c0) * vocab_size + r0] = cap(d0);
    if (r0 < vocab_size && c1 < B) logits_out[static_cast<uint64_t>(c1) * vocab_size + r0] = cap(d1);
    if (r1 < vocab_size && c0 < B) logits_out[static_cast<uint64_t>(c0) * vocab_size + r1] = cap(d2);
    if (r1 < vocab_size && c1 < B) logits_out[static_cast<uint64_t>(c1) * vocab_size + r1] = cap(d3);
    if (B > 8u) {
        if (r0 < vocab_size && (c0 + 8u) < B) logits_out[static_cast<uint64_t>(c0 + 8u) * vocab_size + r0] = cap(d4);
        if (r0 < vocab_size && (c1 + 8u) < B) logits_out[static_cast<uint64_t>(c1 + 8u) * vocab_size + r0] = cap(d5);
        if (r1 < vocab_size && (c0 + 8u) < B) logits_out[static_cast<uint64_t>(c0 + 8u) * vocab_size + r1] = cap(d6);
        if (r1 < vocab_size && (c1 + 8u) < B) logits_out[static_cast<uint64_t>(c1 + 8u) * vocab_size + r1] = cap(d7);
    }
}

// Batched 4.5 bpw LM head with A_lo+A_hi precision split & post-MMA FP32 scale
__global__ __launch_bounds__(128, 10)
void lm_head_b16_f16split_mma_sm86(
    const uint64_t* __restrict__ w_u64,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ logits_out,
    uint32_t vocab_size,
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
        if (row_idx < vocab_size) {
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

    auto cap = [&](float v) { return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v; };
    const uint32_t r0 = m_base + wid * 16u + gid, r1 = r0 + 8u;
    const uint32_t c0 = tid4 * 2u, c1 = c0 + 1u;
    if (r0 < vocab_size && c0 < B) logits_out[static_cast<uint64_t>(c0) * vocab_size + r0] = cap(d0);
    if (r0 < vocab_size && c1 < B) logits_out[static_cast<uint64_t>(c1) * vocab_size + r0] = cap(d1);
    if (r1 < vocab_size && c0 < B) logits_out[static_cast<uint64_t>(c0) * vocab_size + r1] = cap(d2);
    if (r1 < vocab_size && c1 < B) logits_out[static_cast<uint64_t>(c1) * vocab_size + r1] = cap(d3);
    if (B > 8u) {
        if (r0 < vocab_size && (c0 + 8u) < B) logits_out[static_cast<uint64_t>(c0 + 8u) * vocab_size + r0] = cap(d4);
        if (r0 < vocab_size && (c1 + 8u) < B) logits_out[static_cast<uint64_t>(c1 + 8u) * vocab_size + r0] = cap(d5);
        if (r1 < vocab_size && (c0 + 8u) < B) logits_out[static_cast<uint64_t>(c0 + 8u) * vocab_size + r1] = cap(d6);
        if (r1 < vocab_size && (c1 + 8u) < B) logits_out[static_cast<uint64_t>(c1 + 8u) * vocab_size + r1] = cap(d7);
    }
}

__global__ __launch_bounds__(128, 12)
void parallel_argmax_stage1_sm86(
    const float* __restrict__ logits,
    uint32_t n_elem,
    float* __restrict__ blk_val,
    uint32_t* __restrict__ blk_idx
) {
    __shared__ float sm_val[4];
    __shared__ uint32_t sm_idx[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t gidx = blockIdx.x * 128u + tid;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = gidx; i < n_elem; i += gridDim.x * 128u) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    const uint32_t lane = tid & 31u, wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, st);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, st);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_val[wid] = best_v; sm_idx[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        for (int w = 1; w < 4; ++w) {
            if (sm_val[w] > sm_val[0] || (sm_val[w] == sm_val[0] && sm_idx[w] < sm_idx[0])) {
                sm_val[0] = sm_val[w]; sm_idx[0] = sm_idx[w];
            }
        }
        blk_val[blockIdx.x] = sm_val[0];
        blk_idx[blockIdx.x] = sm_idx[0];
    }
}

__global__ __launch_bounds__(128, 12)
void parallel_argmax_stage2_sm86(
    const float* __restrict__ blk_val,
    const uint32_t* __restrict__ blk_idx,
    uint32_t n_blocks,
    uint32_t* __restrict__ out_token
) {
    __shared__ float sm_val[4];
    __shared__ uint32_t sm_idx[4];
    const uint32_t tid = threadIdx.x;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n_blocks; i += 128u) {
        const float v = blk_val[i];
        const uint32_t idx = blk_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    const uint32_t lane = tid & 31u, wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, st);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, st);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_val[wid] = best_v; sm_idx[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        for (int w = 1; w < 4; ++w) {
            if (sm_val[w] > sm_val[0] || (sm_val[w] == sm_val[0] && sm_idx[w] < sm_idx[0])) {
                sm_val[0] = sm_val[w]; sm_idx[0] = sm_idx[w];
            }
        }
        *out_token = sm_idx[0];
    }
}

// Rank-8 Cayley-Woodbury inverse M = I + alpha * V * U^T -> SMEM Gauss-Jordan -> out_inv64
__global__ __launch_bounds__(128, 10)
void woodbury_inv8_sm86(
    const float* __restrict__ U8,
    const float* __restrict__ V8,
    float* __restrict__ out_inv64,
    uint32_t dim,
    float alpha
) {
    __shared__ float sm_aug[8][16];
    __shared__ float sm_warp4[4];
    const uint32_t tid = threadIdx.x;

    for (uint32_t r = 0u; r < 8u; ++r) {
        for (uint32_t c = 0u; c < 8u; ++c) {
            float partial = 0.0f;
            for (uint32_t d = tid; d < dim; d += 128u) {
                partial += V8[static_cast<uint64_t>(r) * dim + d] * U8[static_cast<uint64_t>(c) * dim + d];
            }
            const float dot = tree_reduce_128_sm86(partial, sm_warp4);
            if (tid == 0u) {
                sm_aug[r][c] = ((r == c) ? 1.0f : 0.0f) + alpha * dot;
                sm_aug[r][c + 8u] = (r == c) ? 1.0f : 0.0f;
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        for (int col = 0; col < 8; ++col) {
            int piv = col;
            float best = fabsf(sm_aug[col][col]);
            for (int r = col + 1; r < 8; ++r) {
                const float v = fabsf(sm_aug[r][col]);
                if (v > best) { best = v; piv = r; }
            }
            if (piv != col) {
                for (int c = 0; c < 16; ++c) {
                    const float tmp = sm_aug[col][c];
                    sm_aug[col][c] = sm_aug[piv][c];
                    sm_aug[piv][c] = tmp;
                }
            }
            const float inv_d = 1.0f / fmaxf(fabsf(sm_aug[col][col]), 1.0e-12f) *
                                (sm_aug[col][col] >= 0.0f ? 1.0f : -1.0f);
            for (int c = 0; c < 16; ++c) sm_aug[col][c] *= inv_d;
            for (int r = 0; r < 8; ++r) {
                if (r == col) continue;
                const float f = sm_aug[r][col];
                for (int c = 0; c < 16; ++c) sm_aug[r][c] -= f * sm_aug[col][c];
            }
        }
    }
    __syncthreads();
    if (tid < 64u) {
        out_inv64[tid] = sm_aug[tid >> 3][(tid & 7u) + 8u];
    }
}

// Hoisted 256 B c_wb_inv_256b Cayley-Woodbury rank-8 state transform: h += alpha * U * (c_wb_inv * (V * h))
__global__ __launch_bounds__(128, 10)
void cayley_woodbury_apply_sm86(
    float* __restrict__ h_io,
    const float* __restrict__ U8,
    const float* __restrict__ V8,
    uint32_t dim,
    float alpha
) {
    __shared__ float sm_z[8];
    __shared__ float sm_y[8];
    __shared__ float sm_warp4[4];
    const uint32_t tid = threadIdx.x;

    for (uint32_t r = 0u; r < 8u; ++r) {
        float acc = 0.0f;
        for (uint32_t d = tid; d < dim; d += 128u) {
            acc += V8[static_cast<uint64_t>(r) * dim + d] * h_io[d];
        }
        const float dot = tree_reduce_128_sm86(acc, sm_warp4);
        if (tid == 0u) sm_z[r] = dot;
        __syncthreads();
    }
    if (tid < 8u) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) s += c_wb_inv_256b[tid * 8u + c] * sm_z[c];
        sm_y[tid] = s;
    }
    __syncthreads();
    for (uint32_t d = tid; d < dim; d += 128u) {
        float delta = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) delta += U8[static_cast<uint64_t>(r) * dim + d] * sm_y[r];
        h_io[d] += alpha * delta;
    }
}

__global__ __launch_bounds__(128, 12)
void iris_canary_finalize_sm86(
    const uint32_t* __restrict__ mem_u32,
    uint32_t n_words,
    uint32_t slot_idx,
    HoloSphereRazorCanary64* canary,
    uint32_t* __restrict__ out_rc_action
) {
    __shared__ uint32_t sm_lane[4];
    const uint32_t tid = threadIdx.x;
    uint32_t h = 0x5185A17Bu ^ (tid * IRIS_WEYL_MIX);
    for (uint32_t i = tid; i < n_words; i += 128u) {
        h = iris_mix_word_dev(h, mem_u32[i]);
    }
    const uint32_t lane = tid & 31u, wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, h, st);
        h = iris_mix_word_dev(h, other);
    }
    if (lane == 0u) sm_lane[wid] = h;
    __syncthreads();
    if (tid == 0u) {
        uint32_t s = iris_mix_word_dev(sm_lane[0], sm_lane[1]);
        s = iris_mix_word_dev(s, iris_mix_word_dev(sm_lane[2], sm_lane[3]));
        const uint32_t expected = c_iris_expected_sig_u32[slot_idx & 15u];
        uint32_t act = static_cast<uint32_t>(WatchdogAction::CONTINUE);
        if (canary != nullptr) {
            canary->iris_runtime_crc_u32 = s;
            canary->epoch_u32 += 1u;
            if (expected != 0u && s != expected) {
                canary->iris_mismatch_count_u32 += 1u;
                canary->poisoned_u32 = 1u;
                act = static_cast<uint32_t>(WatchdogAction::SAFE_HALT_DED_ROLLBACK);
            } else if (canary->ded_count_u32 > 0u) {
                canary->poisoned_u32 = 1u;
                act = static_cast<uint32_t>(WatchdogAction::SAFE_HALT_DED_ROLLBACK);
            } else if (canary->refusal_work_count_u32 > 0u) {
                act = static_cast<uint32_t>(WatchdogAction::REFUSAL_WORK_EXHAUSTED);
            }
        }
        if (out_rc_action != nullptr) *out_rc_action = act;
    }
}

__global__ __launch_bounds__(128, 12)
void ple_async_dma_touch_sm86(
    const uint64_t* __restrict__ ptr,
    uint64_t n_u64,
    uint64_t* __restrict__ out_fold
) {
    __shared__ uint64_t sm_warp[4];
    const uint32_t tid = threadIdx.x;
    uint64_t f = 0ULL;
    for (uint64_t i = blockIdx.x * 128ULL + tid; i < n_u64; i += static_cast<uint64_t>(gridDim.x) * 128ULL) {
        f ^= ptr[i];
    }
    const uint32_t lane = tid & 31u, wid = tid >> 5;
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) f ^= __shfl_xor_sync(0xffffffffu, f, st);
    if (lane == 0u) sm_warp[wid] = f;
    __syncthreads();
    if (tid == 0u && out_fold != nullptr) {
        const uint64_t tot = sm_warp[0] ^ sm_warp[1] ^ sm_warp[2] ^ sm_warp[3];
        atomicXor(reinterpret_cast<unsigned long long*>(&out_fold[0]), static_cast<unsigned long long>(tot));
    }
}

// ----------------------------------------------------------------------------
// 4. Silqing Form B Kernels (A_16 3.125 bpw, BF16 Loop, sconv, Attn, MoE, Halt)
// ----------------------------------------------------------------------------

// Zero-table A_16 3.125 bpw g=128 SoA GEMV matching AVX-512 & CPU to 0 ULPs!
__global__ __launch_bounds__(128, 10)
void gemv_b1_a16_3bpw_dp4a22_sm86(
    const uint8_t* __restrict__ w_planes,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_hi,
    const int8_t* __restrict__ x_md,
    const int8_t* __restrict__ x_lo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sumq,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    HoloSphereRazorCanary64* canary
) {
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    if (r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_grp32 = in_dim >> 5;
    const uint32_t n_grp128 = in_dim >> 7;
    const uint8_t* rp = w_planes + static_cast<uint64_t>(r) * n_grp128 * 48u;
    const uint16_t* rs = w_sc + static_cast<uint64_t>(r) * n_grp128;

    float lane_acc = 0.0f;
    uint32_t local_sec = 0u, local_ded = 0u;
    for (uint32_t sg = tid; sg < n_grp32; sg += 128u) {
        const uint32_t g = sg >> 2;
        const uint32_t s = sg & 3u;
        const uint8_t* gp = rp + static_cast<uint64_t>(g) * 48u;

        // Read 32 bits from p0, p1, p2 for this 32-weight group
        uint32_t w_p0 = 0u, w_p1 = 0u, w_p2 = 0u;
        memcpy(&w_p0, gp + s * 4u, 4u);
        memcpy(&w_p1, gp + 16u + s * 4u, 4u);
        memcpy(&w_p2, gp + 32u + s * 4u, 4u);

        uint32_t h0 = w_p0 & 0xFFFFu;
        uint32_t h1 = (w_p0 >> 16) & 0xFFFFu;
        heal_u16_dev(h0, local_sec, local_ded);
        heal_u16_dev(h1, local_sec, local_ded);
        w_p0 = h0 | (h1 << 16);
        w_p2 = ~w_p2; // Convert signed 3-bit MSB to +4 biased unsigned [0..7]

        int32_t ih = 0, im = 0, il = 0;
        const int32_t* xh32 = reinterpret_cast<const int32_t*>(x_hi + sg * 32u);
        const int32_t* xm32 = reinterpret_cast<const int32_t*>(x_md + sg * 32u);
        const int32_t* xl32 = reinterpret_cast<const int32_t*>(x_lo + sg * 32u);
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t sh = static_cast<uint32_t>(bi * 8);
            const uint32_t b0_lo = expand_4bits_to_bytes_dev(w_p0 >> sh);
            const uint32_t b1_lo = expand_4bits_to_bytes_dev(w_p1 >> sh);
            const uint32_t b2_lo = expand_4bits_to_bytes_dev(w_p2 >> sh);
            const int32_t u_lo = static_cast<int32_t>(b0_lo | (b1_lo << 1) | (b2_lo << 2));

            const uint32_t sh_hi = sh + 4u;
            const uint32_t b0_hi = expand_4bits_to_bytes_dev(w_p0 >> sh_hi);
            const uint32_t b1_hi = expand_4bits_to_bytes_dev(w_p1 >> sh_hi);
            const uint32_t b2_hi = expand_4bits_to_bytes_dev(w_p2 >> sh_hi);
            const int32_t u_hi = static_cast<int32_t>(b0_hi | (b1_hi << 1) | (b2_hi << 2));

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
    if (tid == 0u) y_out[r] = out_v;
}

SILQ_DEV_INLINE uint32_t u4bytes_lo_to_fp16x2_bits_dev(uint32_t u4, uint32_t sub_packed) {
    const uint32_t raw = ((u4 & 0x00FFu) | ((u4 & 0xFF00u) << 8)) | 0x64006400u;
    __half2 h_raw, h_sub;
    memcpy(&h_raw, &raw, 4u);
    memcpy(&h_sub, &sub_packed, 4u);
    const __half2 h_dec = __hsub2(h_raw, h_sub);
    uint32_t out = 0u;
    memcpy(&out, &h_dec, 4u);
    return out;
}

SILQ_DEV_INLINE uint32_t u4bytes_hi_to_fp16x2_bits_dev(uint32_t u4, uint32_t sub_packed) {
    const uint32_t raw = (((u4 >> 16) & 0x00FFu) | ((u4 >> 8) & 0x00FF0000u)) | 0x64006400u;
    __half2 h_raw, h_sub;
    memcpy(&h_raw, &raw, 4u);
    memcpy(&h_sub, &sub_packed, 4u);
    const __half2 h_dec = __hsub2(h_raw, h_sub);
    uint32_t out = 0u;
    memcpy(&out, &h_dec, 4u);
    return out;
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_3bpw_mma_sm86(
    const uint8_t* __restrict__ w_planes,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ a_hi_f16,
    const __half* __restrict__ a_lo_f16,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t B,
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
    const uint32_t n_grp128 = in_dim >> 7;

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
            sm_ahi[bb][kk] = (bb < B) ? a_hi_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
            sm_alo[bb][kk] = (bb < B) ? a_lo_f16[static_cast<uint64_t>(bb) * in_dim + sg * 32u + kk] : __float2half_rn(0.0f);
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

// SoftcappedSwiGLU(4.0, 25.0) + online H_4 + Q22 fusion (consumes [2*inter] gate+up buffer -> Q22 of [inter])
__global__ __launch_bounds__(128, 10)
void gemv_b1_softcapped_swiglu_h4_q22_sm86(
    const float* __restrict__ gate_up_in,
    int8_t* __restrict__ mid_q_hi,
    int8_t* __restrict__ mid_q_md,
    int8_t* __restrict__ mid_q_lo,
    float* __restrict__ mid_sc,
    int32_t* __restrict__ mid_sumq,
    uint32_t inter_dim
) {
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 3);
    const uint32_t n_grp32 = inter_dim >> 5;
    if (g >= n_grp32) return;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t base = g * 32u + sub * 4u;

    const float a0 = softcapped_swiglu_dev(gate_up_in[base + 0u], gate_up_in[inter_dim + base + 0u]);
    const float a1 = softcapped_swiglu_dev(gate_up_in[base + 1u], gate_up_in[inter_dim + base + 1u]);
    const float a2 = softcapped_swiglu_dev(gate_up_in[base + 2u], gate_up_in[inter_dim + base + 2u]);
    const float a3 = softcapped_swiglu_dev(gate_up_in[base + 3u], gate_up_in[inter_dim + base + 3u]);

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
    uint32_t h0, h1, h2, h3, m0, m1, m2, m3, l0, l1, l2, l3;
    quant22_split_f32_to_s8(t0, sc, q0, h0, m0, l0);
    quant22_split_f32_to_s8(t1, sc, q1, h1, m1, l1);
    quant22_split_f32_to_s8(t2, sc, q2, h2, m2, l2);
    quant22_split_f32_to_s8(t3, sc, q3, h3, m3, l3);
    *reinterpret_cast<uint32_t*>(mid_q_hi + base) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    *reinterpret_cast<uint32_t*>(mid_q_md + base) = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
    *reinterpret_cast<uint32_t*>(mid_q_lo + base) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);

    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    if (sub == 0u) {
        mid_sc[g] = sc;
        mid_sumq[g] = qsum;
    }
}

// Native BF16 uint4 GEMV for the 12 unquantized L6..17 wo_ud loop tensors (168 BF16 set)
__global__ __launch_bounds__(128, 12)
void gemv_b1_bf16_uint4_sm86(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint32_t out_dim,
    uint32_t in_dim
) {
    __shared__ float sm_warp4[4];
    const uint32_t r = blockIdx.x;
    if (r >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_u4 = in_dim >> 3; // 8 BF16 elements per uint4 (16 B)
    const uint4* rw4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(r) * in_dim);

    float acc = 0.0f;
    for (uint32_t blk = tid; blk < n_u4; blk += 128u) {
        const uint4 wv = rw4[blk];
        const float4 xf0 = *reinterpret_cast<const float4*>(x_f32 + blk * 8u);
        const float4 xf1 = *reinterpret_cast<const float4*>(x_f32 + blk * 8u + 4u);
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x))       * xf0.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16)) * xf0.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y))       * xf0.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16)) * xf0.w;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z))       * xf1.x;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.z >> 16)) * xf1.y;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w))       * xf1.z;
        acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.w >> 16)) * xf1.w;
    }
    const float out_v = tree_reduce_128_sm86(acc, sm_warp4);
    if (tid == 0u) y_out[r] = out_v;
}

// Causal ShortConv (kernel=4) with static/dynamic weights & 1/sqrt(5) or 1/sqrt(9) residual scale
__global__ __launch_bounds__(256, 6)
void sconv_k4_fused_sm86(
    float* __restrict__ x_io,
    float* __restrict__ conv_ring,
    const uint16_t* __restrict__ w_conv_bf16,
    const float* __restrict__ dyn_gate,
    uint32_t dim,
    float res_inv_sqrt
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= dim) return;
    const float h0 = conv_ring[0u * dim + d];
    const float h1 = conv_ring[1u * dim + d];
    const float h2 = conv_ring[2u * dim + d];
    const float x  = x_io[d];
    const float w0 = bf16_bits_to_f32_dev(w_conv_bf16[d * 4u + 0u]);
    const float w1 = bf16_bits_to_f32_dev(w_conv_bf16[d * 4u + 1u]);
    const float w2 = bf16_bits_to_f32_dev(w_conv_bf16[d * 4u + 2u]);
    const float w3 = bf16_bits_to_f32_dev(w_conv_bf16[d * 4u + 3u]);
    float c = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
    if (dyn_gate != nullptr) c *= dyn_gate[d];
    conv_ring[0u * dim + d] = h1;
    conv_ring[1u * dim + d] = h2;
    conv_ring[2u * dim + d] = x;
    x_io[d] = (x + c) * res_inv_sqrt;
}

// QK/Rel L2Clip + Q LogScale(floor=8192, alpha=0.1) + BF16 KV cache ring write
__global__ __launch_bounds__(128, 10)
void qkv_l2clip_logscale_kv_write_sm86(
    float* __restrict__ q_io,
    const uint16_t* __restrict__ q_clip_bf16,
    float* __restrict__ k_io,
    const uint16_t* __restrict__ k_clip_bf16,
    const float* __restrict__ v_in,
    float* __restrict__ rel_io,
    const uint16_t* __restrict__ rel_clip_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t seq_pos,
    uint32_t cache_slots
) {
    // Blocks 0..23 handle Q heads (24 heads, 128 lanes); blocks 24..31 handle K/V heads (8 heads)
    const uint32_t tid = threadIdx.x;
    const uint32_t bidx = blockIdx.x;
    if (bidx < N_Q_HEADS) {
        const uint32_t h = bidx;
        float qv = q_io[h * HEAD_DIM + tid];
        float ss = qv * qv;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
        __shared__ float sm_w[4];
        const uint32_t lane = tid & 31u, wid = tid >> 5;
        if (lane == 0u) sm_w[wid] = ss;
        __syncthreads();
        if (tid == 0u) sm_w[0] = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]);
        __syncthreads();
        const float nrm = sqrtf(sm_w[0] + 1.0e-12f);
        const float q_cap = (q_clip_bf16 != nullptr) ? bf16_bits_to_f32_dev(q_clip_bf16[h]) : QK_L2_CLIP_THRESH;
        const float clip_sc = (nrm > q_cap) ? (q_cap / nrm) : 1.0f;
        const float pos_ratio = fmaxf(static_cast<float>(seq_pos + 1u), LOG_SCALE_N_FLOOR) / LOG_SCALE_N_FLOOR;
        const float log_sc = 1.0f + LOG_SCALE_ALPHA * logf(pos_ratio);
        q_io[h * HEAD_DIM + tid] = qv * clip_sc * log_sc;

        if (rel_io != nullptr && tid < D_REL) {
            float rv = rel_io[h * D_REL + tid];
            float rss = rv * rv;
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) rss += __shfl_xor_sync(0x0000FFFFu, rss, st);
            const float rnrm = sqrtf(rss + 1.0e-12f);
            const float r_cap = (rel_clip_bf16 != nullptr) ? bf16_bits_to_f32_dev(rel_clip_bf16[h]) : REL_L2_CLIP_THRESH;
            rel_io[h * D_REL + tid] = rv * ((rnrm > r_cap) ? (r_cap / rnrm) : 1.0f) * log_sc;
        }
    } else if (bidx < (N_Q_HEADS + N_KV_HEADS)) {
        const uint32_t kvh = bidx - N_Q_HEADS;
        const float kv = k_io[kvh * HEAD_DIM + tid];
        float ss = kv * kv;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
        __shared__ float sm_w[4];
        const uint32_t lane = tid & 31u, wid = tid >> 5;
        if (lane == 0u) sm_w[wid] = ss;
        __syncthreads();
        if (tid == 0u) sm_w[0] = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]);
        __syncthreads();
        const float nrm = sqrtf(sm_w[0] + 1.0e-12f);
        const float k_cap = (k_clip_bf16 != nullptr) ? bf16_bits_to_f32_dev(k_clip_bf16[kvh]) : QK_L2_CLIP_THRESH;
        const float k_out = kv * ((nrm > k_cap) ? (k_cap / nrm) : 1.0f);
        k_io[kvh * HEAD_DIM + tid] = k_out;

        if (kv_cache_bf16 != nullptr && cache_slots > 0u) {
            const uint32_t slot = seq_pos % cache_slots;
            const uint64_t kv_stride = static_cast<uint64_t>(KV_DIM) * 2u;
            kv_cache_bf16[static_cast<uint64_t>(slot) * kv_stride + kvh * HEAD_DIM + tid] =
                f32_to_bf16_bits_dev(k_out);
            kv_cache_bf16[static_cast<uint64_t>(slot) * kv_stride + KV_DIM + kvh * HEAD_DIM + tid] =
                f32_to_bf16_bits_dev(v_in[kvh * HEAD_DIM + tid]);
        }
    }
}

// Split-KV online-softmax attention with distance rel_bias + learned attn_sink mass
__global__ __launch_bounds__(128, 10)
void attention_relbias_sink_split_sm86(
    const float* __restrict__ q_head,
    const float* __restrict__ rel_head,
    const uint16_t* __restrict__ kv_cache_bf16,
    const uint16_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ attn_sink_bf16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    uint32_t seq_pos,
    uint32_t win_len,
    uint32_t cache_slots,
    uint32_t split_cnt
) {
    // grid=(N_Q_HEADS, split_cnt), block=128 (1 lane per head_dim d=0..127)
    __shared__ float sm_warp4[4];
    const uint32_t qh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t kvh = qh / GQA_GROUP;

    const uint32_t t_end = seq_pos + 1u;
    const uint32_t t_begin = (win_len > 0u && t_end > win_len) ? (t_end - win_len) : 0u;
    const uint32_t span = t_end - t_begin;
    const uint32_t per = (span + split_cnt - 1u) / split_cnt;
    const uint32_t lo = t_begin + sp * per;
    const uint32_t hi = min(t_end, lo + per);

    const float qd = q_head[qh * HEAD_DIM + d] * 0.08838834764831845f; // 1/sqrt(128)
    float m_max = (sp == 0u && attn_sink_bf16 != nullptr) ? bf16_bits_to_f32_dev(attn_sink_bf16[qh]) : -INFINITY;
    float l_sum = (sp == 0u && attn_sink_bf16 != nullptr) ? 1.0f : 0.0f;
    float acc_v = 0.0f;
    const uint64_t kv_stride = static_cast<uint64_t>(KV_DIM) * 2u;

    for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t slot = t % cache_slots;
        const float kd = bf16_bits_to_f32_dev(
            kv_cache_bf16[static_cast<uint64_t>(slot) * kv_stride + kvh * HEAD_DIM + d]);
        float score = tree_reduce_128_sm86(qd * kd, sm_warp4);
        if (rel_head != nullptr && rel_proj_bf16 != nullptr) {
            const uint32_t dist = seq_pos - t;
            float rb = 0.0f;
            if (dist < REL_EXTENT && d < D_REL) {
                rb = rel_head[qh * D_REL + d] *
                     bf16_bits_to_f32_dev(rel_proj_bf16[static_cast<uint64_t>(dist) * D_REL + d]);
            }
            score += tree_reduce_128_sm86(rb, sm_warp4);
        }
        const float m_new = fmaxf(m_max, score);
        const float p_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p_cur = expf(score - m_new);
        const float vd = bf16_bits_to_f32_dev(
            kv_cache_bf16[static_cast<uint64_t>(slot) * kv_stride + KV_DIM + kvh * HEAD_DIM + d]);
        acc_v = acc_v * p_old + p_cur * vd;
        l_sum = l_sum * p_old + p_cur;
        m_max = m_new;
    }

    const uint32_t idx_sp = qh * split_cnt + sp;
    partial_out[static_cast<uint64_t>(idx_sp) * HEAD_DIM + d] = acc_v;
    if (d == 0u) {
        partial_m[idx_sp] = m_max;
        partial_l[idx_sp] = l_sum;
    }
}

__global__ __launch_bounds__(128, 10)
void attention_merge_h4_q22_fast_sm86(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_gate,
    float* __restrict__ merged_out_f32,
    int8_t* __restrict__ q_hi,
    int8_t* __restrict__ q_md,
    int8_t* __restrict__ q_lo,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sumq,
    uint32_t split_cnt
) {
    __shared__ float sm_val[HEAD_DIM];
    const uint32_t qh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    float m_max = -INFINITY;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) {
        m_max = fmaxf(m_max, partial_m[qh * split_cnt + sp]);
    }
    float num = 0.0f, den = 0.0f;
    for (uint32_t sp = 0u; sp < split_cnt; ++sp) {
        const uint32_t idx = qh * split_cnt + sp;
        const float l = partial_l[idx];
        if (l > 0.0f) {
            const float w = expf(partial_m[idx] - m_max);
            num += partial_out[static_cast<uint64_t>(idx) * HEAD_DIM + d] * w;
            den += l * w;
        }
    }
    float val = (den > 0.0f) ? (num / den) : 0.0f;
    if (attn_gate != nullptr) {
        const float g = attn_gate[qh * HEAD_DIM + d];
        val *= (1.0f / (1.0f + expf(-g)));
    }
    sm_val[d] = val;
    const uint32_t out_idx = qh * HEAD_DIM + d;
    if (merged_out_f32 != nullptr) merged_out_f32[out_idx] = val;
    __syncthreads();

    // 32 threads (8 lanes x 4 groups of 32) perform exact inline H_4 + Q22 across the 128 dims
    if (q_hi != nullptr && d < 32u) {
        const uint32_t local_g = d >> 3;       // 0..3 within head
        const uint32_t sub = d & 7u;           // 0..7
        const uint32_t base_local = local_g * 32u + sub * 4u;
        const uint32_t g_global = qh * 4u + local_g;
        const uint32_t base_global = g_global * 32u + sub * 4u;

        const float a0 = sm_val[base_local + 0u], a1 = sm_val[base_local + 1u];
        const float a2 = sm_val[base_local + 2u], a3 = sm_val[base_local + 3u];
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
        uint32_t h0, h1, h2, h3, m0, m1, m2, m3, l0, l1, l2, l3;
        quant22_split_f32_to_s8(t0, sc, q0, h0, m0, l0);
        quant22_split_f32_to_s8(t1, sc, q1, h1, m1, l1);
        quant22_split_f32_to_s8(t2, sc, q2, h2, m2, l2);
        quant22_split_f32_to_s8(t3, sc, q3, h3, m3, l3);
        *reinterpret_cast<uint32_t*>(q_hi + base_global) = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
        *reinterpret_cast<uint32_t*>(q_md + base_global) = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        *reinterpret_cast<uint32_t*>(q_lo + base_global) = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);

        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
        if (sub == 0u) {
            x_sc[g_global] = sc;
            x_sumq[g_global] = qsum;
        }
    }
}

// Batched native BF16 mma.sync.m16n8k16 GEMM for the 12 unquantized L6..17 wo_ud tensors (B > 1)
__global__ __launch_bounds__(128, 10)
void gemm_b16_bf16_mma_sm86(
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
        for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
            const uint32_t mr = idx >> 5, kk = idx & 31u, row_idx = m_base + mr;
            sm_w[mr][kk] = (row_idx < out_dim) ? w_bf16[static_cast<uint64_t>(row_idx) * in_dim + g * 32u + kk] : 0u;
        }
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t bb = idx >> 5, kk = idx & 31u;
            sm_a[bb][kk] = (bb < B) ? a_bf16[static_cast<uint64_t>(bb) * in_dim + g * 32u + kk] : 0u;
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
            const uint32_t b0 = static_cast<uint32_t>(sm_a[gid][k0]) | (static_cast<uint32_t>(sm_a[gid][k0 + 1u]) << 16);
            const uint32_t b1 = static_cast<uint32_t>(sm_a[gid][k1]) | (static_cast<uint32_t>(sm_a[gid][k1 + 1u]) << 16);
            mma_m16n8k16_bf16_dev(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (B > 8u) {
                const uint32_t c2 = gid + 8u;
                const uint32_t b2 = static_cast<uint32_t>(sm_a[c2][k0]) | (static_cast<uint32_t>(sm_a[c2][k0 + 1u]) << 16);
                const uint32_t b3 = static_cast<uint32_t>(sm_a[c2][k1]) | (static_cast<uint32_t>(sm_a[c2][k1 + 1u]) << 16);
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

__global__ __launch_bounds__(256, 6)
void attn_res_reduce_sm86(
    const float* __restrict__ block_states,
    const uint16_t* __restrict__ res_proj_bf16,
    const uint16_t* __restrict__ res_norm_bf16,
    float* __restrict__ h_out,
    uint32_t n_sources,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_w[8];
    __shared__ float sm_scores[16];
    const uint32_t tid = threadIdx.x;
    const uint32_t src_lim = min(n_sources, 16u);

    for (uint32_t s = 0u; s < src_lim; ++s) {
        const float* xs = block_states + static_cast<uint64_t>(s) * dim;
        float ss = 0.0f, dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = xs[i];
            ss += x * x;
            dot += x * bf16_bits_to_f32_dev(res_proj_bf16[i]);
        }
        const uint32_t lane = tid & 31u, wid = tid >> 5;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, st);
            dot += __shfl_xor_sync(0xffffffffu, dot, st);
        }
        if (lane == 0u) sm_w[wid] = ss;
        __syncthreads();
        const float rms = (tid == 0u) ? rsqrtf(((sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) +
                                                (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7])) / static_cast<float>(dim) + eps) : 0.0f;
        if (lane == 0u) sm_w[wid] = dot;
        __syncthreads();
        if (tid == 0u) {
            const float dtot = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]) +
                               (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]);
            sm_scores[s] = dtot * rms;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint32_t s = 0u; s < src_lim; ++s) mx = fmaxf(mx, sm_scores[s]);
        float lsum = 0.0f;
        for (uint32_t s = 0u; s < src_lim; ++s) {
            const float p = expf(sm_scores[s] - mx);
            sm_scores[s] = p;
            lsum += p;
        }
        const float inv = 1.0f / fmaxf(lsum, 1.0e-12f);
        for (uint32_t s = 0u; s < src_lim; ++s) sm_scores[s] *= inv;
    }
    __syncthreads();

    for (uint32_t i = tid; i < dim; i += 256u) {
        float sum = 0.0f;
        for (uint32_t s = 0u; s < src_lim; ++s) {
            sum += sm_scores[s] * block_states[static_cast<uint64_t>(s) * dim + i];
        }
        const float w = (res_norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(res_norm_bf16[i]) : 1.0f;
        h_out[i] += sum * w;
    }
}

// Top-8 MoE Router (128 experts) + pre-gate router predictor DMA prefetch bitmask
__global__ __launch_bounds__(128, 10)
void moe_router_topk8_prefetch_sm86(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ router_bf16,
    const float* __restrict__ router_bias_f32,
    const uint32_t* __restrict__ hot_mask_u32,
    uint32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t* __restrict__ out_cold_bitmap,
    uint32_t dim,
    float route_scale
) {
    // 128 threads: lane `e` computes logit for expert `e`, using SMEM for top_w/cold_bits (0 stack/spill!)
    __shared__ float sm_scores[N_EXPERTS];
    __shared__ uint8_t sm_used[N_EXPERTS];
    __shared__ float sm_topw[TOP_K_EXPERTS];
    __shared__ uint32_t sm_cold[4];

    const uint32_t e = threadIdx.x;
    const uint16_t* w_row = router_bf16 + static_cast<uint64_t>(e) * dim;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        acc += bf16_bits_to_f32_dev(w_row[i]) * x_in[i];
    }
    const float sc = acc + ((router_bias_f32 != nullptr) ? router_bias_f32[e] : 0.0f);
    sm_scores[e] = sc;
    sm_used[e] = 0u;
    if (e < 4u) sm_cold[e] = 0u;
    __syncthreads();

    if (e == 0u) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) {
            float best = -INFINITY;
            uint32_t best_id = 0u;
            for (uint32_t cand = 0u; cand < N_EXPERTS; ++cand) {
                if (sm_used[cand] == 0u && sm_scores[cand] > best) {
                    best = sm_scores[cand];
                    best_id = cand;
                }
            }
            sm_used[best_id] = 1u;
            const float sig = 1.0f / (1.0f + expf(-best));
            sm_topw[k] = sig;
            wsum += sig;
            out_expert_ids[k] = best_id;
            const uint32_t word_i = best_id >> 5;
            const uint32_t bit_i = best_id & 31u;
            const bool is_hot = (hot_mask_u32 != nullptr) && ((hot_mask_u32[word_i] >> bit_i) & 1u);
            if (!is_hot) sm_cold[word_i] |= (1u << bit_i);
        }
        const float inv = route_scale / fmaxf(wsum, 1.0e-12f);
        for (uint32_t k = 0u; k < TOP_K_EXPERTS; ++k) out_expert_weights[k] = sm_topw[k] * inv;
        if (out_cold_bitmap != nullptr) {
            for (uint32_t w = 0u; w < 4u; ++w) out_cold_bitmap[w] = sm_cold[w];
        }
    }
}

// pre-gate router predictor (2304 -> 128 ReLU -> 128 scores) emitting lookahead cold prefetch bitmap
__global__ __launch_bounds__(128, 10)
void p223a_router_predictor_sm86(
    const float* __restrict__ h_in,
    const uint16_t* __restrict__ pred_w1_bf16,
    const uint16_t* __restrict__ pred_w2_bf16,
    const uint32_t* __restrict__ next_hot_mask_u32,
    uint32_t* __restrict__ out_prefetch_cold_bitmap,
    uint32_t dim
) {
    __shared__ float sm_hid[P223A_PRED_HIDDEN];
    __shared__ uint32_t sm_cold[4];
    const uint32_t k = threadIdx.x;
    const uint16_t* w1_row = pred_w1_bf16 + static_cast<uint64_t>(k) * dim;
    float acc1 = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        acc1 += bf16_bits_to_f32_dev(w1_row[i]) * h_in[i];
    }
    sm_hid[k] = fmaxf(0.0f, acc1);
    if (k < 4u) sm_cold[k] = 0u;
    __syncthreads();

    const uint16_t* w2_row = pred_w2_bf16 + static_cast<uint64_t>(k) * P223A_PRED_HIDDEN;
    float acc2 = 0.0f;
    for (uint32_t j = 0u; j < P223A_PRED_HIDDEN; ++j) {
        acc2 += bf16_bits_to_f32_dev(w2_row[j]) * sm_hid[j];
    }
    sm_hid[k] = acc2;
    __syncthreads();

    if (k == 0u && out_prefetch_cold_bitmap != nullptr) {
        for (uint32_t t = 0u; t < 24u; ++t) {
            float best = -INFINITY;
            uint32_t best_id = 0u;
            for (uint32_t c = 0u; c < N_EXPERTS; ++c) {
                if (sm_hid[c] > best) { best = sm_hid[c]; best_id = c; }
            }
            sm_hid[best_id] = -INFINITY;
            const uint32_t wi = best_id >> 5, bi = best_id & 31u;
            const bool is_hot = (next_hot_mask_u32 != nullptr) && ((next_hot_mask_u32[wi] >> bi) & 1u);
            if (!is_hot) sm_cold[wi] |= (1u << bi);
        }
        for (uint32_t w = 0u; w < 4u; ++w) out_prefetch_cold_bitmap[w] = sm_cold[w];
    }
}

// Cayley-damped BF16 loop controller gate (pass >= 4 damping beta >= 0.55 = 11/20)
__global__ __launch_bounds__(256, 6)
void cayley_damped_msg_gate_sm86(
    const float* __restrict__ msg_raw,
    const uint16_t* __restrict__ gate_gain_bf16,
    const uint16_t* __restrict__ forget_bf16,
    float* __restrict__ carry_state,
    float* __restrict__ h_out,
    uint32_t dim,
    uint32_t pass_idx,
    float gamma_damp
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= dim) return;
    float beta = 1.0f;
    if (pass_idx > 3u) {
        beta = DUAL_AXIS_BETA_MIN + (1.0f - DUAL_AXIS_BETA_MIN) * powf(gamma_damp, static_cast<float>(pass_idx - 3u));
    }
    const float g = (gate_gain_bf16 != nullptr) ? bf16_bits_to_f32_dev(gate_gain_bf16[i]) : 1.0f;
    const float f = (forget_bf16 != nullptr) ? (1.0f / (1.0f + expf(-bf16_bits_to_f32_dev(forget_bf16[i])))) : 0.5f;
    const float upd = msg_raw[i] * g;
    const float prev = carry_state[i];
    const float nxt = f * prev + (1.0f - f) * beta * upd;
    carry_state[i] = nxt;
    h_out[i] += beta * upd;
}

// RiccatiDecoupling Contraction Monitor + Adaptive K(t) in {1..5} Halt Epilogue
__global__ __launch_bounds__(128, 10)
void riccati_adaptive_halt_epilogue_sm86(
    const float* __restrict__ prev_exit,
    const float* __restrict__ cur_exit,
    const float* __restrict__ prev_delta,
    uint32_t dim,
    uint32_t pass_idx,
    float tau_halt,
    HoloSphereRazorCanary64* canary,
    uint32_t* __restrict__ out_should_halt,
    float* __restrict__ out_metrics3
) {
    __shared__ float sm_warp4[4];
    const uint32_t tid = threadIdx.x;
    float sp = 0.0f, sc = 0.0f, sd = 0.0f, dp = 0.0f, spd = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float a = prev_exit[i];
        const float b = cur_exit[i];
        const float diff = b - a;
        sp += a * a;
        sc += b * b;
        sd += diff * diff;
        dp += a * b;
        if (prev_delta != nullptr) {
            const float pd = prev_delta[i];
            spd += pd * pd;
        }
    }
    const float n_prev = sqrtf(tree_reduce_128_sm86(sp, sm_warp4));
    __syncthreads();
    const float n_cur  = sqrtf(tree_reduce_128_sm86(sc, sm_warp4));
    __syncthreads();
    const float n_diff = sqrtf(tree_reduce_128_sm86(sd, sm_warp4));
    __syncthreads();
    const float dot_pc = tree_reduce_128_sm86(dp, sm_warp4);
    __syncthreads();
    const float n_pd   = (prev_delta != nullptr) ? sqrtf(tree_reduce_128_sm86(spd, sm_warp4)) : 0.0f;

    if (tid == 0u) {
        const float step_ratio = n_diff / (n_prev + 1.0e-6f);
        const float cos_v = (n_prev > 0.0f && n_cur > 0.0f)
            ? fminf(1.0f, fmaxf(-1.0f, dot_pc / (n_prev * n_cur)))
            : ((n_prev == 0.0f && n_cur == 0.0f) ? 1.0f : 0.0f);
        const float rho_hat = (prev_delta != nullptr && n_pd > 1.0e-12f) ? (n_diff / n_pd) : 0.0f;

        uint32_t halt = 0u;
        const bool k_invalid = (pass_idx < MIN_LOOP_PASSES || pass_idx > MAX_LOOP_PASSES);
        const bool diverged = (!isfinite(rho_hat) || (prev_delta != nullptr && rho_hat >= static_cast<float>(RICCATI_RHO_MAX)) ||
                               !isfinite(cos_v) || !isfinite(step_ratio) ||
                               step_ratio >= S164_STEP_RATIO_MAX || cos_v < EXIT_COS_MIN);
        if (k_invalid || diverged) {
            if (canary != nullptr) {
                canary->refusal_work_count_u32 += 1u;
                canary->poisoned_u32 = 1u;
            }
            halt = 2u; // Refusal / SafeHalt
        } else if (pass_idx == MAX_LOOP_PASSES ||
                   (pass_idx == 1u && step_ratio < tau_halt * 0.25f && cos_v >= 0.96f) ||
                   (pass_idx >= 2u && step_ratio < tau_halt &&
                    rho_hat < static_cast<float>(RICCATI_RHO_STAR) && cos_v >= 0.85f)) {
            if (canary != nullptr) canary->adaptive_k_halted_u32 += 1u;
            halt = 1u;
        }
        if (out_should_halt != nullptr) *out_should_halt = halt;
        if (out_metrics3 != nullptr) {
            out_metrics3[0] = rho_hat;
            out_metrics3[1] = step_ratio;
            out_metrics3[2] = cos_v;
        }
    }
}

// Stage-2 vectorized F32 -> dual-BF16 split (hi + lo = 15+ bits precision on wo_ud MMA)
__global__ __launch_bounds__(128, 12)
void quant_f32_to_bf16_pair_sm86(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_hi_bf16,
    uint16_t* __restrict__ dst_lo_bf16,
    uint32_t n_elem
) {
    const uint32_t tid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t idx4 = tid * 4u;
    if (idx4 + 3u < n_elem) {
        const float4 vf = *reinterpret_cast<const float4*>(src_f32 + idx4);
        const uint16_t h0 = f32_to_bf16_bits_dev(vf.x);
        const uint16_t h1 = f32_to_bf16_bits_dev(vf.y);
        const uint16_t h2 = f32_to_bf16_bits_dev(vf.z);
        const uint16_t h3 = f32_to_bf16_bits_dev(vf.w);
        const uint16_t l0 = f32_to_bf16_bits_dev(vf.x - bf16_bits_to_f32_dev(h0));
        const uint16_t l1 = f32_to_bf16_bits_dev(vf.y - bf16_bits_to_f32_dev(h1));
        const uint16_t l2 = f32_to_bf16_bits_dev(vf.z - bf16_bits_to_f32_dev(h2));
        const uint16_t l3 = f32_to_bf16_bits_dev(vf.w - bf16_bits_to_f32_dev(h3));
        const uint2 hp = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        const uint2 lp = make_uint2(
            static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
            static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
        *reinterpret_cast<uint2*>(dst_hi_bf16 + idx4) = hp;
        *reinterpret_cast<uint2*>(dst_lo_bf16 + idx4) = lp;
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t k = idx4 + j;
            if (k < n_elem) {
                const float v = src_f32[k];
                const uint16_t bh = f32_to_bf16_bits_dev(v);
                dst_hi_bf16[k] = bh;
                dst_lo_bf16[k] = f32_to_bf16_bits_dev(v - bf16_bits_to_f32_dev(bh));
            }
        }
    }
}

// Silqing 2.0: F32 -> triple-BF16 split (hi + md + lo = full 24-bit FP32 mantissa precision on wo_ud MMA)
__global__ __launch_bounds__(128, 12)
void quant_f32_to_bf16_triple_sm86(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_hi_bf16,
    uint16_t* __restrict__ dst_md_bf16,
    uint16_t* __restrict__ dst_lo_bf16,
    uint32_t n_elem
) {
    const uint32_t tid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t idx4 = tid * 4u;
    if (idx4 + 3u < n_elem) {
        const float4 vf = *reinterpret_cast<const float4*>(src_f32 + idx4);
        const uint16_t h0 = f32_to_bf16_bits_dev(vf.x);
        const uint16_t h1 = f32_to_bf16_bits_dev(vf.y);
        const uint16_t h2 = f32_to_bf16_bits_dev(vf.z);
        const uint16_t h3 = f32_to_bf16_bits_dev(vf.w);
        const float r0 = vf.x - bf16_bits_to_f32_dev(h0);
        const float r1 = vf.y - bf16_bits_to_f32_dev(h1);
        const float r2 = vf.z - bf16_bits_to_f32_dev(h2);
        const float r3 = vf.w - bf16_bits_to_f32_dev(h3);
        const uint16_t m0 = f32_to_bf16_bits_dev(r0);
        const uint16_t m1 = f32_to_bf16_bits_dev(r1);
        const uint16_t m2 = f32_to_bf16_bits_dev(r2);
        const uint16_t m3 = f32_to_bf16_bits_dev(r3);
        const uint16_t l0 = f32_to_bf16_bits_dev(r0 - bf16_bits_to_f32_dev(m0));
        const uint16_t l1 = f32_to_bf16_bits_dev(r1 - bf16_bits_to_f32_dev(m1));
        const uint16_t l2 = f32_to_bf16_bits_dev(r2 - bf16_bits_to_f32_dev(m2));
        const uint16_t l3 = f32_to_bf16_bits_dev(r3 - bf16_bits_to_f32_dev(m3));
        *reinterpret_cast<uint2*>(dst_hi_bf16 + idx4) = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        *reinterpret_cast<uint2*>(dst_md_bf16 + idx4) = make_uint2(
            static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16),
            static_cast<uint32_t>(m2) | (static_cast<uint32_t>(m3) << 16));
        *reinterpret_cast<uint2*>(dst_lo_bf16 + idx4) = make_uint2(
            static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
            static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t k = idx4 + j;
            if (k < n_elem) {
                const float v = src_f32[k];
                const uint16_t bh = f32_to_bf16_bits_dev(v);
                const float r1 = v - bf16_bits_to_f32_dev(bh);
                const uint16_t bm = f32_to_bf16_bits_dev(r1);
                dst_hi_bf16[k] = bh;
                dst_md_bf16[k] = bm;
                dst_lo_bf16[k] = f32_to_bf16_bits_dev(r1 - bf16_bits_to_f32_dev(bm));
            }
        }
    }
}

// Stage-2 Exact l-1 Normed-Residual x True W_router[nl] Lookahead + (p-1) Active Union
__global__ __launch_bounds__(256, 5)
void p223a_exact_router_lookahead_sm86(
    const float* __restrict__ h_in,
    const uint16_t* __restrict__ next_post_attn_norm_bf16,
    const uint16_t* __restrict__ next_router_bf16,
    const float* __restrict__ next_router_bias_f32,
    const uint32_t* __restrict__ next_hot_mask_u32,
    const uint32_t* __restrict__ prev_active_bm_u32,
    uint32_t has_prev_active,
    uint32_t top_m,
    uint32_t* __restrict__ out_pred_all_bm_u32,
    uint32_t* __restrict__ out_pred_cold_bm_u32,
    uint32_t dim,
    float eps
) {
    __shared__ float sm_x[HIDDEN_SIZE];
    __shared__ float sm_warp8[8];
    __shared__ float sm_sel[N_EXPERTS];
    __shared__ uint32_t sm_pred_all[4];

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const float* hb = h_in + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = hb[i];
        sm_x[i] = v;
        ss += v * v;
    }
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, st);
    if (lane == 0u) sm_warp8[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float tot = (sm_warp8[0] + sm_warp8[1]) + (sm_warp8[2] + sm_warp8[3]) +
                          (sm_warp8[4] + sm_warp8[5]) + (sm_warp8[6] + sm_warp8[7]);
        sm_warp8[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_warp8[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float g = (next_post_attn_norm_bf16 != nullptr) ? bf16_bits_to_f32_dev(__ldg(&next_post_attn_norm_bf16[i])) : 1.0f;
        sm_x[i] = sm_x[i] * inv_rms * g;
    }
    __syncthreads();

    const uint32_t n_u2 = dim >> 2;
    for (uint32_t it = 0u; it < (N_EXPERTS / 8u); ++it) {
        const uint32_t e = wid + it * 8u;
        const uint2* w_row2 = reinterpret_cast<const uint2*>(next_router_bf16 + static_cast<uint64_t>(e) * dim);
        float acc = 0.0f;
        for (uint32_t u = lane; u < n_u2; u += 32u) {
            const uint2 wv = __ldg(&w_row2[u]);
            const float4 x0 = *reinterpret_cast<const float4*>(sm_x + u * 4u);
            acc += bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x))       * x0.x
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.x >> 16)) * x0.y
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y))       * x0.z
                 + bf16_bits_to_f32_dev(static_cast<uint16_t>(wv.y >> 16)) * x0.w;
        }
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, st);
        if (lane == 0u) {
            const float sig = 1.0f / (1.0f + expf(-acc));
            sm_sel[e] = sig + ((next_router_bias_f32 != nullptr) ? __ldg(&next_router_bias_f32[e]) : 0.0f);
        }
    }
    if (tid < 4u) sm_pred_all[tid] = 0u;
    __syncthreads();

    if (wid == 0u) {
        float v0 = sm_sel[lane + 0u];
        float v1 = sm_sel[lane + 32u];
        float v2 = sm_sel[lane + 64u];
        float v3 = sm_sel[lane + 96u];
        const uint32_t m_lim = min(top_m, N_EXPERTS);
        for (uint32_t t = 0u; t < m_lim; ++t) {
            float bv = v0;
            uint32_t bi = lane;
            if (v1 > bv) { bv = v1; bi = lane + 32u; }
            if (v2 > bv) { bv = v2; bi = lane + 64u; }
            if (v3 > bv) { bv = v3; bi = lane + 96u; }
#pragma unroll
            for (int st = 16; st >= 1; st >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, st);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, st);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31u) == lane) {
                const uint32_t seg = bi >> 5;
                if (seg == 0u) v0 = -INFINITY;
                else if (seg == 1u) v1 = -INFINITY;
                else if (seg == 2u) v2 = -INFINITY;
                else v3 = -INFINITY;
            }
            if (lane == 0u) sm_pred_all[bi >> 5] |= (1u << (bi & 31u));
        }
    }
    __syncthreads();

    if (tid < 4u) {
        uint32_t bm = sm_pred_all[tid];
        if (has_prev_active != 0u && prev_active_bm_u32 != nullptr) {
            bm |= prev_active_bm_u32[static_cast<uint64_t>(b) * 4u + tid];
        }
        if (out_pred_all_bm_u32 != nullptr) {
            out_pred_all_bm_u32[static_cast<uint64_t>(b) * 4u + tid] = bm;
        }
        if (out_pred_cold_bm_u32 != nullptr) {
            const uint32_t hm = (next_hot_mask_u32 != nullptr) ? next_hot_mask_u32[tid] : 0u;
            out_pred_cold_bm_u32[static_cast<uint64_t>(b) * 4u + tid] = bm & ~hm;
        }
    }
}

// Fast B=1 single-warp sigmoid+bias+topM+(p-1) union emitting top-2 cold candidates in score order
__global__ __launch_bounds__(128, 12)
void p223a_b1_topk_union_sm86(
    const float* __restrict__ router_logits,
    const float* __restrict__ next_router_bias_f32,
    const uint32_t* __restrict__ next_hot_mask_u32,
    const uint32_t* __restrict__ prev_active_bm_u32,
    uint32_t has_prev_active,
    uint32_t top_m,
    uint32_t* __restrict__ out_pred_all_bm_u32,
    uint32_t* __restrict__ out_pred_cold_bm_u32
) {
    __shared__ uint32_t sm_bm[4];
    __shared__ uint32_t sm_top_cold[2];
    __shared__ uint32_t sm_top_cold_cnt;
    const uint32_t tid = threadIdx.x;
    if (tid < 4u) sm_bm[tid] = 0u;
    if (tid < 2u) sm_top_cold[tid] = 0xFFFFFFFFu;
    if (tid == 0u) sm_top_cold_cnt = 0u;
    const float bias = (next_router_bias_f32 != nullptr) ? __ldg(&next_router_bias_f32[tid]) : 0.0f;
    const float score = (1.0f / (1.0f + expf(-router_logits[tid]))) + bias;
    __shared__ float sm_sc[N_EXPERTS];
    sm_sc[tid] = score;
    __syncthreads();

    if (tid < 32u) {
        float v0 = sm_sc[tid + 0u];
        float v1 = sm_sc[tid + 32u];
        float v2 = sm_sc[tid + 64u];
        float v3 = sm_sc[tid + 96u];
        const uint32_t m_lim = min(top_m, N_EXPERTS);
        for (uint32_t t = 0u; t < m_lim; ++t) {
            float bv = v0;
            uint32_t bi = tid;
            if (v1 > bv) { bv = v1; bi = tid + 32u; }
            if (v2 > bv) { bv = v2; bi = tid + 64u; }
            if (v3 > bv) { bv = v3; bi = tid + 96u; }
#pragma unroll
            for (int st = 16; st >= 1; st >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, st);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, st);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31u) == tid) {
                const uint32_t seg = bi >> 5;
                if (seg == 0u) v0 = -INFINITY;
                else if (seg == 1u) v1 = -INFINITY;
                else if (seg == 2u) v2 = -INFINITY;
                else v3 = -INFINITY;
            }
            if (tid == 0u) {
                sm_bm[bi >> 5] |= (1u << (bi & 31u));
                if (next_hot_mask_u32 != nullptr &&
                    ((next_hot_mask_u32[bi >> 5] >> (bi & 31u)) & 1u) == 0u) {
                    if (sm_top_cold_cnt == 0u || (sm_top_cold_cnt == 1u && t < 6u)) {
                        sm_top_cold[sm_top_cold_cnt++] = bi;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < 4u) {
        uint32_t bm = sm_bm[tid];
        if (has_prev_active != 0u && prev_active_bm_u32 != nullptr) bm |= prev_active_bm_u32[tid];
        if (out_pred_all_bm_u32 != nullptr) out_pred_all_bm_u32[tid] = bm;
        if (out_pred_cold_bm_u32 != nullptr) {
            uint32_t cbm = 0u;
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t ce = sm_top_cold[c];
                if (ce < N_EXPERTS && (ce >> 5) == tid) cbm |= (1u << (ce & 31u));
            }
            out_pred_cold_bm_u32[tid] = cbm;
        }
    }
}

// Stage-2 + V2 contractive Riccati-Cayley extrapolation damper on p >= 3 (strictly zero S97 orthogonal leak)
__global__ __launch_bounds__(128, 10)
void riccati_cayley_extrap_f32_sm86(
    const float* __restrict__ h_prev,
    const float* __restrict__ f_raw,
    const float* __restrict__ prev_delta,
    const float* __restrict__ q_keep_col64,
    const float* __restrict__ u_8xd,
    const float* __restrict__ v_8xd,
    const float* __restrict__ inv64,
    float* __restrict__ h_next_out,
    uint32_t dim,
    uint32_t rank_keep,
    float eta_p,
    float alpha_cay,
    float rho_guard,
    uint32_t enable_flag,
    float d_keep_scale = 1.0f,
    float rho_total_guard = 0.0f
) {
    __shared__ float sm_delta[HIDDEN_SIZE];
    __shared__ float sm_proj[HIDDEN_SIZE];
    __shared__ float sm_warp4[4];
    __shared__ float sm_z[WOODBURY_RANK];
    __shared__ float sm_y[WOODBURY_RANK];

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* hp = h_prev + static_cast<uint64_t>(b) * dim;
    const float* fr = f_raw  + static_cast<uint64_t>(b) * dim;
    float* ho       = h_next_out + static_cast<uint64_t>(b) * dim;

    if (enable_flag == 0u) {
        for (uint32_t i = tid; i < dim; i += 128u) ho[i] = fr[i];
        return;
    }

    const float* pd = (prev_delta != nullptr) ? (prev_delta + static_cast<uint64_t>(b) * dim) : nullptr;
    float pd_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float d = fr[i] - hp[i];
        sm_delta[i] = d;
        sm_proj[i] = d;
        if (pd != nullptr) {
            const float pv = pd[i];
            pd_ss += pv * pv;
        }
    }
    __syncthreads();

    auto project_sm_proj_out_qkeep = [&]() {
        if (q_keep_col64 != nullptr && rank_keep > 0u) {
            for (int gs = 0; gs < 2; ++gs) {
                for (uint32_t r = 0u; r < rank_keep; ++r) {
                    float acc = 0.0f;
                    for (uint32_t i = tid; i < dim; i += 128u) {
                        acc += __ldg(&q_keep_col64[static_cast<uint64_t>(i) * rank_keep + r]) * sm_proj[i];
                    }
                    const float coef = tree_reduce_128_sm86(acc, sm_warp4);
                    for (uint32_t i = tid; i < dim; i += 128u) {
                        sm_proj[i] -= coef * __ldg(&q_keep_col64[static_cast<uint64_t>(i) * rank_keep + r]);
                    }
                    __syncthreads();
                }
            }
        }
    };
    project_sm_proj_out_qkeep();

    float proj_ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float pv = sm_proj[i];
        sm_delta[i] = sm_delta[i] - pv; // sm_delta now holds exact d_keep component
        proj_ss += pv * pv;
    }
    const float n_proj = sqrtf(tree_reduce_128_sm86(proj_ss, sm_warp4));
    __syncthreads();
    const float n_pd = (pd != nullptr) ? sqrtf(tree_reduce_128_sm86(pd_ss, sm_warp4)) : 0.0f;
    float scale = eta_p;
    if (pd != nullptr && rho_guard > 0.0f && n_proj > 1.0e-12f) {
        const float max_step = rho_guard * n_pd;
        if ((scale * n_proj) > max_step) scale = max_step / n_proj;
    }

    if (u_8xd != nullptr && v_8xd != nullptr && inv64 != nullptr && alpha_cay != 0.0f) {
        for (uint32_t r = 0u; r < WOODBURY_RANK; ++r) {
            const float* vr = v_8xd + static_cast<uint64_t>(r) * dim;
            float acc = 0.0f;
            for (uint32_t i = tid; i < dim; i += 128u) acc += vr[i] * sm_proj[i];
            const float dot = tree_reduce_128_sm86(acc, sm_warp4);
            if (tid == 0u) sm_z[r] = dot;
            __syncthreads();
        }
        if (tid < WOODBURY_RANK) {
            float y = 0.0f;
#pragma unroll
            for (uint32_t c = 0u; c < WOODBURY_RANK; ++c) y += inv64[tid * WOODBURY_RANK + c] * sm_z[c];
            sm_y[tid] = y;
        }
        __syncthreads();
        for (uint32_t i = tid; i < dim; i += 128u) {
            float corr = 0.0f;
#pragma unroll
            for (uint32_t r = 0u; r < WOODBURY_RANK; ++r) corr += u_8xd[static_cast<uint64_t>(r) * dim + i] * sm_y[r];
            sm_proj[i] = scale * (sm_proj[i] - alpha_cay * corr);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 128u) sm_proj[i] = scale * sm_proj[i];
    }
    __syncthreads();

    // Ensure full perpendicular correction (even Woodbury term) stays strictly orthogonal to Q_keep!
    project_sm_proj_out_qkeep();

    float total_sc = 1.0f;
    if (pd != nullptr && rho_total_guard > 0.0f) {
        float st_ss = 0.0f;
        for (uint32_t i = tid; i < dim; i += 128u) {
            const float sv = d_keep_scale * sm_delta[i] + sm_proj[i];
            st_ss += sv * sv;
        }
        const float n_step = sqrtf(tree_reduce_128_sm86(st_ss, sm_warp4));
        __syncthreads();
        if (n_step > 1.0e-12f && n_step > (rho_total_guard * n_pd)) {
            total_sc = (rho_total_guard * n_pd) / n_step;
        }
    }
    for (uint32_t i = tid; i < dim; i += 128u) {
        ho[i] = hp[i] + total_sc * (d_keep_scale * sm_delta[i] + sm_proj[i]);
    }
}

// V2 LoopCD-Hidden pre-coda extrapolation: h' = h_R + omega * M_out(h_R - h_b) (0 extra coda FLOPs)
__global__ __launch_bounds__(128, 12)
void loopcd_hidden_extrap_f32_sm86(
    const float* __restrict__ h_prev,
    const float* h_cur,
    float* h_out,
    uint32_t dim,
    float omega,
    float outlier_rms_thresh
) {
    __shared__ float sm_warp4[4];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* hp = h_prev + static_cast<uint64_t>(b) * dim;
    const float* hc = h_cur  + static_cast<uint64_t>(b) * dim;
    float* ho       = h_out  + static_cast<uint64_t>(b) * dim;
    if (omega == 0.0f) {
        if (ho != hc) {
            for (uint32_t i = tid; i < dim; i += 128u) ho[i] = hc[i];
        }
        return;
    }
    float lim = 1.0e30f;
    if (outlier_rms_thresh > 0.0f) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < dim; i += 128u) {
            const float c = hc[i];
            ss += c * c;
        }
        const float rms = sqrtf(tree_reduce_128_sm86(ss, sm_warp4) / static_cast<float>(dim) + RMS_NORM_EPS);
        lim = outlier_rms_thresh * rms;
    }
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float c = hc[i];
        const float d = (fabsf(c) > lim) ? 0.0f : (c - hp[i]);
        ho[i] = c + omega * d;
    }
}

// V2 Outlier-guarded adaptive halting epilogue (outputs [rho_hat, step_ratio, cos_v, sr_clean])
__global__ __launch_bounds__(128, 10)
void p233c_outlier_safe_halt_sm86(
    const float* __restrict__ prev_exit,
    const float* __restrict__ cur_exit,
    const float* __restrict__ prev_delta,
    uint32_t dim,
    float outlier_rms_thresh,
    float* __restrict__ out_metrics4
) {
    __shared__ float sm_warp4[4];
    const uint32_t tid = threadIdx.x;
    float sc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float b = cur_exit[i];
        sc += b * b;
    }
    const float ss_cur = tree_reduce_128_sm86(sc, sm_warp4);
    __syncthreads();
    const float rms_cur = sqrtf(ss_cur / static_cast<float>(dim) + RMS_NORM_EPS);
    const float lim = (outlier_rms_thresh > 0.0f) ? (outlier_rms_thresh * rms_cur) : 1.0e30f;

    float sp = 0.0f, sd = 0.0f, dp = 0.0f, spd = 0.0f, sc_cln = 0.0f, sd_cln = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        const float a = prev_exit[i];
        const float b = cur_exit[i];
        const float diff = b - a;
        sp += a * a;
        sd += diff * diff;
        dp += a * b;
        if (fabsf(b) <= lim) {
            sc_cln += a * a;
            sd_cln += diff * diff;
        }
        if (prev_delta != nullptr) {
            const float pd = prev_delta[i];
            spd += pd * pd;
        }
    }
    const float n_prev = sqrtf(tree_reduce_128_sm86(sp, sm_warp4));
    __syncthreads();
    const float n_cur  = sqrtf(ss_cur);
    const float n_diff = sqrtf(tree_reduce_128_sm86(sd, sm_warp4));
    __syncthreads();
    const float dot_pc = tree_reduce_128_sm86(dp, sm_warp4);
    __syncthreads();
    const float n_pd   = (prev_delta != nullptr) ? sqrtf(tree_reduce_128_sm86(spd, sm_warp4)) : 0.0f;
    __syncthreads();
    const float n_pc_cln = sqrtf(tree_reduce_128_sm86(sc_cln, sm_warp4));
    __syncthreads();
    const float n_dc_cln = sqrtf(tree_reduce_128_sm86(sd_cln, sm_warp4));

    if (tid == 0u) {
        const float step_ratio = n_diff / (n_prev + 1.0e-6f);
        const float sr_clean   = n_dc_cln / (n_pc_cln + 1.0e-6f);
        const float cos_v = (n_prev > 0.0f && n_cur > 0.0f)
            ? fminf(1.0f, fmaxf(-1.0f, dot_pc / (n_prev * n_cur)))
            : ((n_prev == 0.0f && n_cur == 0.0f) ? 1.0f : 0.0f);
        const float rho_hat = (prev_delta != nullptr && n_pd > 1.0e-12f) ? (n_diff / n_pd) : 0.0f;
        out_metrics4[0] = rho_hat;
        out_metrics4[1] = step_ratio;
        out_metrics4[2] = cos_v;
        out_metrics4[3] = sr_clean;
    }
}

} // namespace silqing

#endif // SILQING_KERNELS_SM86_CU_INCLUDED
