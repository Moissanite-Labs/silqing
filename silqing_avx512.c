/*
 * Silqing 2.0: Bare-Metal C11 Intel i9-11900H AVX-512 Cold-Expert Kernel.
 *
 * Implements:
 *   - Exact A_16 Block-H4 3.125 bpw (50 B / 128 w: 48 B 3-bit bit-planed + 2 B FP16 scale)
 *     and 4.500 bpw (18 B / 32 w: 16 B uint4 nibbles + 2 B FP16 scale) unpack + GEMV
 *   - Vectorized [16, 11, 4] Extended Hamming SECDED syndrome verification & SEC repair / DED trap
 *   - 22-bit radix-128 3-limb (dpbusd22) activation quantizer matching CUDA sm_86 dp4a22 bit-for-bit
 *   - 0-ULP canonical 128-lane binary tree reduction matching CUDA tree_reduce_canonical128_sm86
 *   - Exact scalar FP64 & scalar C11 reference engines + SoftcappedSwiGLU(4.0, 25.0)
 *   - Deterministic row-partitioned pthread cold-expert pool (B < B* = 2 for L0..19, B < 3 for L20..23)
 *
 * Compile standalone test:
 *   gcc -O3 -march=native -mavx512f -mavx512bw -mavx512dq -std=c11 -Wall -Wextra -Werror -pthread \
 *       silqing_avx512.c -lm -o /tmp/s232_build/silqing_avx512_test
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SILQ_HIDDEN_SIZE    2304
#define SILQ_MOE_INTER      1152
#define SILQ_N_GRP32_MAX    (SILQ_HIDDEN_SIZE / 32)   /* 72 */
#define SILQ_N_GRP128_MAX   (SILQ_HIDDEN_SIZE / 128)  /* 18 */
#define SILQ_N_PHYS_CORES   8

typedef struct {
    int8_t  x_hi[SILQ_HIDDEN_SIZE];
    int8_t  x_md[SILQ_HIDDEN_SIZE];
    int8_t  x_lo[SILQ_HIDDEN_SIZE];
    float   x_sc[SILQ_N_GRP32_MAX];
    int32_t x_sumq[SILQ_N_GRP32_MAX];
    int     in_dim;
} SilqingActQ22;

typedef struct {
    uint32_t sec_repaired;
    uint32_t ded_trapped;
    int      safe_halt;
} SilqingSecdedStats;

static inline float silq_fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; --e; }
            mant &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t silq_f32_to_fp16(float value) {
    uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mant = bits & 0x007FFFFFu;
    const int32_t exp = (int32_t)((bits >> 23) & 0xFFu);
    if (exp == 255) {
        return (uint16_t)(sign | (mant != 0u ? (0x7E00u | (mant >> 13)) : 0x7C00u));
    }
    int32_t ne = exp - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t sh = (uint32_t)(14 - ne);
        uint32_t hm = mant >> sh;
        const uint32_t rem = mant & ((1u << sh) - 1u);
        const uint32_t mid = 1u << (sh - 1u);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return (uint16_t)(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x0400u) {
            hm = 0u;
            ++ne;
            if (ne >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)ne << 10) | hm);
}

static inline uint32_t silq_secded_syn_u16(uint16_t odd16) {
    const uint32_t x = (uint32_t)odd16;
    const uint32_t p0 = (uint32_t)__builtin_popcount(x & 0xFFFFu) & 1u;
    const uint32_t s0 = (uint32_t)__builtin_popcount(x & 0xAAAAu) & 1u;
    const uint32_t s1 = (uint32_t)__builtin_popcount(x & 0xCCCCu) & 1u;
    const uint32_t s2 = (uint32_t)__builtin_popcount(x & 0xF0F0u) & 1u;
    const uint32_t s3 = (uint32_t)__builtin_popcount(x & 0xFF00u) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

static inline uint32_t silq_secded_syn_w64(uint64_t w64) {
    const uint32_t w0 = (uint32_t)w64;
    const uint32_t w1 = (uint32_t)(w64 >> 32);
    const uint32_t px = (w0 ^ w1) & 0x11111111u;
    const uint32_t p0 = (uint32_t)__builtin_popcount(px) & 1u;
    const uint32_t s0 = (uint32_t)__builtin_popcount(px & 0x10101010u) & 1u;
    const uint32_t s1 = (uint32_t)__builtin_popcount(px & 0x11001100u) & 1u;
    const uint32_t s2 = (uint32_t)__builtin_popcount(px & 0x11110000u) & 1u;
    const uint32_t s3 = (uint32_t)__builtin_popcount(w1 & 0x11111111u) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

/* Canonical 128-lane binary tree reduction matching CUDA tree_reduce_128_sm86 to 0-ULP! */
float silqing_canonical_tree_reduce_128_c(const float* xs) {
    float warps[4];
    for (int w = 0; w < 4; ++w) {
        float lane[32];
        for (int i = 0; i < 32; ++i) lane[i] = xs[w * 32 + i];
        for (int stride = 1; stride <= 16; stride <<= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = lane[i] + lane[i ^ stride];
            for (int i = 0; i < 32; ++i) lane[i] = nxt[i];
        }
        warps[w] = lane[0];
    }
    return (warps[0] + warps[1]) + (warps[2] + warps[3]);
}

/* Exact H_4 + 22-bit radix-128 3-limb activation quantizer matching GPU warp_quant22_smem_write */
static inline void silq_quant_act22_h4_groups(const float* x, int g0, int g1, SilqingActQ22* out) {
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i c8192  = _mm512_set1_epi32(8192);
    const __m512i c64    = _mm512_set1_epi32(64);
    const __m512i s14    = _mm512_set1_epi32(16384);
    const __m512i s7     = _mm512_set1_epi32(128);
    for (int g = g0; g < g1; ++g) {
        const float* xg = x + g * 32;
        float h4x[32] __attribute__((aligned(64)));
        for (int b = 0; b < 32; b += 4) {
            const float v0 = xg[b + 0], v1 = xg[b + 1], v2 = xg[b + 2], v3 = xg[b + 3];
            const float s01 = v0 + v1, d01 = v0 - v1, s23 = v2 + v3, d23 = v2 - v3;
            h4x[b + 0] = 0.5f * (s01 + s23);
            h4x[b + 1] = 0.5f * (d01 + d23);
            h4x[b + 2] = 0.5f * (s01 - s23);
            h4x[b + 3] = 0.5f * (d01 - d23);
        }
        const __m512 vh0 = _mm512_load_ps(h4x + 0);
        const __m512 vh1 = _mm512_load_ps(h4x + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(vh0), _mm512_abs_ps(vh1)));
        const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);
        out->x_sc[g] = sc;
        const __m512 vsc = _mm512_set1_ps(sc);
        const __m512i qv0 = _mm512_cvt_roundps_epi32(_mm512_div_ps(vh0, vsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512i qv1 = _mm512_cvt_roundps_epi32(_mm512_div_ps(vh1, vsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        out->x_sumq[g] = _mm512_reduce_add_epi32(_mm512_add_epi32(qv0, qv1));

        for (int half = 0; half < 2; ++half) {
            const __m512i q = (half == 0) ? qv0 : qv1;
            const __mmask16 pos_q = _mm512_cmpge_epi32_mask(q, zero_i);
            const __m512i abs_q = _mm512_abs_epi32(q);
            const __m512i hi_m  = _mm512_srai_epi32(_mm512_add_epi32(abs_q, c8192), 14);
            const __m512i q_hi  = _mm512_mask_sub_epi32(hi_m, (__mmask16)(~pos_q), zero_i, hi_m);
            const __m512i r1    = _mm512_sub_epi32(q, _mm512_mullo_epi32(q_hi, s14));
            const __mmask16 pos_r = _mm512_cmpge_epi32_mask(r1, zero_i);
            const __m512i abs_r = _mm512_abs_epi32(r1);
            const __m512i md_m  = _mm512_srai_epi32(_mm512_add_epi32(abs_r, c64), 7);
            const __m512i q_md  = _mm512_mask_sub_epi32(md_m, (__mmask16)(~pos_r), zero_i, md_m);
            const __m512i q_lo  = _mm512_sub_epi32(r1, _mm512_mullo_epi32(q_md, s7));
            const int dst = g * 32 + half * 16;
            _mm_storeu_si128((__m128i*)(out->x_hi + dst), _mm512_cvtepi32_epi8(q_hi));
            _mm_storeu_si128((__m128i*)(out->x_md + dst), _mm512_cvtepi32_epi8(q_md));
            _mm_storeu_si128((__m128i*)(out->x_lo + dst), _mm512_cvtepi32_epi8(q_lo));
        }
    }
}

static inline void silqing_quant_act22_h4_c_groups(const float* x, int g0, int g1, SilqingActQ22* out) {
    for (int g = g0; g < g1; ++g) {
        float h4x[32];
        float amax = 0.0f;
        const float* xg = x + g * 32;
        for (int b = 0; b < 32; b += 4) {
            const float a0 = xg[b + 0], a1 = xg[b + 1], a2 = xg[b + 2], a3 = xg[b + 3];
            const float s01 = a0 + a1, d01 = a0 - a1, s23 = a2 + a3, d23 = a2 - a3;
            const float t0 = 0.5f * (s01 + s23);
            const float t1 = 0.5f * (d01 + d23);
            const float t2 = 0.5f * (s01 - s23);
            const float t3 = 0.5f * (d01 - d23);
            h4x[b + 0] = t0; h4x[b + 1] = t1; h4x[b + 2] = t2; h4x[b + 3] = t3;
            const float m0 = fabsf(t0), m1 = fabsf(t1), m2 = fabsf(t2), m3 = fabsf(t3);
            if (m0 > amax) amax = m0;
            if (m1 > amax) amax = m1;
            if (m2 > amax) amax = m2;
            if (m3 > amax) amax = m3;
        }
        const float sc = fmaxf(amax / 2064384.0f, 1.0e-12f);
        out->x_sc[g] = sc;
        int32_t qsum = 0;
        for (int k = 0; k < 32; ++k) {
            const int32_t q = (int32_t)lrintf(h4x[k] / sc);
            const int32_t q_hi = (q >= 0) ? ((q + 8192) >> 14) : -((-q + 8192) >> 14);
            const int32_t r1 = q - (q_hi * 16384);
            const int32_t q_md = (r1 >= 0) ? ((r1 + 64) >> 7) : -((-r1 + 64) >> 7);
            const int32_t q_lo = r1 - (q_md * 128);
            const int idx = g * 32 + k;
            out->x_hi[idx] = (int8_t)q_hi;
            out->x_md[idx] = (int8_t)q_md;
            out->x_lo[idx] = (int8_t)q_lo;
            qsum += q;
        }
        out->x_sumq[g] = qsum;
    }
}

void silqing_quant_act22_h4_c(const float* x, int in_dim, SilqingActQ22* out) {
    out->in_dim = in_dim;
    silqing_quant_act22_h4_c_groups(x, 0, in_dim >> 5, out);
}


static inline void silq_heal_p0_128(
    uint8_t p0[16],
    SilqingSecdedStats* stats
) {
    for (int b = 0; b < 8; ++b) {
        uint16_t w16 = 0u;
        memcpy(&w16, p0 + b * 2, sizeof(w16));
        const uint32_t syn = silq_secded_syn_u16(w16);
        if (syn != 0u) {
            if ((syn & 1u) != 0u) {
                const uint32_t pos = (syn >> 1) & 15u;
                w16 ^= (uint16_t)(1u << pos);
                memcpy(p0 + b * 2, &w16, sizeof(w16));
                if (stats) stats->sec_repaired += 1u;
            } else {
                if (stats) {
                    stats->ded_trapped += 1u;
                    stats->safe_halt = 1;
                }
            }
        }
    }
}

static inline void silq_heal_w64_pair(
    uint64_t w64[2],
    SilqingSecdedStats* stats
) {
    for (int b = 0; b < 2; ++b) {
        const uint32_t syn = silq_secded_syn_w64(w64[b]);
        if (syn != 0u) {
            if ((syn & 1u) != 0u) {
                const uint32_t pos = (syn >> 1) & 15u;
                w64[b] ^= (1ULL << (pos * 4u));
                if (stats) stats->sec_repaired += 1u;
            } else {
                if (stats) {
                    stats->ded_trapped += 1u;
                    stats->safe_halt = 1;
                }
            }
        }
    }
}

static inline int32_t silq_hsum_epi32_256(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline __m512i silq_dpbusd_u8_s8(__m512i acc, __m512i u_u8, __m512i x_s8) {
#ifdef __AVX512VNNI__
    return _mm512_dpbusd_epi32(acc, u_u8, x_s8);
#else
    const __m512i prod = _mm512_maddubs_epi16(u_u8, x_s8);
    return _mm512_add_epi32(acc, _mm512_madd_epi16(prod, _mm512_set1_epi16(1)));
#endif
}

/* Vectorized 8-block [16,11,4] SECDED check across 16 bytes of p0 (bit-0 plane of 128 weights) */
static inline uint32_t silq_check_p0_avx512(const uint8_t* p0_16) {
#if 0
    const __m128i raw16 = _mm_loadu_si128((const __m128i*)(const void*)p0_16);
    const __m128i one16 = _mm_set1_epi16(1);
    const __m128i c0 = _mm_popcnt_epi16(raw16);
    const __m128i c1 = _mm_popcnt_epi16(_mm_and_si128(raw16, _mm_set1_epi16((short)0xAAAA)));
    const __m128i c2 = _mm_popcnt_epi16(_mm_and_si128(raw16, _mm_set1_epi16((short)0xCCCC)));
    const __m128i c3 = _mm_popcnt_epi16(_mm_and_si128(raw16, _mm_set1_epi16((short)0xF0F0)));
    const __m128i c4 = _mm_popcnt_epi16(_mm_and_si128(raw16, _mm_set1_epi16((short)0xFF00)));
    const __m128i any = _mm_or_si128(_mm_or_si128(_mm_or_si128(c0, c1), _mm_or_si128(c2, c3)), c4);
    return (uint32_t)_mm_test_epi16_mask(any, one16);
#elif defined(__AVX512VPOPCNTDQ__)
    const __m128i raw16 = _mm_loadu_si128((const __m128i*)(const void*)p0_16);
    const __m512i blk8  = _mm512_cvtepu16_epi64(raw16);
    const __m512i one64 = _mm512_set1_epi64(1LL);
    const __m512i c0 = _mm512_and_si512(_mm512_popcnt_epi64(blk8), one64);
    const __m512i c1 = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(blk8, _mm512_set1_epi64(0xAAAAu))), one64);
    const __m512i c2 = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(blk8, _mm512_set1_epi64(0xCCCCu))), one64);
    const __m512i c3 = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(blk8, _mm512_set1_epi64(0xF0F0u))), one64);
    const __m512i c4 = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(blk8, _mm512_set1_epi64(0xFF00u))), one64);
    const __m512i any = _mm512_or_si512(_mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3)), c4);
    return (uint32_t)_mm512_test_epi64_mask(any, one64);
#else
    uint32_t m = 0u;
    for (int b = 0; b < 8; ++b) {
        uint16_t w16 = 0u;
        memcpy(&w16, p0_16 + b * 2, sizeof(w16));
        if (silq_secded_syn_u16(w16) != 0u) m |= (1u << b);
    }
    return m;
#endif
}

/* Carry-free [1..127] SWAR bytewise two's-complement negation across 8 lanes (selftest-contract helper) */
int silqing_swar127_in_domain_u64(uint64_t x) {
    return (((x & 0x8080808080808080ULL) == 0ULL) &&
            (((x - 0x0101010101010101ULL) & (~x) & 0x8080808080808080ULL) == 0ULL))
        ? 1
        : 0;
}

uint64_t silqing_swar127_negate_u64(uint64_t x) {
    if (!silqing_swar127_in_domain_u64(x)) return 0ULL;
    return (~x) + 0x0101010101010101ULL;
}

int silqing_swar127_negate_u64_checked(uint64_t x, uint64_t* out) {
    if (!out) return -1;
    if (!silqing_swar127_in_domain_u64(x)) {
        *out = 0ULL;
        return -1;
    }
    *out = (~x) + 0x0101010101010101ULL;
    return 0;
}

/* Vectorized 8-codeword [16,11,4] SECDED check across 8 uint64_t (4 groups of 32 weights = 4.5 bpw) */
static inline uint32_t silq_check_w64x8_avx512(__m512i raw) {
#ifdef __AVX512VPOPCNTDQ__
    const __m512i m_lsb = _mm512_set1_epi64((long long)0x1111111111111111ULL);
    const __m512i one64 = _mm512_set1_epi64(1LL);
    const __m512i lsb = _mm512_and_si512(raw, m_lsb);
    const __m512i c0  = _mm512_and_si512(_mm512_popcnt_epi64(lsb), one64);
    const __m512i c1  = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(lsb, _mm512_set1_epi64((long long)0x1010101010101010ULL))), one64);
    const __m512i c2  = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(lsb, _mm512_set1_epi64((long long)0x1100110011001100ULL))), one64);
    const __m512i c3  = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(lsb, _mm512_set1_epi64((long long)0x1111000011110000ULL))), one64);
    const __m512i c4  = _mm512_and_si512(_mm512_popcnt_epi64(_mm512_and_si512(lsb, _mm512_set1_epi64((long long)0x1111111100000000ULL))), one64);
    const __m512i any = _mm512_or_si512(_mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3)), c4);
    return (uint32_t)_mm512_test_epi64_mask(any, one64);
#else
    uint64_t tmp[8];
    _mm512_storeu_si512((void*)tmp, raw);
    uint32_t m = 0u;
    for (int i = 0; i < 8; ++i) {
        if (silq_secded_syn_w64(tmp[i]) != 0u) m |= (1u << i);
    }
    return m;
#endif
}

/* Fast single-cycle unpack/add 4-subgroup horizontal reduction (zero slow hadd!) -> 4 x int32 */
static inline __m128i silq_reduce4_dp_pair(
    __m512i dh0, __m512i dm0, __m512i dl0,
    __m512i dh1, __m512i dm1, __m512i dl1
) {
    const __m512i t0 = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(dh0, 14), _mm512_slli_epi32(dm0, 7)), dl0);
    const __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(dh1, 14), _mm512_slli_epi32(dm1, 7)), dl1);
    const __m256i a  = _mm512_castsi512_si256(t0);
    const __m256i b  = _mm512_extracti64x4_epi64(t0, 1);
    const __m256i c  = _mm512_castsi512_si256(t1);
    const __m256i d  = _mm512_extracti64x4_epi64(t1, 1);
    const __m256i ab4 = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    const __m256i cd4 = _mm256_add_epi32(_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    const __m128i ab128 = _mm_add_epi32(_mm256_castsi256_si128(ab4), _mm256_extracti128_si256(ab4, 1));
    const __m128i cd128 = _mm_add_epi32(_mm256_castsi256_si128(cd4), _mm256_extracti128_si256(cd4, 1));
    return _mm_add_epi32(_mm_unpacklo_epi64(ab128, cd128), _mm_unpackhi_epi64(ab128, cd128));
}

/* Exact 0-ULP AVX-512 canonical warp butterfly reduction matching silqing_canonical_tree_reduce_128_c (<= 96 groups) */
static inline float silq_tree_reduce_96_avx(const float* lanes128, int n_grp32) {
    const __m512 v0 = _mm512_loadu_ps(lanes128 + 0);
    const __m512 v1 = _mm512_loadu_ps(lanes128 + 16);
    __m512 a0 = _mm512_add_ps(v0, _mm512_permute_ps(v0, 0xB1));
    a0 = _mm512_add_ps(a0, _mm512_permute_ps(a0, 0x4E));
    a0 = _mm512_add_ps(a0, _mm512_shuffle_f32x4(a0, a0, 0xB1));
    a0 = _mm512_add_ps(a0, _mm512_shuffle_f32x4(a0, a0, 0x4E));
    __m512 a1 = _mm512_add_ps(v1, _mm512_permute_ps(v1, 0xB1));
    a1 = _mm512_add_ps(a1, _mm512_permute_ps(a1, 0x4E));
    a1 = _mm512_add_ps(a1, _mm512_shuffle_f32x4(a1, a1, 0xB1));
    a1 = _mm512_add_ps(a1, _mm512_shuffle_f32x4(a1, a1, 0x4E));
    const float w0 = _mm_cvtss_f32(_mm512_castps512_ps128(a0)) + _mm_cvtss_f32(_mm512_castps512_ps128(a1));

    float w1 = 0.0f;
    if (n_grp32 > 32) {
        const __m512 v2 = _mm512_loadu_ps(lanes128 + 32);
        const __m512 v3 = _mm512_loadu_ps(lanes128 + 48);
        __m512 b0 = _mm512_add_ps(v2, _mm512_permute_ps(v2, 0xB1));
        b0 = _mm512_add_ps(b0, _mm512_permute_ps(b0, 0x4E));
        b0 = _mm512_add_ps(b0, _mm512_shuffle_f32x4(b0, b0, 0xB1));
        b0 = _mm512_add_ps(b0, _mm512_shuffle_f32x4(b0, b0, 0x4E));
        __m512 b1 = _mm512_add_ps(v3, _mm512_permute_ps(v3, 0xB1));
        b1 = _mm512_add_ps(b1, _mm512_permute_ps(b1, 0x4E));
        b1 = _mm512_add_ps(b1, _mm512_shuffle_f32x4(b1, b1, 0xB1));
        b1 = _mm512_add_ps(b1, _mm512_shuffle_f32x4(b1, b1, 0x4E));
        w1 = _mm_cvtss_f32(_mm512_castps512_ps128(b0)) + _mm_cvtss_f32(_mm512_castps512_ps128(b1));
    }

    float w2 = 0.0f;
    if (n_grp32 > 64) {
        const __m256 v4 = _mm256_loadu_ps(lanes128 + 64);
        __m256 c0 = _mm256_add_ps(v4, _mm256_permute_ps(v4, 0xB1));
        c0 = _mm256_add_ps(c0, _mm256_permute_ps(c0, 0x4E));
        c0 = _mm256_add_ps(c0, _mm256_permute2f128_ps(c0, c0, 1));
        w2 = _mm_cvtss_f32(_mm256_castps256_ps128(c0)) + 0.0f;
    }
    return (w0 + w1) + (w2 + 0.0f);
}

/*
 * AVX-512 Cold-Expert 3.125 bpw g=128 (50 B/128w SoA) GEMV:
 *   - w_planes: [M, K/128, 48] uint8_t ([p0(16B), p1(16B), p2(16B)] per 128-w group)
 *   - w_sc_f16: [M, K/128] uint16_t FP16 scales
 *   - Exact 0-ULP match with scalar C11 dpbusd22 & canonical 128-lane binary tree!
 */
void silqing_avx512_gemv_3125bpw_rows(
    const SilqingActQ22* act,
    const uint8_t* w_planes,
    const uint16_t* w_sc_f16,
    float* y_out,
    int row_start,
    int row_end,
    SilqingSecdedStats* stats
) {
    const int n_grp128 = act->in_dim >> 7;
    const int n_grp32  = act->in_dim >> 5;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i one_b   = _mm512_set1_epi8(1);
    const __m512i two_b   = _mm512_set1_epi8(2);
    const __m512i four_b  = _mm512_set1_epi8(4);
    const size_t row_bytes = (size_t)n_grp128 * 48u;

    for (int r = row_start; r < row_end; ++r) {
        const uint8_t* rp  = w_planes + (size_t)r * row_bytes;
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp128;
        if (r + 2 < row_end) {
            const uint8_t* rp_nxt = w_planes + (size_t)(r + 2) * row_bytes;
            for (size_t off = 0; off < row_bytes; off += 64u) _mm_prefetch((const char*)(rp_nxt + off), _MM_HINT_T0);
        }
        float lanes128[128] __attribute__((aligned(64)));
        _mm512_store_ps(lanes128 + 0, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 16, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 32, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 48, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 64, _mm512_setzero_ps());

        for (int g = 0; g < n_grp128; ++g) {
            const uint8_t* gp = rp + (size_t)g * 48u;
            uint8_t p0_local[16];
            const uint8_t* p0_ptr = gp;
            const uint32_t syn_mask = silq_check_p0_avx512(gp);
            if (__builtin_expect(syn_mask != 0u, 0)) {
                memcpy(p0_local, gp, 16u);
                silq_heal_p0_128(p0_local, stats);
                p0_ptr = p0_local;
            }
            uint64_t p0_lo = 0ULL, p0_hi = 0ULL;
            uint64_t p1_lo = 0ULL, p1_hi = 0ULL;
            uint64_t p2_lo = 0ULL, p2_hi = 0ULL;
            memcpy(&p0_lo, p0_ptr + 0u, 8u);  memcpy(&p0_hi, p0_ptr + 8u, 8u);
            memcpy(&p1_lo, gp + 16u, 8u);     memcpy(&p1_hi, gp + 24u, 8u);
            memcpy(&p2_lo, gp + 32u, 8u);     memcpy(&p2_hi, gp + 40u, 8u);

            const __m512i u_lo = _mm512_ternarylogic_epi32(
                _mm512_maskz_mov_epi8((__mmask64)p0_lo, one_b),
                _mm512_maskz_mov_epi8((__mmask64)p1_lo, two_b),
                _mm512_maskz_mov_epi8((__mmask64)(~p2_lo), four_b), 0xFE);
            const __m512i u_hi = _mm512_ternarylogic_epi32(
                _mm512_maskz_mov_epi8((__mmask64)p0_hi, one_b),
                _mm512_maskz_mov_epi8((__mmask64)p1_hi, two_b),
                _mm512_maskz_mov_epi8((__mmask64)(~p2_hi), four_b), 0xFE);

            const int base32 = g * 4;
            const __m512i dh0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(act->x_hi + (base32 + 0) * 32)));
            const __m512i dm0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(act->x_md + (base32 + 0) * 32)));
            const __m512i dl0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(act->x_lo + (base32 + 0) * 32)));
            const __m512i dh1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(act->x_hi + (base32 + 2) * 32)));
            const __m512i dm1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(act->x_md + (base32 + 2) * 32)));
            const __m512i dl1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(act->x_lo + (base32 + 2) * 32)));

            const __m128i dp4  = silq_reduce4_dp_pair(dh0, dm0, dl0, dh1, dm1, dl1);
            const __m128i xsum = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(const void*)(act->x_sumq + base32)), 2);
            const __m128  totf = _mm_cvtepi32_ps(_mm_sub_epi32(dp4, xsum));
            const __m128  sc4  = _mm_mul_ps(_mm_set1_ps(silq_fp16_to_f32(rs[g])), _mm_loadu_ps(act->x_sc + base32));
            const __m128  cur4 = _mm_loadu_ps(lanes128 + base32);
            _mm_storeu_ps(lanes128 + base32, _mm_add_ps(cur4, _mm_mul_ps(totf, sc4)));
        }
        y_out[r] = silq_tree_reduce_96_avx(lanes128, n_grp32);
    }
}

/* Multi-token weight-shared 3.125 bpw AVX-512 GEMV (loads 3.11 MB weight ONCE across K <= 4 tokens, exact 0-ULP!) */
static void silqing_avx512_gemv_3125bpw_multi_rows(
    const SilqingActQ22* const acts[],
    int k_toks,
    const uint8_t* w_planes,
    const uint16_t* w_sc_f16,
    float* const y_outs[],
    int r0,
    int r1,
    SilqingSecdedStats* stats
) {
    const int n_grp128 = acts[0]->in_dim >> 7;
    const int n_grp32  = acts[0]->in_dim >> 5;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i one_b   = _mm512_set1_epi8(1);
    const __m512i two_b   = _mm512_set1_epi8(2);
    const __m512i four_b  = _mm512_set1_epi8(4);
    const size_t row_bytes = (size_t)n_grp128 * 48u;

    for (int r = r0; r < r1; ++r) {
        const uint8_t* rp  = w_planes + (size_t)r * row_bytes;
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp128;
        if (r + 2 < r1) {
            const uint8_t* rp_nxt = w_planes + (size_t)(r + 2) * row_bytes;
            for (size_t off = 0; off < row_bytes; off += 64u) _mm_prefetch((const char*)(rp_nxt + off), _MM_HINT_T0);
        }
        float lanes[4][128] __attribute__((aligned(64)));
        for (int t = 0; t < k_toks; ++t) {
            _mm512_store_ps(lanes[t] + 0, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 16, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 32, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 48, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 64, _mm512_setzero_ps());
        }
        for (int g = 0; g < n_grp128; ++g) {
            const uint8_t* gp = rp + (size_t)g * 48u;
            uint8_t p0_local[16];
            const uint8_t* p0_ptr = gp;
            if (__builtin_expect(silq_check_p0_avx512(gp) != 0u, 0)) {
                memcpy(p0_local, gp, 16u);
                silq_heal_p0_128(p0_local, stats);
                p0_ptr = p0_local;
            }
            uint64_t p0_lo = 0ULL, p0_hi = 0ULL, p1_lo = 0ULL, p1_hi = 0ULL, p2_lo = 0ULL, p2_hi = 0ULL;
            memcpy(&p0_lo, p0_ptr + 0u, 8u); memcpy(&p0_hi, p0_ptr + 8u, 8u);
            memcpy(&p1_lo, gp + 16u, 8u);    memcpy(&p1_hi, gp + 24u, 8u);
            memcpy(&p2_lo, gp + 32u, 8u);    memcpy(&p2_hi, gp + 40u, 8u);
            const __m512i u_lo = _mm512_ternarylogic_epi32(
                _mm512_maskz_mov_epi8((__mmask64)p0_lo, one_b),
                _mm512_maskz_mov_epi8((__mmask64)p1_lo, two_b),
                _mm512_maskz_mov_epi8((__mmask64)(~p2_lo), four_b), 0xFE);
            const __m512i u_hi = _mm512_ternarylogic_epi32(
                _mm512_maskz_mov_epi8((__mmask64)p0_hi, one_b),
                _mm512_maskz_mov_epi8((__mmask64)p1_hi, two_b),
                _mm512_maskz_mov_epi8((__mmask64)(~p2_hi), four_b), 0xFE);
            const __m128 wv = _mm_set1_ps(silq_fp16_to_f32(rs[g]));
            const int base32 = g * 4;
            for (int t = 0; t < k_toks; ++t) {
                const SilqingActQ22* a = acts[t];
                const __m512i dh0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(a->x_hi + (base32 + 0) * 32)));
                const __m512i dm0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(a->x_md + (base32 + 0) * 32)));
                const __m512i dl0 = silq_dpbusd_u8_s8(zero512, u_lo, _mm512_loadu_si512((const void*)(a->x_lo + (base32 + 0) * 32)));
                const __m512i dh1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(a->x_hi + (base32 + 2) * 32)));
                const __m512i dm1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(a->x_md + (base32 + 2) * 32)));
                const __m512i dl1 = silq_dpbusd_u8_s8(zero512, u_hi, _mm512_loadu_si512((const void*)(a->x_lo + (base32 + 2) * 32)));
                const __m128i dp4  = silq_reduce4_dp_pair(dh0, dm0, dl0, dh1, dm1, dl1);
                const __m128i xsum = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(const void*)(a->x_sumq + base32)), 2);
                const __m128  totf = _mm_cvtepi32_ps(_mm_sub_epi32(dp4, xsum));
                const __m128  sc4  = _mm_mul_ps(wv, _mm_loadu_ps(a->x_sc + base32));
                const __m128  cur4 = _mm_loadu_ps(lanes[t] + base32);
                _mm_storeu_ps(lanes[t] + base32, _mm_add_ps(cur4, _mm_mul_ps(totf, sc4)));
            }
        }
        for (int t = 0; t < k_toks; ++t) {
            y_outs[t][r] = silq_tree_reduce_96_avx(lanes[t], n_grp32);
        }
    }
}

/* Exact scalar C11 3.125 bpw g=128 reference matching AVX-512 to 0 ULPs */
void silqing_scalar_gemv_3125bpw_rows(
    const SilqingActQ22* act,
    const uint8_t* w_planes,
    const uint16_t* w_sc_f16,
    float* y_out,
    int row_start,
    int row_end,
    SilqingSecdedStats* stats
) {
    const int n_grp128 = act->in_dim >> 7;
    for (int r = row_start; r < row_end; ++r) {
        const uint8_t* rp  = w_planes + (size_t)r * (size_t)n_grp128 * 48u;
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp128;
        float lanes128[128];
        memset(lanes128, 0, sizeof(lanes128));

        for (int g = 0; g < n_grp128; ++g) {
            const uint8_t* gp = rp + (size_t)g * 48u;
            uint8_t p0[16], p1[16], p2[16];
            memcpy(p0, gp + 0u, 16u);
            memcpy(p1, gp + 16u, 16u);
            memcpy(p2, gp + 32u, 16u);
            silq_heal_p0_128(p0, stats);
            const float wsc = silq_fp16_to_f32(rs[g]);
            const int base32 = g * 4;
            for (int s = 0; s < 4; ++s) {
                const int sg = base32 + s;
                int32_t ih = 0, im = 0, il = 0;
                for (int k = 0; k < 32; ++k) {
                    const int i = s * 32 + k;
                    const int bi = i >> 3;
                    const int bt = i & 7;
                    const int b0 = (p0[bi] >> bt) & 1;
                    const int b1 = (p1[bi] >> bt) & 1;
                    const int b2 = ((p2[bi] >> bt) & 1) ^ 1;
                    const int32_t u = b0 | (b1 << 1) | (b2 << 2);
                    const int idx = sg * 32 + k;
                    ih += u * (int32_t)act->x_hi[idx];
                    im += u * (int32_t)act->x_md[idx];
                    il += u * (int32_t)act->x_lo[idx];
                }
                const int64_t tot = ((int64_t)ih * 16384LL) + ((int64_t)im * 128LL) + (int64_t)il - 4LL * (int64_t)act->x_sumq[sg];
                lanes128[sg & 127] += (float)tot * (wsc * act->x_sc[sg]);
            }
        }
        y_out[r] = silqing_canonical_tree_reduce_128_c(lanes128);
    }
}

/*
 * AVX-512 Cold-Expert 4.500 bpw g=32 (18 B/32w: L20..23) GEMV:
 *   - w_u64: [M, K/16] uint64_t (2 codewords per 32-w group, matching sm_86 uint4 layout)
 *   - w_sc_f16: [M, K/32] uint16_t FP16 scales
 */
void silqing_avx512_gemv_45bpw_rows(
    const SilqingActQ22* act,
    const uint64_t* w_u64,
    const uint16_t* w_sc_f16,
    float* y_out,
    int row_start,
    int row_end,
    SilqingSecdedStats* stats
) {
    const int n_grp32 = act->in_dim >> 5;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i mask0f  = _mm512_set1_epi8(0x0F);
    const __m512i bias88  = _mm512_set1_epi8((char)0x88);
    const __m512i perm01  = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
    const __m512i perm23  = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
    const size_t row_bytes = (size_t)n_grp32 * 16u;

    for (int r = row_start; r < row_end; ++r) {
        const uint64_t* rw = w_u64 + (size_t)r * (size_t)(n_grp32 * 2);
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp32;
        if (r + 2 < row_end) {
            const uint8_t* rp_nxt = (const uint8_t*)(w_u64 + (size_t)(r + 2) * (size_t)(n_grp32 * 2));
            for (size_t off = 0; off < row_bytes; off += 64u) _mm_prefetch((const char*)(rp_nxt + off), _MM_HINT_T0);
        }
        float lanes128[128] __attribute__((aligned(64)));
        _mm512_store_ps(lanes128 + 0, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 16, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 32, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 48, _mm512_setzero_ps());
        _mm512_store_ps(lanes128 + 64, _mm512_setzero_ps());

        int g = 0;
        for (; g + 3 < n_grp32; g += 4) {
            __m512i raw = _mm512_loadu_si512((const void*)(rw + 2 * g));
            const uint32_t syn_mask = silq_check_w64x8_avx512(raw);
            if (__builtin_expect(syn_mask != 0u, 0)) {
                uint64_t fixed[8];
                memcpy(fixed, rw + 2 * g, sizeof(fixed));
                for (int b = 0; b < 4; ++b) silq_heal_w64_pair(&fixed[2 * b], stats);
                raw = _mm512_loadu_si512((const void*)fixed);
            }
            const __m512i biased = _mm512_xor_si512(raw, bias88);
            const __m512i lo_nib = _mm512_and_si512(biased, mask0f);
            const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(biased, 4), mask0f);
            const __m512i zip_lo = _mm512_unpacklo_epi8(lo_nib, hi_nib);
            const __m512i zip_hi = _mm512_unpackhi_epi8(lo_nib, hi_nib);
            const __m512i u01 = _mm512_permutex2var_epi32(zip_lo, perm01, zip_hi);
            const __m512i u23 = _mm512_permutex2var_epi32(zip_lo, perm23, zip_hi);

            const __m512i dh01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(act->x_hi + g * 32)));
            const __m512i dm01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(act->x_md + g * 32)));
            const __m512i dl01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(act->x_lo + g * 32)));
            const __m512i dh23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(act->x_hi + (g + 2) * 32)));
            const __m512i dm23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(act->x_md + (g + 2) * 32)));
            const __m512i dl23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(act->x_lo + (g + 2) * 32)));

            const __m128i dp4  = silq_reduce4_dp_pair(dh01, dm01, dl01, dh23, dm23, dl23);
            const __m128i xsum = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(const void*)(act->x_sumq + g)), 3);
            const __m128  totf = _mm_cvtepi32_ps(_mm_sub_epi32(dp4, xsum));
            const __m128  wsc4 = _mm_set_ps(
                silq_fp16_to_f32(rs[g + 3]), silq_fp16_to_f32(rs[g + 2]),
                silq_fp16_to_f32(rs[g + 1]), silq_fp16_to_f32(rs[g + 0]));
            const __m128  sc4  = _mm_mul_ps(wsc4, _mm_loadu_ps(act->x_sc + g));
            const __m128  cur4 = _mm_loadu_ps(lanes128 + g);
            _mm_storeu_ps(lanes128 + g, _mm_add_ps(cur4, _mm_mul_ps(totf, sc4)));
        }
        for (; g < n_grp32; ++g) {
            uint64_t pair[2] = { rw[2 * g], rw[2 * g + 1] };
            silq_heal_w64_pair(pair, stats);
            const uint64_t u0 = pair[0] ^ 0x8888888888888888ULL;
            const uint64_t u1 = pair[1] ^ 0x8888888888888888ULL;
            int32_t ih = 0, im = 0, il = 0;
            for (int j = 0; j < 16; ++j) {
                const int32_t n0 = (int32_t)((u0 >> (j * 4)) & 0xFULL);
                const int32_t n1 = (int32_t)((u1 >> (j * 4)) & 0xFULL);
                const int i0 = g * 32 + j, i1 = g * 32 + 16 + j;
                ih += n0 * (int32_t)act->x_hi[i0] + n1 * (int32_t)act->x_hi[i1];
                im += n0 * (int32_t)act->x_md[i0] + n1 * (int32_t)act->x_md[i1];
                il += n0 * (int32_t)act->x_lo[i0] + n1 * (int32_t)act->x_lo[i1];
            }
            const int64_t tot = ((int64_t)ih * 16384LL) + ((int64_t)im * 128LL) + (int64_t)il - 8LL * (int64_t)act->x_sumq[g];
            lanes128[g & 127] += (float)tot * (silq_fp16_to_f32(rs[g]) * act->x_sc[g]);
        }
        y_out[r] = silq_tree_reduce_96_avx(lanes128, n_grp32);
    }
}

/* Multi-token weight-shared 4.5 bpw AVX-512 GEMV (loads 4.48 MB weight ONCE across K <= 4 tokens, exact 0-ULP!) */
static void silqing_avx512_gemv_45bpw_multi_rows(
    const SilqingActQ22* const acts[],
    int k_toks,
    const uint64_t* w_u64,
    const uint16_t* w_sc_f16,
    float* const y_outs[],
    int r0,
    int r1,
    SilqingSecdedStats* stats
) {
    const int n_grp32 = acts[0]->in_dim >> 5;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i mask0f  = _mm512_set1_epi8(0x0F);
    const __m512i bias88  = _mm512_set1_epi8((char)0x88);
    const __m512i perm01  = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
    const __m512i perm23  = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
    const size_t row_bytes = (size_t)n_grp32 * 16u;

    for (int r = r0; r < r1; ++r) {
        const uint64_t* rw = w_u64 + (size_t)r * (size_t)(n_grp32 * 2);
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp32;
        if (r + 2 < r1) {
            const uint8_t* rp_nxt = (const uint8_t*)(w_u64 + (size_t)(r + 2) * (size_t)(n_grp32 * 2));
            for (size_t off = 0; off < row_bytes; off += 64u) _mm_prefetch((const char*)(rp_nxt + off), _MM_HINT_T0);
        }
        float lanes[4][128] __attribute__((aligned(64)));
        for (int t = 0; t < k_toks; ++t) {
            _mm512_store_ps(lanes[t] + 0, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 16, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 32, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 48, _mm512_setzero_ps());
            _mm512_store_ps(lanes[t] + 64, _mm512_setzero_ps());
        }
        int g = 0;
        for (; g + 3 < n_grp32; g += 4) {
            __m512i raw = _mm512_loadu_si512((const void*)(rw + 2 * g));
            if (__builtin_expect(silq_check_w64x8_avx512(raw) != 0u, 0)) {
                uint64_t fixed[8];
                memcpy(fixed, rw + 2 * g, sizeof(fixed));
                for (int b = 0; b < 4; ++b) silq_heal_w64_pair(&fixed[2 * b], stats);
                raw = _mm512_loadu_si512((const void*)fixed);
            }
            const __m512i biased = _mm512_xor_si512(raw, bias88);
            const __m512i lo_nib = _mm512_and_si512(biased, mask0f);
            const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(biased, 4), mask0f);
            const __m512i zip_lo = _mm512_unpacklo_epi8(lo_nib, hi_nib);
            const __m512i zip_hi = _mm512_unpackhi_epi8(lo_nib, hi_nib);
            const __m512i u01 = _mm512_permutex2var_epi32(zip_lo, perm01, zip_hi);
            const __m512i u23 = _mm512_permutex2var_epi32(zip_lo, perm23, zip_hi);
            const __m128 wsc4 = _mm_set_ps(
                silq_fp16_to_f32(rs[g + 3]), silq_fp16_to_f32(rs[g + 2]),
                silq_fp16_to_f32(rs[g + 1]), silq_fp16_to_f32(rs[g + 0]));
            for (int t = 0; t < k_toks; ++t) {
                const SilqingActQ22* a = acts[t];
                const __m512i dh01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(a->x_hi + g * 32)));
                const __m512i dm01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(a->x_md + g * 32)));
                const __m512i dl01 = silq_dpbusd_u8_s8(zero512, u01, _mm512_loadu_si512((const void*)(a->x_lo + g * 32)));
                const __m512i dh23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(a->x_hi + (g + 2) * 32)));
                const __m512i dm23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(a->x_md + (g + 2) * 32)));
                const __m512i dl23 = silq_dpbusd_u8_s8(zero512, u23, _mm512_loadu_si512((const void*)(a->x_lo + (g + 2) * 32)));
                const __m128i dp4  = silq_reduce4_dp_pair(dh01, dm01, dl01, dh23, dm23, dl23);
                const __m128i xsum = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(const void*)(a->x_sumq + g)), 3);
                const __m128  totf = _mm_cvtepi32_ps(_mm_sub_epi32(dp4, xsum));
                const __m128  sc4  = _mm_mul_ps(wsc4, _mm_loadu_ps(a->x_sc + g));
                const __m128  cur4 = _mm_loadu_ps(lanes[t] + g);
                _mm_storeu_ps(lanes[t] + g, _mm_add_ps(cur4, _mm_mul_ps(totf, sc4)));
            }
        }
        for (int t = 0; t < k_toks; ++t) {
            y_outs[t][r] = silq_tree_reduce_96_avx(lanes[t], n_grp32);
        }
    }
}

/* Exact scalar C11 4.5 bpw g=32 reference matching AVX-512 to 0 ULPs */
void silqing_scalar_gemv_45bpw_rows(
    const SilqingActQ22* act,
    const uint64_t* w_u64,
    const uint16_t* w_sc_f16,
    float* y_out,
    int row_start,
    int row_end,
    SilqingSecdedStats* stats
) {
    const int n_grp32 = act->in_dim >> 5;
    for (int r = row_start; r < row_end; ++r) {
        const uint64_t* rw = w_u64 + (size_t)r * (size_t)(n_grp32 * 2);
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp32;
        float lanes128[128];
        memset(lanes128, 0, sizeof(lanes128));
        for (int g = 0; g < n_grp32; ++g) {
            uint64_t pair[2] = { rw[2 * g], rw[2 * g + 1] };
            silq_heal_w64_pair(pair, stats);
            const uint64_t u0 = pair[0] ^ 0x8888888888888888ULL;
            const uint64_t u1 = pair[1] ^ 0x8888888888888888ULL;
            int32_t ih = 0, im = 0, il = 0;
            for (int j = 0; j < 16; ++j) {
                const int32_t n0 = (int32_t)((u0 >> (j * 4)) & 0xFULL);
                const int32_t n1 = (int32_t)((u1 >> (j * 4)) & 0xFULL);
                const int i0 = g * 32 + j, i1 = g * 32 + 16 + j;
                ih += n0 * (int32_t)act->x_hi[i0] + n1 * (int32_t)act->x_hi[i1];
                im += n0 * (int32_t)act->x_md[i0] + n1 * (int32_t)act->x_md[i1];
                il += n0 * (int32_t)act->x_lo[i0] + n1 * (int32_t)act->x_lo[i1];
            }
            const int64_t tot = ((int64_t)ih * 16384LL) + ((int64_t)im * 128LL) + (int64_t)il - 8LL * (int64_t)act->x_sumq[g];
            lanes128[g & 127] += (float)tot * (silq_fp16_to_f32(rs[g]) * act->x_sc[g]);
        }
        y_out[r] = silqing_canonical_tree_reduce_128_c(lanes128);
    }
}

/* Exact FP64 unpacked W_q @ x reference (direct A_16 + H_4 inversion in double precision) */
void silqing_fp64_ref_gemv_3125bpw(
    const float* x_in,
    const uint8_t* w_planes,
    const uint16_t* w_sc_f16,
    double* y_fp64_out,
    int out_dim,
    int in_dim
) {
    const int n_grp128 = in_dim >> 7;
    for (int r = 0; r < out_dim; ++r) {
        const uint8_t* rp  = w_planes + (size_t)r * (size_t)n_grp128 * 48u;
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp128;
        double acc = 0.0;
        for (int g = 0; g < n_grp128; ++g) {
            const uint8_t* gp = rp + (size_t)g * 48u;
            const double wsc = (double)silq_fp16_to_f32(rs[g]);
            for (int q = 0; q < 32; ++q) {
                double y4[4];
                for (int t = 0; t < 4; ++t) {
                    const int i = q * 4 + t;
                    const int bi = i >> 3;
                    const int bt = i & 7;
                    const int b0 = (gp[0u + bi] >> bt) & 1;
                    const int b1 = (gp[16u + bi] >> bt) & 1;
                    const int b2 = (gp[32u + bi] >> bt) & 1;
                    const int yi = (b2 ? -4 : 0) + (b1 << 1) + b0;
                    y4[t] = (double)yi * wsc;
                }
                const double s01 = y4[0] + y4[1], d01 = y4[0] - y4[1];
                const double s23 = y4[2] + y4[3], d23 = y4[2] - y4[3];
                const double w0 = 0.5 * (s01 + s23);
                const double w1 = 0.5 * (d01 + d23);
                const double w2 = 0.5 * (s01 - s23);
                const double w3 = 0.5 * (d01 - d23);
                const float* xq = x_in + g * 128 + q * 4;
                acc += w0 * (double)xq[0] + w1 * (double)xq[1] + w2 * (double)xq[2] + w3 * (double)xq[3];
            }
        }
        y_fp64_out[r] = acc;
    }
}

void silqing_fp64_ref_gemv_45bpw(
    const float* x_in,
    const uint64_t* w_u64,
    const uint16_t* w_sc_f16,
    double* y_fp64_out,
    int out_dim,
    int in_dim
) {
    const int n_grp32 = in_dim >> 5;
    for (int r = 0; r < out_dim; ++r) {
        const uint64_t* rw = w_u64 + (size_t)r * (size_t)(n_grp32 * 2);
        const uint16_t* rs = w_sc_f16 + (size_t)r * (size_t)n_grp32;
        double acc = 0.0;
        for (int g = 0; g < n_grp32; ++g) {
            const double wsc = (double)silq_fp16_to_f32(rs[g]);
            for (int half = 0; half < 2; ++half) {
                const uint64_t w64 = rw[2 * g + half];
                for (int q = 0; q < 4; ++q) {
                    double y4[4];
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t nib = (uint32_t)((w64 >> ((q * 4 + t) * 4)) & 0xFULL);
                        const int32_t sv = (nib >= 8u) ? ((int32_t)nib - 16) : (int32_t)nib;
                        y4[t] = (double)sv * wsc;
                    }
                    const double s01 = y4[0] + y4[1], d01 = y4[0] - y4[1];
                    const double s23 = y4[2] + y4[3], d23 = y4[2] - y4[3];
                    const float* xq = x_in + g * 32 + half * 16 + q * 4;
                    acc += 0.5 * (s01 + s23) * (double)xq[0] +
                           0.5 * (d01 + d23) * (double)xq[1] +
                           0.5 * (s01 - s23) * (double)xq[2] +
                           0.5 * (d01 - d23) * (double)xq[3];
                }
            }
        }
        y_fp64_out[r] = acc;
    }
}

/* Multi-threaded AVX-512 cold-expert MoE FFN execution (w13 -> SoftcappedSwiGLU(4,25) -> w2) */
typedef struct {
    const SilqingActQ22* act;
    const void*   w_ptr;
    const uint16_t* w_sc;
    float*        y_out;
    int           out_dim;
    int           is_45bpw;
    int           tid;
    int           n_threads;
    SilqingSecdedStats stats;
} SilqMtJob;

static void* silq_mt_worker(void* arg) {
    SilqMtJob* j = (SilqMtJob*)arg;
    const int per = (j->out_dim + j->n_threads - 1) / j->n_threads;
    const int r0 = j->tid * per;
    int r1 = r0 + per;
    if (r0 >= j->out_dim) return NULL;
    if (r1 > j->out_dim) r1 = j->out_dim;
    if (j->is_45bpw) {
        silqing_avx512_gemv_45bpw_rows(j->act, (const uint64_t*)j->w_ptr, j->w_sc, j->y_out, r0, r1, &j->stats);
    } else {
        silqing_avx512_gemv_3125bpw_rows(j->act, (const uint8_t*)j->w_ptr, j->w_sc, j->y_out, r0, r1, &j->stats);
    }
    return NULL;
}

/* Persistent 8-thread deterministic pool (0 pthread_create/join overhead per cold expert) */
typedef struct {
    SilqMtJob jobs[SILQ_N_PHYS_CORES];
    int n_threads;
    int active;
    uint64_t gen;
    int done_cnt;
    int initialized;
    int shutdown;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t workers[SILQ_N_PHYS_CORES - 1];
    int worker_created[SILQ_N_PHYS_CORES - 1];
} SilqThreadPool;

static SilqThreadPool g_silq_pool = {
    .n_threads = 1,
    .active = 0,
    .gen = 0ULL,
    .done_cnt = 0,
    .initialized = 0,
    .shutdown = 0,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static void* silq_pool_worker_loop(void* arg) {
    const int tid = (int)(intptr_t)arg;
    uint64_t seen_gen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_silq_pool.mu);
        while (g_silq_pool.gen == seen_gen && !g_silq_pool.shutdown) {
            pthread_cond_wait(&g_silq_pool.cv_work, &g_silq_pool.mu);
        }
        if (g_silq_pool.shutdown) {
            pthread_mutex_unlock(&g_silq_pool.mu);
            break;
        }
        seen_gen = g_silq_pool.gen;
        const int n_t = g_silq_pool.n_threads;
        pthread_mutex_unlock(&g_silq_pool.mu);

        if (tid < n_t) {
            silq_mt_worker(&g_silq_pool.jobs[tid]);
            pthread_mutex_lock(&g_silq_pool.mu);
            g_silq_pool.done_cnt += 1;
            if (g_silq_pool.done_cnt >= n_t - 1) {
                pthread_cond_signal(&g_silq_pool.cv_done);
            }
            pthread_mutex_unlock(&g_silq_pool.mu);
        }
    }
    return NULL;
}

static void silq_pool_ensure_init(void) {
    pthread_mutex_lock(&g_silq_pool.mu);
    if (!g_silq_pool.initialized) {
        g_silq_pool.shutdown = 0;
        for (int t = 1; t < SILQ_N_PHYS_CORES; ++t) {
            g_silq_pool.worker_created[t - 1] = 0;
            pthread_t th = (pthread_t)0;
            if (pthread_create(&th, NULL, silq_pool_worker_loop, (void*)(intptr_t)t) == 0) {
                g_silq_pool.workers[t - 1] = th;
                g_silq_pool.worker_created[t - 1] = 1;
            }
        }
        g_silq_pool.initialized = 1;
    }
    pthread_mutex_unlock(&g_silq_pool.mu);
}

static void silq_legacy_pool_shutdown(void) {
    pthread_t to_join[SILQ_N_PHYS_CORES - 1];
    int join_mask[SILQ_N_PHYS_CORES - 1];
    pthread_mutex_lock(&g_silq_pool.mu);
    if (!g_silq_pool.initialized) {
        pthread_mutex_unlock(&g_silq_pool.mu);
        return;
    }
    g_silq_pool.shutdown = 1;
    for (int t = 1; t < SILQ_N_PHYS_CORES; ++t) {
        to_join[t - 1] = g_silq_pool.workers[t - 1];
        join_mask[t - 1] = g_silq_pool.worker_created[t - 1];
        g_silq_pool.worker_created[t - 1] = 0;
    }
    pthread_cond_broadcast(&g_silq_pool.cv_work);
    pthread_mutex_unlock(&g_silq_pool.mu);
    for (int t = 1; t < SILQ_N_PHYS_CORES; ++t) {
        if (join_mask[t - 1]) {
            pthread_join(to_join[t - 1], NULL);
        }
    }
    pthread_mutex_lock(&g_silq_pool.mu);
    g_silq_pool.initialized = 0;
    g_silq_pool.shutdown = 0;
    pthread_mutex_unlock(&g_silq_pool.mu);
}

static void silq_dispatch_gemv(
    const SilqingActQ22* act,
    const void* w_ptr,
    const uint16_t* w_sc,
    float* y_out,
    int out_dim,
    int is_45bpw,
    int n_threads,
    SilqingSecdedStats* tot
) {
    if (n_threads <= 1) {
        SilqingSecdedStats st = {0u, 0u, 0};
        if (is_45bpw) {
            silqing_avx512_gemv_45bpw_rows(act, (const uint64_t*)w_ptr, w_sc, y_out, 0, out_dim, &st);
        } else {
            silqing_avx512_gemv_3125bpw_rows(act, (const uint8_t*)w_ptr, w_sc, y_out, 0, out_dim, &st);
        }
        tot->sec_repaired += st.sec_repaired;
        tot->ded_trapped += st.ded_trapped;
        if (st.safe_halt) tot->safe_halt = 1;
        return;
    }
    silq_pool_ensure_init();
    pthread_mutex_lock(&g_silq_pool.mu);
    for (int t = 0; t < n_threads; ++t) {
        g_silq_pool.jobs[t].act = act;
        g_silq_pool.jobs[t].w_ptr = w_ptr;
        g_silq_pool.jobs[t].w_sc = w_sc;
        g_silq_pool.jobs[t].y_out = y_out;
        g_silq_pool.jobs[t].out_dim = out_dim;
        g_silq_pool.jobs[t].is_45bpw = is_45bpw;
        g_silq_pool.jobs[t].tid = t;
        g_silq_pool.jobs[t].n_threads = n_threads;
        g_silq_pool.jobs[t].stats.sec_repaired = 0u;
        g_silq_pool.jobs[t].stats.ded_trapped = 0u;
        g_silq_pool.jobs[t].stats.safe_halt = 0;
    }
    g_silq_pool.n_threads = n_threads;
    g_silq_pool.done_cnt = 0;
    g_silq_pool.gen += 1ULL;
    pthread_cond_broadcast(&g_silq_pool.cv_work);
    pthread_mutex_unlock(&g_silq_pool.mu);

    silq_mt_worker(&g_silq_pool.jobs[0]);

    pthread_mutex_lock(&g_silq_pool.mu);
    while (g_silq_pool.done_cnt < n_threads - 1) {
        pthread_cond_wait(&g_silq_pool.cv_done, &g_silq_pool.mu);
    }
    for (int t = 0; t < n_threads; ++t) {
        tot->sec_repaired += g_silq_pool.jobs[t].stats.sec_repaired;
        tot->ded_trapped += g_silq_pool.jobs[t].stats.ded_trapped;
        if (g_silq_pool.jobs[t].stats.safe_halt) tot->safe_halt = 1;
    }
    pthread_mutex_unlock(&g_silq_pool.mu);
}

int silqing_avx512_run_cold_expert_ffn(
    const float* x_in,
    const void* w13_ptr,
    const uint16_t* w13_sc,
    const void* w2_ptr,
    const uint16_t* w2_sc,
    float* y_out,
    int is_45bpw,
    int n_threads,
    SilqingSecdedStats* out_stats
) {
    SilqingSecdedStats tot = {0u, 0u, 0};
    if (!x_in || !w13_ptr || !w13_sc || !w2_ptr || !w2_sc || !y_out) {
        tot.safe_halt = 1;
        if (out_stats) *out_stats = tot;
        if (y_out) memset(y_out, 0, sizeof(float) * (size_t)SILQ_HIDDEN_SIZE);
        return -1;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > SILQ_N_PHYS_CORES) n_threads = SILQ_N_PHYS_CORES;

    SilqingActQ22 act1;
    silqing_quant_act22_h4_c(x_in, SILQ_HIDDEN_SIZE, &act1);

    float gu_buf[2 * SILQ_MOE_INTER];
    float mid_buf[SILQ_MOE_INTER];
    silq_dispatch_gemv(&act1, w13_ptr, w13_sc, gu_buf, 2 * SILQ_MOE_INTER, is_45bpw, n_threads, &tot);
    if (tot.safe_halt != 0) {
        memset(y_out, 0, sizeof(float) * (size_t)SILQ_HIDDEN_SIZE);
        if (out_stats) *out_stats = tot;
        return -1;
    }

    for (int i = 0; i < SILQ_MOE_INTER; ++i) {
        const float g = gu_buf[i];
        const float u = gu_buf[SILQ_MOE_INTER + i];
        const float sg = 4.0f * tanhf(g * 0.25f);
        const float sig = 1.0f / (1.0f + expf(-g));
        const float su = 25.0f * tanhf(u * 0.04f);
        mid_buf[i] = sg * sig * su;
    }

    SilqingActQ22 act2;
    silqing_quant_act22_h4_c(mid_buf, SILQ_MOE_INTER, &act2);
    silq_dispatch_gemv(&act2, w2_ptr, w2_sc, y_out, SILQ_HIDDEN_SIZE, is_45bpw, n_threads, &tot);
    if (out_stats) *out_stats = tot;
    if (tot.safe_halt != 0) {
        memset(y_out, 0, sizeof(float) * (size_t)SILQ_HIDDEN_SIZE);
        return -1;
    }
    return 0;
}

/* Stage-2 persistent lock-free hybrid spin/condvar 8-core AVX-512 cold batch pool */
typedef struct {
    const void*     w13_ptr;
    const uint16_t* w13_sc;
    const void*     w2_ptr;
    const uint16_t* w2_sc;
    float           weight;
    int32_t         tok_idx;
    int32_t         is_45bpw;
} SilqingColdJob;

#define SILQ_POOL_WORKERS      7
#define SILQ_POOL_THREADS      8
#define SILQ_MAX_BATCH_TOKENS  16
#define SILQ_MAX_COLD_JOBS     128
#define SILQ_SPIN_ITERS        600000

typedef struct {
    int             inited;
    int             shutdown;
    pthread_t       threads[SILQ_POOL_WORKERS];
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    uint64_t        epoch;
    uint32_t        done_cnt;
    int             any_asleep;

    int             mode;      /* 1 = w13 slice, 3 = w2+accum slice, 4 = multi-tok full-exp steal, 5 = quant tok, 6 = accum */
    const SilqingColdJob* jobs;
    int             n_jobs;
    int             n_groups;
    int             grp_start[SILQ_MAX_COLD_JOBS];
    int             grp_cnt[SILQ_MAX_COLD_JOBS];
    int             grp_row_start;
    uint32_t        bar_cnt[2];
    uint32_t        bar_phase;
    int             cur_job;
    int             next_job_atomic;
    const float*    x_batch;
    int             n_tokens;
    const int*      active_toks;
    int             n_active_toks;
    float*          y_accum_batch;
    int             skip_tok_quant;

    SilqingActQ22*  tok_acts;  /* [SILQ_MAX_BATCH_TOKENS] */
    float*          gu_split;  /* [SILQ_MOE_INTER * 2] for mode 1 */
    float*          mid_split; /* [SILQ_MOE_INTER] for mode 2 */
    SilqingActQ22*  act2_split;
    float*          y_jobs;    /* [SILQ_MAX_COLD_JOBS * SILQ_HIDDEN_SIZE] */
    float*          priv_gu;   /* [SILQ_POOL_THREADS * 4 * SILQ_MOE_INTER * 2] for mode 4 */
    float*          priv_mid;  /* [SILQ_POOL_THREADS * 4 * SILQ_MOE_INTER] for mode 4 */
    SilqingActQ22*  priv_act2; /* [SILQ_POOL_THREADS * 4] for mode 4 */
    SilqingSecdedStats worker_stats[SILQ_POOL_THREADS];
} SilqingColdPool;

static SilqingColdPool g_cold_pool = { .inited = 0, .shutdown = 0 };

static inline float silq_softcapped_swiglu_f32(float g, float u) {
    const float sg = 4.0f * tanhf(g * 0.25f);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float su = 25.0f * tanhf(u * 0.04f);
    return sg * sig * su;
}

static inline void silq_local_barrier(SilqingColdPool* p, int* my_phase) {
    const int ph = *my_phase;
    if (__atomic_add_fetch(&p->bar_cnt[ph], 1u, __ATOMIC_ACQ_REL) == (uint32_t)SILQ_POOL_THREADS) {
        p->bar_cnt[ph] = 0u;
        __atomic_store_n(&p->bar_phase, (uint32_t)(ph ^ 1), __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&p->bar_phase, __ATOMIC_ACQUIRE) == (uint32_t)ph) _mm_pause();
    }
    *my_phase = ph ^ 1;
}

static void silq_pool_run_slice(int tid) {
    SilqingColdPool* p = &g_cold_pool;
    SilqingSecdedStats* st = &p->worker_stats[tid];
    const int mode = p->mode;

    if (mode == 5) {
        for (int idx = tid; idx < p->n_active_toks; idx += SILQ_POOL_THREADS) {
            const int tok = p->active_toks[idx];
            silqing_quant_act22_h4_c(
                p->x_batch + (size_t)tok * (size_t)SILQ_HIDDEN_SIZE,
                SILQ_HIDDEN_SIZE,
                &p->tok_acts[tok]
            );
        }
    } else if (mode == 7) {
        int my_phase = 0;
        if (!p->skip_tok_quant && p->n_active_toks > 1) {
            for (int idx = tid; idx < p->n_active_toks; idx += SILQ_POOL_THREADS) {
                const int tok = p->active_toks[idx];
                p->tok_acts[tok].in_dim = SILQ_HIDDEN_SIZE;
                silq_quant_act22_h4_groups(
                    p->x_batch + (size_t)tok * (size_t)SILQ_HIDDEN_SIZE,
                    0,
                    SILQ_HIDDEN_SIZE >> 5,
                    &p->tok_acts[tok]
                );
            }
            silq_local_barrier(p, &my_phase);
        }
        const int rs_idx = p->grp_row_start;
        /* Phase A: full 8-aligned uniform k=1 groups in parallel zero-barrier mode */
        if (rs_idx > 0) {
            float* gu_base = p->priv_gu + (size_t)tid * 4u * (size_t)(2 * SILQ_MOE_INTER);
            float* mid_base = p->priv_mid + (size_t)tid * 4u * (size_t)SILQ_MOE_INTER;
            SilqingActQ22* act2_base = p->priv_act2 + (size_t)tid * 4u;
            for (;;) {
                const int g = __atomic_fetch_add(&p->next_job_atomic, 1, __ATOMIC_RELAXED);
                if (g >= rs_idx) break;
                const int j0 = p->grp_start[g];
                const SilqingColdJob* jb0 = &p->jobs[j0];
                const SilqingActQ22* ax = &p->tok_acts[jb0->tok_idx];
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_rows(ax, (const uint64_t*)jb0->w13_ptr, jb0->w13_sc, gu_base, 0, 2 * SILQ_MOE_INTER, st);
                } else {
                    silqing_avx512_gemv_3125bpw_rows(ax, (const uint8_t*)jb0->w13_ptr, jb0->w13_sc, gu_base, 0, 2 * SILQ_MOE_INTER, st);
                }
                for (int d = 0; d < SILQ_MOE_INTER; ++d) mid_base[d] = silq_softcapped_swiglu_f32(gu_base[d], gu_base[SILQ_MOE_INTER + d]);
                act2_base->in_dim = SILQ_MOE_INTER; silq_quant_act22_h4_groups(mid_base, 0, SILQ_MOE_INTER >> 5, act2_base);
                float* yj = p->y_jobs + (size_t)j0 * (size_t)SILQ_HIDDEN_SIZE;
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_rows(act2_base, (const uint64_t*)jb0->w2_ptr, jb0->w2_sc, yj, 0, SILQ_HIDDEN_SIZE, st);
                } else {
                    silqing_avx512_gemv_3125bpw_rows(act2_base, (const uint8_t*)jb0->w2_ptr, jb0->w2_sc, yj, 0, SILQ_HIDDEN_SIZE, st);
                }
            }
            silq_local_barrier(p, &my_phase);
            const int d_per = SILQ_HIDDEN_SIZE / SILQ_POOL_THREADS;
            const int d0 = tid * d_per;
            const int d1 = (tid == SILQ_POOL_THREADS - 1) ? SILQ_HIDDEN_SIZE : (d0 + d_per);
            for (int g = 0; g < rs_idx; ++g) {
                const int j0 = p->grp_start[g];
                const float w = p->jobs[j0].weight;
                const float* yj = p->y_jobs + (size_t)j0 * (size_t)SILQ_HIDDEN_SIZE;
                float* ya = p->y_accum_batch + (size_t)p->jobs[j0].tok_idx * (size_t)SILQ_HIDDEN_SIZE;
                for (int d = d0; d < d1; ++d) ya[d] += w * yj[d];
            }
            if (rs_idx < p->n_groups) silq_local_barrier(p, &my_phase);
        }
        /* Phase B: 8-core batched row-parallel across ALL remaining groups with parallel Stage B2 */
        if (rs_idx < p->n_groups) {
            const int r13_per = (2 * SILQ_MOE_INTER) / SILQ_POOL_THREADS;
            const int r13_0 = tid * r13_per, r13_1 = (tid == SILQ_POOL_THREADS - 1) ? (2 * SILQ_MOE_INTER) : (r13_0 + r13_per);
            const int r2_per = SILQ_HIDDEN_SIZE / SILQ_POOL_THREADS;
            const int r2_0 = tid * r2_per, r2_1 = (tid == SILQ_POOL_THREADS - 1) ? SILQ_HIDDEN_SIZE : (r2_0 + r2_per);
            /* Stage B1: all w13 across remaining groups */
            for (int g = rs_idx; g < p->n_groups; ++g) {
                const int j0 = p->grp_start[g];
                const int k_cnt = p->grp_cnt[g];
                const SilqingColdJob* jb0 = &p->jobs[j0];
                if (k_cnt == 1) {
                    const SilqingActQ22* ax = &p->tok_acts[jb0->tok_idx];
                    float* g_out = p->priv_gu + (size_t)j0 * (size_t)(2 * SILQ_MOE_INTER);
                    if (jb0->is_45bpw) {
                        silqing_avx512_gemv_45bpw_rows(ax, (const uint64_t*)jb0->w13_ptr, jb0->w13_sc, g_out, r13_0, r13_1, st);
                    } else {
                        silqing_avx512_gemv_3125bpw_rows(ax, (const uint8_t*)jb0->w13_ptr, jb0->w13_sc, g_out, r13_0, r13_1, st);
                    }
                } else {
                    const SilqingActQ22* acts[4];
                    float* gu_outs[4];
                    for (int t = 0; t < k_cnt; ++t) {
                        acts[t] = &p->tok_acts[p->jobs[j0 + t].tok_idx];
                        gu_outs[t] = p->priv_gu + (size_t)(j0 + t) * (size_t)(2 * SILQ_MOE_INTER);
                    }
                    if (jb0->is_45bpw) {
                        silqing_avx512_gemv_45bpw_multi_rows(acts, k_cnt, (const uint64_t*)jb0->w13_ptr, jb0->w13_sc, gu_outs, r13_0, r13_1, st);
                    } else {
                        silqing_avx512_gemv_3125bpw_multi_rows(acts, k_cnt, (const uint8_t*)jb0->w13_ptr, jb0->w13_sc, gu_outs, r13_0, r13_1, st);
                    }
                }
            }
            silq_local_barrier(p, &my_phase);
            /* Stage B2: parallel SwiGLU + quant_act22 across all remaining jobs (zero false sharing) */
            if (p->n_groups - rs_idx == 1 && p->grp_cnt[rs_idx] == 1) {
                const int j = p->grp_start[rs_idx];
                const float* gt = p->priv_gu + (size_t)j * (size_t)(2 * SILQ_MOE_INTER);
                float* mt = p->priv_mid + (size_t)j * (size_t)SILQ_MOE_INTER;
                const int ng_mid = SILQ_MOE_INTER >> 5;
                const int g0 = (tid * ng_mid) / SILQ_POOL_THREADS;
                const int g1 = ((tid + 1) * ng_mid) / SILQ_POOL_THREADS;
                for (int d = g0 * 32; d < g1 * 32; ++d) {
                    mt[d] = silq_softcapped_swiglu_f32(gt[d], gt[SILQ_MOE_INTER + d]);
                }
                if (tid == 0) p->priv_act2[j].in_dim = SILQ_MOE_INTER;
                silqing_quant_act22_h4_c_groups(mt, g0, g1, &p->priv_act2[j]);
            } else {
                int rem_idx = 0;
                for (int g = rs_idx; g < p->n_groups; ++g) {
                    const int j0 = p->grp_start[g];
                    const int k_cnt = p->grp_cnt[g];
                    for (int t = 0; t < k_cnt; ++t) {
                        if ((rem_idx++ & (SILQ_POOL_THREADS - 1)) == tid) {
                            const int j = j0 + t;
                            const float* gt = p->priv_gu + (size_t)j * (size_t)(2 * SILQ_MOE_INTER);
                            float* mt = p->priv_mid + (size_t)j * (size_t)SILQ_MOE_INTER;
                            for (int d = 0; d < SILQ_MOE_INTER; ++d) {
                                mt[d] = silq_softcapped_swiglu_f32(gt[d], gt[SILQ_MOE_INTER + d]);
                            }
                            if (p->n_active_toks > 1) {
                                p->priv_act2[j].in_dim = SILQ_MOE_INTER;
                                silq_quant_act22_h4_groups(mt, 0, SILQ_MOE_INTER >> 5, &p->priv_act2[j]);
                            } else {
                                silqing_quant_act22_h4_c(mt, SILQ_MOE_INTER, &p->priv_act2[j]);
                            }
                        }
                    }
                }
            }
            silq_local_barrier(p, &my_phase);
            /* Stage B3: all w2 + weighted accumulate across remaining groups */
            for (int g = rs_idx; g < p->n_groups; ++g) {
                const int j0 = p->grp_start[g];
                const int k_cnt = p->grp_cnt[g];
                const SilqingColdJob* jb0 = &p->jobs[j0];
                if (k_cnt == 1) {
                    float* yj = p->y_jobs + (size_t)j0 * (size_t)SILQ_HIDDEN_SIZE;
                    if (jb0->is_45bpw) {
                        silqing_avx512_gemv_45bpw_rows(&p->priv_act2[j0], (const uint64_t*)jb0->w2_ptr, jb0->w2_sc, yj, r2_0, r2_1, st);
                    } else {
                        silqing_avx512_gemv_3125bpw_rows(&p->priv_act2[j0], (const uint8_t*)jb0->w2_ptr, jb0->w2_sc, yj, r2_0, r2_1, st);
                    }
                    const float w = jb0->weight;
                    float* ya = p->y_accum_batch + (size_t)jb0->tok_idx * (size_t)SILQ_HIDDEN_SIZE;
                    for (int r = r2_0; r < r2_1; ++r) ya[r] += w * yj[r];
                } else {
                    const SilqingActQ22* acts2[4];
                    float* y_outs[4];
                    for (int t = 0; t < k_cnt; ++t) {
                        acts2[t] = &p->priv_act2[j0 + t];
                        y_outs[t] = p->y_jobs + (size_t)(j0 + t) * (size_t)SILQ_HIDDEN_SIZE;
                    }
                    if (jb0->is_45bpw) {
                        silqing_avx512_gemv_45bpw_multi_rows(acts2, k_cnt, (const uint64_t*)jb0->w2_ptr, jb0->w2_sc, y_outs, r2_0, r2_1, st);
                    } else {
                        silqing_avx512_gemv_3125bpw_multi_rows(acts2, k_cnt, (const uint8_t*)jb0->w2_ptr, jb0->w2_sc, y_outs, r2_0, r2_1, st);
                    }
                    for (int t = 0; t < k_cnt; ++t) {
                        const float w = p->jobs[j0 + t].weight;
                        float* ya = p->y_accum_batch + (size_t)p->jobs[j0 + t].tok_idx * (size_t)SILQ_HIDDEN_SIZE;
                        const float* yt = y_outs[t];
                        for (int r = r2_0; r < r2_1; ++r) ya[r] += w * yt[r];
                    }
                }
            }
        }
    } else if (mode == 1) {
        const SilqingColdJob* jb = &p->jobs[p->cur_job];
        const SilqingActQ22* ax = &p->tok_acts[jb->tok_idx];
        const int r_per = (2 * SILQ_MOE_INTER) / SILQ_POOL_THREADS;
        const int r0 = tid * r_per;
        const int r1 = (tid == SILQ_POOL_THREADS - 1) ? (2 * SILQ_MOE_INTER) : (r0 + r_per);
        if (jb->is_45bpw) {
            silqing_avx512_gemv_45bpw_rows(ax, (const uint64_t*)jb->w13_ptr, jb->w13_sc, p->gu_split, r0, r1, st);
        } else {
            silqing_avx512_gemv_3125bpw_rows(ax, (const uint8_t*)jb->w13_ptr, jb->w13_sc, p->gu_split, r0, r1, st);
        }
    } else if (mode == 2) {
        const int d_per = SILQ_MOE_INTER / SILQ_POOL_THREADS;
        const int d0 = tid * d_per;
        const int d1 = (tid == SILQ_POOL_THREADS - 1) ? SILQ_MOE_INTER : (d0 + d_per);
        for (int d = d0; d < d1; ++d) {
            p->mid_split[d] = silq_softcapped_swiglu_f32(p->gu_split[d], p->gu_split[SILQ_MOE_INTER + d]);
        }
    } else if (mode == 3) {
        const SilqingColdJob* jb = &p->jobs[p->cur_job];
        const int r_per = SILQ_HIDDEN_SIZE / SILQ_POOL_THREADS;
        const int r0 = tid * r_per;
        const int r1 = (tid == SILQ_POOL_THREADS - 1) ? SILQ_HIDDEN_SIZE : (r0 + r_per);
        float* yj = p->y_jobs + (size_t)p->cur_job * (size_t)SILQ_HIDDEN_SIZE;
        if (jb->is_45bpw) {
            silqing_avx512_gemv_45bpw_rows(p->act2_split, (const uint64_t*)jb->w2_ptr, jb->w2_sc, yj, r0, r1, st);
        } else {
            silqing_avx512_gemv_3125bpw_rows(p->act2_split, (const uint8_t*)jb->w2_ptr, jb->w2_sc, yj, r0, r1, st);
        }
        if (p->n_jobs == 1) {
            const float w = jb->weight;
            float* ya = p->y_accum_batch + (size_t)jb->tok_idx * (size_t)SILQ_HIDDEN_SIZE;
            for (int r = r0; r < r1; ++r) ya[r] += w * yj[r];
        }
    } else if (mode == 4) {
        float* gu_base = p->priv_gu + (size_t)tid * 4u * (size_t)(2 * SILQ_MOE_INTER);
        float* mid_base = p->priv_mid + (size_t)tid * 4u * (size_t)SILQ_MOE_INTER;
        SilqingActQ22* act2_base = p->priv_act2 + (size_t)tid * 4u;
        for (;;) {
            const int g = __atomic_fetch_add(&p->next_job_atomic, 1, __ATOMIC_RELAXED);
            if (g >= p->n_groups) break;
            const int j0 = p->grp_start[g];
            const int k_cnt = p->grp_cnt[g];
            const SilqingColdJob* jb0 = &p->jobs[j0];
            if (k_cnt == 1) {
                const SilqingActQ22* ax = &p->tok_acts[jb0->tok_idx];
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_rows(ax, (const uint64_t*)jb0->w13_ptr, jb0->w13_sc, gu_base, 0, 2 * SILQ_MOE_INTER, st);
                } else {
                    silqing_avx512_gemv_3125bpw_rows(ax, (const uint8_t*)jb0->w13_ptr, jb0->w13_sc, gu_base, 0, 2 * SILQ_MOE_INTER, st);
                }
                for (int d = 0; d < SILQ_MOE_INTER; ++d) mid_base[d] = silq_softcapped_swiglu_f32(gu_base[d], gu_base[SILQ_MOE_INTER + d]);
                silqing_quant_act22_h4_c(mid_base, SILQ_MOE_INTER, act2_base);
                float* yj = p->y_jobs + (size_t)j0 * (size_t)SILQ_HIDDEN_SIZE;
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_rows(act2_base, (const uint64_t*)jb0->w2_ptr, jb0->w2_sc, yj, 0, SILQ_HIDDEN_SIZE, st);
                } else {
                    silqing_avx512_gemv_3125bpw_rows(act2_base, (const uint8_t*)jb0->w2_ptr, jb0->w2_sc, yj, 0, SILQ_HIDDEN_SIZE, st);
                }
            } else {
                const SilqingActQ22* acts[4];
                const SilqingActQ22* acts2[4];
                float* gu_outs[4];
                float* y_outs[4];
                for (int t = 0; t < k_cnt; ++t) {
                    acts[t] = &p->tok_acts[p->jobs[j0 + t].tok_idx];
                    acts2[t] = &act2_base[t];
                    gu_outs[t] = gu_base + (size_t)t * (size_t)(2 * SILQ_MOE_INTER);
                    y_outs[t] = p->y_jobs + (size_t)(j0 + t) * (size_t)SILQ_HIDDEN_SIZE;
                }
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_multi_rows(acts, k_cnt, (const uint64_t*)jb0->w13_ptr, jb0->w13_sc, gu_outs, 0, 2 * SILQ_MOE_INTER, st);
                } else {
                    silqing_avx512_gemv_3125bpw_multi_rows(acts, k_cnt, (const uint8_t*)jb0->w13_ptr, jb0->w13_sc, gu_outs, 0, 2 * SILQ_MOE_INTER, st);
                }
                for (int t = 0; t < k_cnt; ++t) {
                    float* gt = gu_outs[t];
                    float* mt = mid_base + (size_t)t * (size_t)SILQ_MOE_INTER;
                    for (int d = 0; d < SILQ_MOE_INTER; ++d) mt[d] = silq_softcapped_swiglu_f32(gt[d], gt[SILQ_MOE_INTER + d]);
                    silqing_quant_act22_h4_c(mt, SILQ_MOE_INTER, &act2_base[t]);
                }
                if (jb0->is_45bpw) {
                    silqing_avx512_gemv_45bpw_multi_rows(acts2, k_cnt, (const uint64_t*)jb0->w2_ptr, jb0->w2_sc, y_outs, 0, SILQ_HIDDEN_SIZE, st);
                } else {
                    silqing_avx512_gemv_3125bpw_multi_rows(acts2, k_cnt, (const uint8_t*)jb0->w2_ptr, jb0->w2_sc, y_outs, 0, SILQ_HIDDEN_SIZE, st);
                }
            }
        }
    } else if (mode == 6) {
        const int d_per = SILQ_HIDDEN_SIZE / SILQ_POOL_THREADS;
        const int d0 = tid * d_per;
        const int d1 = (tid == SILQ_POOL_THREADS - 1) ? SILQ_HIDDEN_SIZE : (d0 + d_per);
        for (int j = 0; j < p->n_jobs; ++j) {
            const float w = p->jobs[j].weight;
            const int tok = p->jobs[j].tok_idx;
            const float* yj = p->y_jobs + (size_t)j * (size_t)SILQ_HIDDEN_SIZE;
            float* ya = p->y_accum_batch + (size_t)tok * (size_t)SILQ_HIDDEN_SIZE;
            for (int d = d0; d < d1; ++d) {
                ya[d] += w * yj[d];
            }
        }
    }
}

static void* silq_pool_worker_main(void* arg) {
    const int tid = (int)(intptr_t)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(tid & 7, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    SilqingColdPool* p = &g_cold_pool;
    uint64_t local_epoch = 0ULL;
    for (;;) {
        uint64_t ep = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
        if (ep == local_epoch) {
            int spun = 0;
            while (spun < SILQ_SPIN_ITERS) {
                if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE) != 0) return NULL;
                ep = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
                if (ep != local_epoch) break;
                _mm_pause();
                ++spun;
            }
            if (ep == local_epoch) {
                pthread_mutex_lock(&p->mtx);
                __atomic_fetch_add(&p->any_asleep, 1, __ATOMIC_SEQ_CST);
                while (__atomic_load_n(&p->epoch, __ATOMIC_SEQ_CST) == local_epoch &&
                       __atomic_load_n(&p->shutdown, __ATOMIC_SEQ_CST) == 0) {
                    pthread_cond_wait(&p->cv, &p->mtx);
                }
                __atomic_fetch_sub(&p->any_asleep, 1, __ATOMIC_SEQ_CST);
                ep = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
                pthread_mutex_unlock(&p->mtx);
            }
        }
        if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE) != 0) return NULL;
        local_epoch = ep;
        silq_pool_run_slice(tid);
        __atomic_fetch_add(&p->done_cnt, 1u, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void silq_pool_dispatch(int mode) {
    SilqingColdPool* p = &g_cold_pool;
    p->mode = mode;
    __atomic_store_n(&p->done_cnt, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&p->next_job_atomic, 0, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_add_fetch(&p->epoch, 1ULL, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&p->any_asleep, __ATOMIC_SEQ_CST) != 0) {
        pthread_mutex_lock(&p->mtx);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mtx);
    }
    silq_pool_run_slice(0);
    while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < (uint32_t)SILQ_POOL_WORKERS) {
        _mm_pause();
    }
}

static pthread_mutex_t g_cold_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;

static void silq_cold_pool_free_bufs(SilqingColdPool* p) {
    free(p->tok_acts);  p->tok_acts = NULL;
    free(p->gu_split);  p->gu_split = NULL;
    free(p->mid_split); p->mid_split = NULL;
    free(p->act2_split);p->act2_split = NULL;
    free(p->y_jobs);    p->y_jobs = NULL;
    free(p->priv_gu);   p->priv_gu = NULL;
    free(p->priv_mid);  p->priv_mid = NULL;
    free(p->priv_act2); p->priv_act2 = NULL;
}

void silqing_avx512_shutdown_pool(void) {
    pthread_mutex_lock(&g_cold_pool_init_mu);
    SilqingColdPool* p = &g_cold_pool;
    if (__atomic_load_n(&p->inited, __ATOMIC_ACQUIRE) != 0) {
        pthread_mutex_lock(&p->mtx);
        __atomic_store_n(&p->shutdown, 1, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&p->epoch, 1ULL, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mtx);
        for (int w = 0; w < SILQ_POOL_WORKERS; ++w) {
            pthread_join(p->threads[w], NULL);
        }
        pthread_cond_destroy(&p->cv);
        pthread_mutex_destroy(&p->mtx);
        silq_cold_pool_free_bufs(p);
        __atomic_store_n(&p->inited, 0, __ATOMIC_RELEASE);
        p->shutdown = 0;
    }
    pthread_mutex_unlock(&g_cold_pool_init_mu);
    silq_legacy_pool_shutdown();
}

__attribute__((destructor))
static void silq_pool_dtor(void) {
    silqing_avx512_shutdown_pool();
}

static void* silq_alloc64(size_t n) {
    const size_t m = (n + 63u) & ~(size_t)63u;
    return aligned_alloc(64, m ? m : 64u);
}

static int silq_cold_pool_ensure_init(void) {
    SilqingColdPool* p = &g_cold_pool;
    if (__atomic_load_n(&p->inited, __ATOMIC_ACQUIRE) != 0) return 1;
    pthread_mutex_lock(&g_cold_pool_init_mu);
    if (__atomic_load_n(&p->inited, __ATOMIC_ACQUIRE) != 0) {
        pthread_mutex_unlock(&g_cold_pool_init_mu);
        return 1;
    }
    p->shutdown = 0;
    p->epoch = 0ULL;
    p->done_cnt = 0u;
    p->any_asleep = 0;
    pthread_mutex_init(&p->mtx, NULL);
    pthread_cond_init(&p->cv, NULL);
    p->tok_acts   = (SilqingActQ22*)silq_alloc64(sizeof(SilqingActQ22) * (size_t)SILQ_MAX_BATCH_TOKENS);
    p->gu_split   = (float*)silq_alloc64(sizeof(float) * (size_t)(2 * SILQ_MOE_INTER));
    p->mid_split  = (float*)silq_alloc64(sizeof(float) * (size_t)SILQ_MOE_INTER);
    p->act2_split = (SilqingActQ22*)silq_alloc64(sizeof(SilqingActQ22));
    p->y_jobs     = (float*)silq_alloc64(sizeof(float) * (size_t)SILQ_MAX_COLD_JOBS * (size_t)SILQ_HIDDEN_SIZE);
    p->priv_gu    = (float*)silq_alloc64(sizeof(float) * (size_t)SILQ_MAX_COLD_JOBS * (size_t)(2 * SILQ_MOE_INTER));
    p->priv_mid   = (float*)silq_alloc64(sizeof(float) * (size_t)SILQ_MAX_COLD_JOBS * (size_t)SILQ_MOE_INTER);
    p->priv_act2  = (SilqingActQ22*)silq_alloc64(sizeof(SilqingActQ22) * (size_t)SILQ_MAX_COLD_JOBS);
    if (!p->tok_acts || !p->gu_split || !p->mid_split || !p->act2_split ||
        !p->y_jobs || !p->priv_gu || !p->priv_mid || !p->priv_act2) {
        silq_cold_pool_free_bufs(p);
        pthread_cond_destroy(&p->cv);
        pthread_mutex_destroy(&p->mtx);
        pthread_mutex_unlock(&g_cold_pool_init_mu);
        return 0;
    }
    int created = 0;
    for (int w = 0; w < SILQ_POOL_WORKERS; ++w) {
        if (pthread_create(&p->threads[w], NULL, silq_pool_worker_main, (void*)(intptr_t)(w + 1)) != 0) {
            pthread_mutex_lock(&p->mtx);
            __atomic_store_n(&p->shutdown, 1, __ATOMIC_SEQ_CST);
            __atomic_add_fetch(&p->epoch, 1ULL, __ATOMIC_SEQ_CST);
            pthread_cond_broadcast(&p->cv);
            pthread_mutex_unlock(&p->mtx);
            for (int j = 0; j < created; ++j) pthread_join(p->threads[j], NULL);
            silq_cold_pool_free_bufs(p);
            pthread_cond_destroy(&p->cv);
            pthread_mutex_destroy(&p->mtx);
            pthread_mutex_unlock(&g_cold_pool_init_mu);
            return 0;
        }
        ++created;
    }
    __atomic_store_n(&p->inited, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_cold_pool_init_mu);
    return 1;
}

__attribute__((noinline))
int silqing_avx512_run_cold_batch(
    const float* x_batch,
    int n_tokens,
    int n_jobs,
    const SilqingColdJob* jobs,
    float* y_accum_batch,
    SilqingSecdedStats* out_stats
) {
    if (out_stats) {
        out_stats->sec_repaired = 0u;
        out_stats->ded_trapped = 0u;
        out_stats->safe_halt = 0;
    }
    if (n_jobs <= 0) return 0;
    if (!x_batch || !jobs || !y_accum_batch || n_tokens <= 0 ||
        n_tokens > SILQ_MAX_BATCH_TOKENS || n_jobs > SILQ_MAX_COLD_JOBS) {
        return -1;
    }
    for (int j = 0; j < n_jobs; ++j) {
        if (jobs[j].tok_idx < 0 || jobs[j].tok_idx >= n_tokens) return -1;
    }
    if (!silq_cold_pool_ensure_init()) return -1;

    SilqingColdPool* p = &g_cold_pool;
    for (int t = 0; t < SILQ_POOL_THREADS; ++t) {
        p->worker_stats[t].sec_repaired = 0u;
        p->worker_stats[t].ded_trapped = 0u;
        p->worker_stats[t].safe_halt = 0;
    }
    int active_toks[SILQ_MAX_BATCH_TOKENS];
    int n_active = 0;
    uint32_t seen_mask = 0u;
    for (int j = 0; j < n_jobs; ++j) {
        const int tk = jobs[j].tok_idx;
        if (((seen_mask >> tk) & 1u) == 0u) {
            seen_mask |= (1u << tk);
            active_toks[n_active++] = tk;
        }
    }

    p->jobs = jobs;
    p->n_jobs = n_jobs;
    p->x_batch = x_batch;
    p->n_tokens = n_tokens;
    p->active_toks = active_toks;
    p->n_active_toks = n_active;
    p->y_accum_batch = y_accum_batch;
    p->skip_tok_quant = 0;

    if (n_active == 1) {
        const int tok = active_toks[0];
        silqing_quant_act22_h4_c(x_batch + (size_t)tok * (size_t)SILQ_HIDDEN_SIZE, SILQ_HIDDEN_SIZE, &p->tok_acts[tok]);
    }

    int ng = 0;
    const int max_g = 4;
    for (int idx = 0; idx < n_jobs; ) {
        const void* const w0 = jobs[idx].w13_ptr;
        const int b0 = jobs[idx].is_45bpw;
        int cnt = 1;
        for (; cnt < max_g && (idx + cnt) < n_jobs; ++cnt) {
            if (jobs[idx + cnt].w13_ptr != w0 || jobs[idx + cnt].is_45bpw != b0) break;
        }
        p->grp_start[ng] = idx;
        p->grp_cnt[ng] = cnt;
        ++ng;
        idx += cnt;
    }
    int n_k1 = 0;
    for (int g = 0; g < ng; ++g) {
        if (p->grp_cnt[g] == 1) {
            if (g != n_k1) {
                const int ts = p->grp_start[n_k1]; p->grp_start[n_k1] = p->grp_start[g]; p->grp_start[g] = ts;
                const int tc = p->grp_cnt[n_k1];   p->grp_cnt[n_k1] = p->grp_cnt[g];     p->grp_cnt[g] = tc;
            }
            ++n_k1;
        }
    }
    p->n_groups = ng;
    p->grp_row_start = (n_k1 >= 8) ? (n_k1 & ~7) : 0;
    p->bar_cnt[0] = 0u;
    p->bar_cnt[1] = 0u;
    p->bar_phase = 0u;
    silq_pool_dispatch(7);

    SilqingSecdedStats tot = {0u, 0u, 0};
    for (int t = 0; t < SILQ_POOL_THREADS; ++t) {
        tot.sec_repaired += p->worker_stats[t].sec_repaired;
        tot.ded_trapped  += p->worker_stats[t].ded_trapped;
        if (p->worker_stats[t].safe_halt != 0) tot.safe_halt = 1;
    }
    if (out_stats) *out_stats = tot;
    if (tot.safe_halt != 0 || tot.ded_trapped != 0u) {
        memset(y_accum_batch, 0, sizeof(float) * (size_t)n_tokens * (size_t)SILQ_HIDDEN_SIZE);
        return -1;
    }
    return 0;
}

static uint64_t silq_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float silq_rand_f32(uint64_t* state, float amp) {
    const uint64_t r = silq_splitmix64(state);
    const double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)amp);
}

static uint64_t silq_max_ulp_diff(const float* a, const float* b, int n) {
    uint64_t mx = 0ULL;
    for (int i = 0; i < n; ++i) {
        uint32_t ua = 0u, ub = 0u;
        memcpy(&ua, &a[i], sizeof(ua));
        memcpy(&ub, &b[i], sizeof(ub));
        if (ua == ub) continue;
        if ((ua & 0x7FFFFFFFu) == 0u && (ub & 0x7FFFFFFFu) == 0u) continue;
        const int64_t ia = (ua & 0x80000000u) ? (int64_t)(0x80000000u - (int64_t)ua) : (int64_t)ua;
        const int64_t ib = (ub & 0x80000000u) ? (int64_t)(0x80000000u - (int64_t)ub) : (int64_t)ub;
        const int64_t d = (ia >= ib) ? (ia - ib) : (ib - ia);
        if ((uint64_t)d > mx) mx = (uint64_t)d;
    }
    return mx;
}

static void silq_encode_secded_i3_16(int8_t y16[16]) {
    static const int kPPos[4] = {1, 2, 4, 8};
    static const int kPIdx[4][7] = {
        {3, 5, 7, 9, 11, 13, 15},
        {3, 6, 7, 10, 11, 14, 15},
        {5, 6, 7, 12, 13, 14, 15},
        {9, 10, 11, 12, 13, 14, 15},
    };
    for (int p = 0; p < 4; ++p) {
        int req = 0;
        for (int k = 0; k < 7; ++k) req ^= (y16[kPIdx[p][k]] & 1);
        const int idx = kPPos[p];
        if ((y16[idx] & 1) != req) {
            y16[idx] = (int8_t)((y16[idx] < 3) ? (y16[idx] + 1) : (y16[idx] - 1));
        }
    }
    int req0 = 0;
    for (int j = 1; j < 16; ++j) req0 ^= (y16[j] & 1);
    if ((y16[0] & 1) != req0) {
        y16[0] = (int8_t)((y16[0] < 3) ? (y16[0] + 1) : (y16[0] - 1));
    }
}

static void silq_pack_3bit_128(const int8_t y128[128], uint8_t out48[48]) {
    memset(out48, 0, 48u);
    for (int i = 0; i < 128; ++i) {
        const uint32_t bits = (uint32_t)y128[i] & 0x7u;
        const int bi = i >> 3;
        const int bt = i & 7;
        out48[0 + bi]  |= (uint8_t)((bits & 1u) << bt);
        out48[16 + bi] |= (uint8_t)(((bits >> 1) & 1u) << bt);
        out48[32 + bi] |= (uint8_t)(((bits >> 2) & 1u) << bt);
    }
}

static uint64_t silq_encode_secded_w64(uint64_t w64) {
    uint32_t w0 = (uint32_t)w64;
    uint32_t w1 = (uint32_t)(w64 >> 32);
    static const uint32_t kP4_3 = 0x11111111u;
    (void)kP4_3;
    /* Match silq_secded_syn_w64 parity equations across nibbles 0..15 */
    int nib_lsbs[16];
    for (int i = 0; i < 8; ++i) nib_lsbs[i] = (int)((w0 >> (4 * i)) & 1u);
    for (int i = 0; i < 8; ++i) nib_lsbs[8 + i] = (int)((w1 >> (4 * i)) & 1u);
    static const int kPPos[4] = {1, 2, 4, 8};
    static const int kPIdx[4][7] = {
        {3, 5, 7, 9, 11, 13, 15},
        {3, 6, 7, 10, 11, 14, 15},
        {5, 6, 7, 12, 13, 14, 15},
        {9, 10, 11, 12, 13, 14, 15},
    };
    for (int p = 0; p < 4; ++p) {
        int req = 0;
        for (int k = 0; k < 7; ++k) req ^= nib_lsbs[kPIdx[p][k]];
        const int idx = kPPos[p];
        if (nib_lsbs[idx] != req) {
            nib_lsbs[idx] ^= 1;
            if (idx < 8) w0 ^= (1u << (4 * idx));
            else w1 ^= (1u << (4 * (idx - 8)));
        }
    }
    int req0 = 0;
    for (int j = 1; j < 16; ++j) req0 ^= nib_lsbs[j];
    if (nib_lsbs[0] != req0) w0 ^= 1u;
    return (uint64_t)w0 | ((uint64_t)w1 << 32);
}

static void silq_fill_3125_matrix(
    uint64_t* rng, int rows, int in_dim, uint8_t* w_planes, uint16_t* w_sc
) {
    const int n_grp128 = in_dim >> 7;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < n_grp128; ++g) {
            int8_t y128[128];
            for (int b = 0; b < 8; ++b) {
                for (int k = 0; k < 16; ++k) {
                    y128[b * 16 + k] = (int8_t)(((int)(silq_splitmix64(rng) % 8ULL)) - 4);
                }
                silq_encode_secded_i3_16(&y128[b * 16]);
            }
            silq_pack_3bit_128(y128, w_planes + ((size_t)r * (size_t)n_grp128 + (size_t)g) * 48u);
            w_sc[(size_t)r * (size_t)n_grp128 + (size_t)g] =
                silq_f32_to_fp16(0.015f + 0.015f * fabsf(silq_rand_f32(rng, 1.0f)));
        }
    }
}

static void silq_fill_45_matrix(
    uint64_t* rng, int rows, int in_dim, uint64_t* w_u64, uint16_t* w_sc
) {
    const int n_grp32 = in_dim >> 5;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < n_grp32; ++g) {
            for (int h = 0; h < 2; ++h) {
                uint64_t raw = 0ULL;
                for (int k = 0; k < 16; ++k) {
                    const int32_t sv = (int32_t)(silq_splitmix64(rng) % 15ULL) - 7;
                    raw |= ((uint64_t)(sv & 0xF) << (k * 4));
                }
                w_u64[((size_t)r * (size_t)n_grp32 + (size_t)g) * 2u + (size_t)h] = silq_encode_secded_w64(raw);
            }
            w_sc[(size_t)r * (size_t)n_grp32 + (size_t)g] =
                silq_f32_to_fp16(0.010f + 0.010f * fabsf(silq_rand_f32(rng, 1.0f)));
        }
    }
}

/* ============================================================================
 * Silqing 2.0: AVX-512 & AVX2 Hardening + H_8 x Had.16.3 KV Selftest
 * ============================================================================ */

#define SILQ_S216_OK                  0
#define SILQ_S216_ERR_BAD_ARG        -1
#define SILQ_S216_ERR_U8_SAT         -2
#define SILQ_S216_ERR_NO_ISA         -3
#define SILQ_S216_MADDUBS_SAFE_U_MAX 128
#define SILQ_S216_SPLIT_SCALE_MAX_N  262144

static const uint16_t SILQ_HAD163_ROW_NEG_MASKS[16] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x17E8u, 0x8B74u, 0x639Cu, 0x2DD2u, 0xC53Au, 0x59A6u, 0xB14Eu
};

typedef struct {
    int avx2;
    int avx512bw;
    int avx512vnni;
} SilqCpuIsa;

static SilqCpuIsa silq_detect_cpu_isa(void) {
    SilqCpuIsa f = {-1, -1, -1};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    f.avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    f.avx512bw = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                  __builtin_cpu_supports("avx512vl")) ? 1 : 0;
    f.avx512vnni = (f.avx512bw && __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
#endif
    return f;
}

int silqing_s216_cpu_features(int* out_avx2, int* out_avx512bw, int* out_avx512vnni) {
    const SilqCpuIsa f = silq_detect_cpu_isa();
    if (out_avx2) *out_avx2 = f.avx2;
    if (out_avx512bw) *out_avx512bw = f.avx512bw;
    if (out_avx512vnni) *out_avx512vnni = f.avx512vnni;
    return SILQ_S216_OK;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void silq_transpose_8x8_i32_avx2(const int32_t* src, int src_stride, int32_t* dst, int dst_stride) {
    __m256i r0 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 0 * src_stride));
    __m256i r1 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 1 * src_stride));
    __m256i r2 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 2 * src_stride));
    __m256i r3 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 3 * src_stride));
    __m256i r4 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 4 * src_stride));
    __m256i r5 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 5 * src_stride));
    __m256i r6 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 6 * src_stride));
    __m256i r7 = _mm256_loadu_si256((const __m256i*)(const void*)(src + 7 * src_stride));

    __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
    __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
    __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
    __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
    __m256i t4 = _mm256_unpacklo_epi32(r4, r5);
    __m256i t5 = _mm256_unpackhi_epi32(r4, r5);
    __m256i t6 = _mm256_unpacklo_epi32(r6, r7);
    __m256i t7 = _mm256_unpackhi_epi32(r6, r7);

    __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    _mm256_storeu_si256((__m256i*)(void*)(dst + 0 * dst_stride), _mm256_permute2x128_si256(u0, u4, 0x20));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 1 * dst_stride), _mm256_permute2x128_si256(u1, u5, 0x20));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 2 * dst_stride), _mm256_permute2x128_si256(u2, u6, 0x20));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 3 * dst_stride), _mm256_permute2x128_si256(u3, u7, 0x20));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 4 * dst_stride), _mm256_permute2x128_si256(u0, u4, 0x31));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 5 * dst_stride), _mm256_permute2x128_si256(u1, u5, 0x31));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 6 * dst_stride), _mm256_permute2x128_si256(u2, u6, 0x31));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 7 * dst_stride), _mm256_permute2x128_si256(u3, u7, 0x31));
}
#endif

static void silq_transpose_8x8_i32_scalar(const int32_t* src, int src_stride, int32_t* dst, int dst_stride) {
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dst[j * dst_stride + i] = src[i * src_stride + j];
        }
    }
}

int silqing_transpose_16x16_i32(const int32_t src[256], int32_t dst[256], int* out_used_avx2) {
    if (out_used_avx2) *out_used_avx2 = 0;
    if (!src || !dst || src == dst) return SILQ_S216_ERR_BAD_ARG;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SilqCpuIsa f = silq_detect_cpu_isa();
    if (f.avx2 == 1) {
        silq_transpose_8x8_i32_avx2(src + 0 * 16 + 0, 16, dst + 0 * 16 + 0, 16);
        silq_transpose_8x8_i32_avx2(src + 0 * 16 + 8, 16, dst + 8 * 16 + 0, 16);
        silq_transpose_8x8_i32_avx2(src + 8 * 16 + 0, 16, dst + 0 * 16 + 8, 16);
        silq_transpose_8x8_i32_avx2(src + 8 * 16 + 8, 16, dst + 8 * 16 + 8, 16);
        if (out_used_avx2) *out_used_avx2 = 1;
        return SILQ_S216_OK;
    }
#endif
    silq_transpose_8x8_i32_scalar(src + 0 * 16 + 0, 16, dst + 0 * 16 + 0, 16);
    silq_transpose_8x8_i32_scalar(src + 0 * 16 + 8, 16, dst + 8 * 16 + 0, 16);
    silq_transpose_8x8_i32_scalar(src + 8 * 16 + 0, 16, dst + 0 * 16 + 8, 16);
    silq_transpose_8x8_i32_scalar(src + 8 * 16 + 8, 16, dst + 8 * 16 + 8, 16);
    return SILQ_S216_OK;
}

int silqing_s216_guard_u8_maddubs_domain(const uint8_t* u, int n) {
    if (!u || n <= 0 || (n % 16) != 0) return SILQ_S216_ERR_BAD_ARG;
    for (int i = 0; i < n; ++i) {
        if (u[i] > (uint8_t)SILQ_S216_MADDUBS_SAFE_U_MAX) return SILQ_S216_ERR_U8_SAT;
    }
    return SILQ_S216_OK;
}

int silqing_s216_split_scale16_u8s8_scalar(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    if (!u || !u_sc || !s || !s_sc || !out_val || n <= 0 || (n % 16) != 0 || n > SILQ_S216_SPLIT_SCALE_MAX_N) {
        return SILQ_S216_ERR_BAD_ARG;
    }
    int64_t total = 0;
    const int n_grp = n / 16;
    for (int g = 0; g < n_grp; ++g) {
        int32_t gdot = 0;
        const int off = g * 16;
        for (int j = 0; j < 16; ++j) gdot += (int32_t)u[off + j] * (int32_t)s[off + j];
        total += (int64_t)gdot * (int64_t)u_sc[g] * (int64_t)s_sc[g];
    }
    *out_val = total;
    return SILQ_S216_OK;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static int silq_split_scale16_u8s8_avx2_impl(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    const __m128i ones16 = _mm_set1_epi16(1);
    int64_t total = 0;
    const int n_grp = n / 16;
    for (int g = 0; g < n_grp; ++g) {
        const __m128i vu = _mm_loadu_si128((const __m128i*)(const void*)(u + g * 16));
        const __m128i vs = _mm_loadu_si128((const __m128i*)(const void*)(s + g * 16));
        const __m128i prod16 = _mm_maddubs_epi16(vu, vs);
        const __m128i prod32 = _mm_madd_epi16(prod16, ones16);
        const __m128i hi64 = _mm_unpackhi_epi64(prod32, prod32);
        const __m128i sum64 = _mm_add_epi32(prod32, hi64);
        const __m128i hi32 = _mm_shuffle_epi32(sum64, 0x55);
        const int32_t gdot = _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
        total += (int64_t)gdot * (int64_t)u_sc[g] * (int64_t)s_sc[g];
    }
    *out_val = total;
    return SILQ_S216_OK;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static int silq_split_scale16_u8s8_avx512bw_impl(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    int64_t total = 0;
    const int n_grp = n / 16;
    int g = 0;
    for (; g + 4 <= n_grp; g += 4) {
        const __m512i vu = _mm512_loadu_si512((const void*)(u + g * 16));
        const __m512i vs = _mm512_loadu_si512((const void*)(s + g * 16));
        const __m512i p16 = _mm512_maddubs_epi16(vu, vs);
        const __m512i p32 = _mm512_madd_epi16(p16, ones16);
        int32_t lanes[16];
        _mm512_storeu_si512((void*)lanes, p32);
        for (int k = 0; k < 4; ++k) {
            const int32_t gd = lanes[k * 4 + 0] + lanes[k * 4 + 1] + lanes[k * 4 + 2] + lanes[k * 4 + 3];
            total += (int64_t)gd * (int64_t)u_sc[g + k] * (int64_t)s_sc[g + k];
        }
    }
    for (; g < n_grp; ++g) {
        int64_t rem = 0;
        silq_split_scale16_u8s8_avx2_impl(u + g * 16, u_sc + g, s + g * 16, s_sc + g, 16, &rem);
        total += rem;
    }
    *out_val = total;
    return SILQ_S216_OK;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int silq_split_scale16_u8s8_avx512vnni_impl(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    int64_t total = 0;
    const int n_grp = n / 16;
    int g = 0;
    for (; g + 4 <= n_grp; g += 4) {
        const __m512i vu = _mm512_loadu_si512((const void*)(u + g * 16));
        const __m512i vs = _mm512_loadu_si512((const void*)(s + g * 16));
        const __m512i p32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vu, vs);
        int32_t lanes[16];
        _mm512_storeu_si512((void*)lanes, p32);
        for (int k = 0; k < 4; ++k) {
            const int32_t gd = lanes[k * 4 + 0] + lanes[k * 4 + 1] + lanes[k * 4 + 2] + lanes[k * 4 + 3];
            total += (int64_t)gd * (int64_t)u_sc[g + k] * (int64_t)s_sc[g + k];
        }
    }
    for (; g < n_grp; ++g) {
        const __m128i vu = _mm_loadu_si128((const __m128i*)(const void*)(u + g * 16));
        const __m128i vs = _mm_loadu_si128((const __m128i*)(const void*)(s + g * 16));
        const __m128i p32 = _mm_dpbusd_epi32(_mm_setzero_si128(), vu, vs);
        int32_t lanes[4];
        _mm_storeu_si128((__m128i*)(void*)lanes, p32);
        const int32_t gd = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        total += (int64_t)gd * (int64_t)u_sc[g] * (int64_t)s_sc[g];
    }
    *out_val = total;
    return SILQ_S216_OK;
}
#endif

int silqing_s216_split_scale16_u8s8_avx2_guarded(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    if (!u || !u_sc || !s || !s_sc || !out_val || n <= 0 || (n % 16) != 0 || n > SILQ_S216_SPLIT_SCALE_MAX_N) {
        return SILQ_S216_ERR_BAD_ARG;
    }
    *out_val = 0;
    const int grc = silqing_s216_guard_u8_maddubs_domain(u, n);
    if (grc != SILQ_S216_OK) return grc;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SilqCpuIsa f = silq_detect_cpu_isa();
    if (f.avx2 == 1) return silq_split_scale16_u8s8_avx2_impl(u, u_sc, s, s_sc, n, out_val);
#endif
    return SILQ_S216_ERR_NO_ISA;
}

int silqing_s216_split_scale16_u8s8_avx512bw_guarded(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    if (!u || !u_sc || !s || !s_sc || !out_val || n <= 0 || (n % 16) != 0 || n > SILQ_S216_SPLIT_SCALE_MAX_N) {
        return SILQ_S216_ERR_BAD_ARG;
    }
    *out_val = 0;
    const int grc = silqing_s216_guard_u8_maddubs_domain(u, n);
    if (grc != SILQ_S216_OK) return grc;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SilqCpuIsa f = silq_detect_cpu_isa();
    if (f.avx512bw == 1) return silq_split_scale16_u8s8_avx512bw_impl(u, u_sc, s, s_sc, n, out_val);
#endif
    return SILQ_S216_ERR_NO_ISA;
}

int silqing_s216_split_scale16_u8s8_avx512vnni(
    const uint8_t* u, const int16_t* u_sc, const int8_t* s, const int16_t* s_sc, int n, int64_t* out_val
) {
    if (!u || !u_sc || !s || !s_sc || !out_val || n <= 0 || (n % 16) != 0 || n > SILQ_S216_SPLIT_SCALE_MAX_N) {
        return SILQ_S216_ERR_BAD_ARG;
    }
    *out_val = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SilqCpuIsa f = silq_detect_cpu_isa();
    if (f.avx512vnni == 1) return silq_split_scale16_u8s8_avx512vnni_impl(u, u_sc, s, s_sc, n, out_val);
#endif
    return SILQ_S216_ERR_NO_ISA;
}

static const uint64_t SILQ_GF61_P = (1ULL << 61) - 1ULL;

static inline uint64_t silq_gf61_add(uint64_t a, uint64_t b) {
    const uint64_t s = a + b;
    return (s >= SILQ_GF61_P) ? (s - SILQ_GF61_P) : s;
}

static inline uint64_t silq_gf61_mul(uint64_t a, uint64_t b) {
    const unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    const uint64_t lo = (uint64_t)prod & SILQ_GF61_P;
    const uint64_t hi = (uint64_t)(prod >> 61);
    const uint64_t s = lo + hi;
    return (s >= SILQ_GF61_P) ? (s - SILQ_GF61_P) : s;
}

static inline uint64_t silq_gf61_from_i64(int64_t v) {
    int64_t rem = v % (int64_t)SILQ_GF61_P;
    if (rem < 0) rem += (int64_t)SILQ_GF61_P;
    return (uint64_t)rem;
}

int silqing_s216_run_freivalds_audit(int* out_clean_ok, int* out_detected, int* out_total, int* out_u129_rc, int* out_transpose_ok) {
    enum { M = 64, K = 128, B = 16, G = K / 16 };
    if (out_clean_ok) *out_clean_ok = 0;
    if (out_detected) *out_detected = 0;
    if (out_total) *out_total = M;
    if (out_u129_rc) *out_u129_rc = 0;
    if (out_transpose_ok) *out_transpose_ok = 0;

    int8_t W[M * K];
    int16_t W_sc[M * G];
    uint8_t X[B * K];
    int16_t X_sc[B * G];
    int64_t Y[M * B];
    uint64_t rng = 0x5232F61BULL;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) W[m * K + k] = (int8_t)((int)(silq_splitmix64(&rng) % 255ULL) - 127);
        for (int g = 0; g < G; ++g) W_sc[m * G + g] = (int16_t)((int)(silq_splitmix64(&rng) % 15ULL) + 1);
    }
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) X[b * K + k] = (uint8_t)(silq_splitmix64(&rng) % 129ULL);
        for (int g = 0; g < G; ++g) X_sc[b * G + g] = (int16_t)((int)(silq_splitmix64(&rng) % 15ULL) + 1);
    }

    const SilqCpuIsa feat = silq_detect_cpu_isa();
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < B; ++b) {
            int64_t ref = 0;
            if (silqing_s216_split_scale16_u8s8_scalar(X + b * K, X_sc + b * G, W + m * K, W_sc + m * G, K, &ref) != SILQ_S216_OK) {
                return -1;
            }
            if (feat.avx2 == 1) {
                int64_t v2 = 0;
                if (silqing_s216_split_scale16_u8s8_avx2_guarded(X + b * K, X_sc + b * G, W + m * K, W_sc + m * G, K, &v2) != SILQ_S216_OK || v2 != ref) {
                    return -2;
                }
            }
            if (feat.avx512bw == 1) {
                int64_t vbw = 0;
                if (silqing_s216_split_scale16_u8s8_avx512bw_guarded(X + b * K, X_sc + b * G, W + m * K, W_sc + m * G, K, &vbw) != SILQ_S216_OK || vbw != ref) {
                    return -3;
                }
            }
            if (feat.avx512vnni == 1) {
                int64_t vv = 0;
                if (silqing_s216_split_scale16_u8s8_avx512vnni(X + b * K, X_sc + b * G, W + m * K, W_sc + m * G, K, &vv) != SILQ_S216_OK || vv != ref) {
                    return -4;
                }
            }
            Y[m * B + b] = ref;
        }
    }

    /* Fail-closed u=129 guard check on AVX2 & AVX-512BW */
    uint8_t bad_u[16];
    int8_t bad_s[16];
    int16_t one_sc[1] = {1};
    for (int i = 0; i < 16; ++i) { bad_u[i] = 128u; bad_s[i] = -128; }
    bad_u[7] = 129u;
    int64_t dummy_out = 0;
    const int rc_u129_avx2 = silqing_s216_split_scale16_u8s8_avx2_guarded(bad_u, one_sc, bad_s, one_sc, 16, &dummy_out);
    const int rc_u129_bw = silqing_s216_split_scale16_u8s8_avx512bw_guarded(bad_u, one_sc, bad_s, one_sc, 16, &dummy_out);
    if (out_u129_rc) *out_u129_rc = (rc_u129_avx2 == SILQ_S216_ERR_U8_SAT && rc_u129_bw == SILQ_S216_ERR_U8_SAT) ? SILQ_S216_ERR_U8_SAT : -99;

    /* 16x16 AVX2 transpose bit-exact parity */
    int32_t mat_in[256], mat_out[256];
    for (int i = 0; i < 256; ++i) mat_in[i] = (int32_t)(silq_splitmix64(&rng) & 0x7FFFFFFFULL) - 1000000;
    int used_avx2 = 0;
    int tr_ok = (silqing_transpose_16x16_i32(mat_in, mat_out, &used_avx2) == SILQ_S216_OK) ? 1 : 0;
    for (int r = 0; r < 16 && tr_ok; ++r) {
        for (int c = 0; c < 16; ++c) {
            if (mat_out[c * 16 + r] != mat_in[r * 16 + c]) tr_ok = 0;
        }
    }
    if (out_transpose_ok) *out_transpose_ok = tr_ok;

    /* 2-vector Freivalds over GF(2^61 - 1): r^T * Y == (r^T * W_eff) * X_eff */
    uint64_t r1[M], r2[M];
    for (int m = 0; m < M; ++m) {
        r1[m] = 1ULL + (silq_splitmix64(&rng) % (SILQ_GF61_P - 1ULL));
        r2[m] = 1ULL + (silq_splitmix64(&rng) % (SILQ_GF61_P - 1ULL));
    }
    uint64_t rw1[K], rw2[K];
    for (int k = 0; k < K; ++k) {
        const int g = k / 16;
        uint64_t a1 = 0ULL, a2 = 0ULL;
        for (int m = 0; m < M; ++m) {
            const uint64_t we = silq_gf61_from_i64((int64_t)W[m * K + k] * (int64_t)W_sc[m * G + g]);
            a1 = silq_gf61_add(a1, silq_gf61_mul(r1[m], we));
            a2 = silq_gf61_add(a2, silq_gf61_mul(r2[m], we));
        }
        rw1[k] = a1;
        rw2[k] = a2;
    }
    uint64_t rhs1[B], rhs2[B];
    for (int b = 0; b < B; ++b) {
        uint64_t s1 = 0ULL, s2 = 0ULL;
        for (int k = 0; k < K; ++k) {
            const int g = k / 16;
            const uint64_t xe = silq_gf61_from_i64((int64_t)X[b * K + k] * (int64_t)X_sc[b * G + g]);
            s1 = silq_gf61_add(s1, silq_gf61_mul(rw1[k], xe));
            s2 = silq_gf61_add(s2, silq_gf61_mul(rw2[k], xe));
        }
        rhs1[b] = s1;
        rhs2[b] = s2;
    }
    int clean_ok = 1;
    for (int b = 0; b < B; ++b) {
        uint64_t l1 = 0ULL, l2 = 0ULL;
        for (int m = 0; m < M; ++m) {
            const uint64_t ye = silq_gf61_from_i64(Y[m * B + b]);
            l1 = silq_gf61_add(l1, silq_gf61_mul(r1[m], ye));
            l2 = silq_gf61_add(l2, silq_gf61_mul(r2[m], ye));
        }
        if (l1 != rhs1[b] || l2 != rhs2[b]) clean_ok = 0;
    }
    int detected = 0;
    for (int trial = 0; trial < M; ++trial) {
        const int fm = trial;
        const int fb = trial % B;
        const int64_t delta = (trial & 1) ? 1LL : -1LL;
        int mismatch = 0;
        for (int b = 0; b < B; ++b) {
            uint64_t l1 = 0ULL, l2 = 0ULL;
            for (int m = 0; m < M; ++m) {
                const int64_t yv = Y[m * B + b] + ((m == fm && b == fb) ? delta : 0LL);
                const uint64_t ye = silq_gf61_from_i64(yv);
                l1 = silq_gf61_add(l1, silq_gf61_mul(r1[m], ye));
                l2 = silq_gf61_add(l2, silq_gf61_mul(r2[m], ye));
            }
            if (l1 != rhs1[b] || l2 != rhs2[b]) { mismatch = 1; break; }
        }
        if (mismatch) ++detected;
    }
    if (out_clean_ok) *out_clean_ok = clean_ok;
    if (out_detected) *out_detected = detected;
    return (clean_ok == 1 && detected == M && tr_ok == 1 && rc_u129_avx2 == SILQ_S216_ERR_U8_SAT && rc_u129_bw == SILQ_S216_ERR_U8_SAT) ? 0 : -5;
}

/* Exact IEEE FP8 E4M3FN & E5M2 host helpers + H_8 x Had.16.3 CPU KV round-trip selftest */
static float silq_fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b >> 7);
    const uint32_t e = (uint32_t)((b >> 3) & 0xFu);
    const uint32_t m = (uint32_t)(b & 0x7u);
    if (e == 15u && m == 7u) return NAN;
    float val = 0.0f;
    if (e == 0u) {
        val = ldexpf((float)m, -9);
    } else {
        val = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -val : val;
}

static uint8_t silq_f32_to_fp8_e4m3fn_pos(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    float best_err = 1.0e30f;
    uint8_t best = 0u;
    for (uint32_t code = 1u; code <= 0x7Eu; ++code) {
        const float v = silq_fp8_e4m3fn_to_f32((uint8_t)code);
        const float err = fabsf(x - v);
        if (err < best_err || (err == best_err && (code & 1u) == 0u)) {
            best_err = err;
            best = (uint8_t)code;
        }
    }
    return best;
}

static float silq_fp8_e5m2_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b >> 7);
    const uint32_t e = (uint32_t)((b >> 2) & 0x1Fu);
    const uint32_t m = (uint32_t)(b & 0x3u);
    if (e == 31u) return (m == 0u) ? (s ? -INFINITY : INFINITY) : NAN;
    float val = 0.0f;
    if (e == 0u) {
        val = ldexpf((float)m, -16);
    } else {
        val = ldexpf(1.0f + (float)m * 0.25f, (int)e - 15);
    }
    return s ? -val : val;
}

static uint8_t silq_f32_to_fp8_e5m2_pos(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 57344.0f) return 0x7Bu;
    float best_err = 1.0e30f;
    uint8_t best = 0u;
    for (uint32_t code = 1u; code <= 0x7Bu; ++code) {
        const float v = silq_fp8_e5m2_to_f32((uint8_t)code);
        const float err = fabsf(x - v);
        if (err < best_err || (err == best_err && (code & 1u) == 0u)) {
            best_err = err;
            best = (uint8_t)code;
        }
    }
    return best;
}

int silqing_kv_h8_had163_selftest(double* out_max_ortho_err, int* out_pack_bijection_ok) {
    if (out_max_ortho_err) *out_max_ortho_err = 1.0;
    if (out_pack_bijection_ok) *out_pack_bijection_ok = 0;

    /* Build exact 128x128 integer R = (H_8 kron I_16) diag(s) (I_8 kron Had.16.3) diag(d) */
    uint64_t rng = 232100ULL;
    int d_sign[128], s_sign[128];
    for (int i = 0; i < 128; ++i) d_sign[i] = (silq_splitmix64(&rng) & 1ULL) ? 1 : -1;
    rng = 232300ULL;
    for (int i = 0; i < 128; ++i) s_sign[i] = (silq_splitmix64(&rng) & 1ULL) ? 1 : -1;

    static int R_int[128][128];
    for (int r = 0; r < 128; ++r) {
        const int br = r >> 4;
        const int rr = r & 15;
        for (int c = 0; c < 128; ++c) {
            const int bc = c >> 4;
            const int cc = c & 15;
            const int h8 = (__builtin_popcount((unsigned)(br & bc)) & 1) ? -1 : 1;
            const int h16 = ((SILQ_HAD163_ROW_NEG_MASKS[rr] >> cc) & 1u) ? -1 : 1;
            const int val = h8 * s_sign[bc * 16 + rr] * h16 * d_sign[c];
            if (val != 1 && val != -1) return -1;
            R_int[r][c] = val;
        }
    }
    double max_err = 0.0;
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            int dot = 0;
            for (int k = 0; k < 128; ++k) dot += R_int[i][k] * R_int[j][k];
            const int tgt = (i == j) ? 128 : 0;
            if (dot != tgt) return -2;
            const double e = fabs((double)dot / 128.0 - (i == j ? 1.0 : 0.0));
            if (e > max_err) max_err = e;
        }
    }
    if (out_max_ortho_err) *out_max_ortho_err = max_err;

    /* Verify exact 3-bit (48 B/128) & 2-bit (32 B/128) bit-packing bijections + FP8 roundtrip */
    int bij_ok = 1;
    uint8_t q3[128], q2[128], p3[48], p2[32];
    for (int i = 0; i < 128; ++i) {
        q3[i] = (uint8_t)((i * 5 + 3) & 7);
        q2[i] = (uint8_t)((i * 3 + 1) & 3);
    }
    for (int g = 0; g < 16; ++g) {
        uint32_t bits24 = 0u;
        for (int k = 0; k < 8; ++k) bits24 |= ((uint32_t)q3[g * 8 + k] << (3 * k));
        p3[g * 3 + 0] = (uint8_t)(bits24 & 0xFFu);
        p3[g * 3 + 1] = (uint8_t)((bits24 >> 8) & 0xFFu);
        p3[g * 3 + 2] = (uint8_t)((bits24 >> 16) & 0xFFu);
    }
    for (int g = 0; g < 16; ++g) {
        const uint32_t bits24 = (uint32_t)p3[g * 3 + 0] | ((uint32_t)p3[g * 3 + 1] << 8) | ((uint32_t)p3[g * 3 + 2] << 16);
        for (int k = 0; k < 8; ++k) {
            if (((bits24 >> (3 * k)) & 7u) != q3[g * 8 + k]) bij_ok = 0;
        }
    }
    for (int g = 0; g < 32; ++g) {
        p2[g] = (uint8_t)(q2[g * 4 + 0] | (q2[g * 4 + 1] << 2) | (q2[g * 4 + 2] << 4) | (q2[g * 4 + 3] << 6));
    }
    for (int g = 0; g < 32; ++g) {
        for (int k = 0; k < 4; ++k) {
            if (((p2[g] >> (2 * k)) & 3u) != q2[g * 4 + k]) bij_ok = 0;
        }
    }
    /* Verify FP8 positive code roundtrip idempotency + NaN/Inf special encodings */
    for (uint32_t c = 1u; c <= 0x7Eu; ++c) {
        const float v = silq_fp8_e4m3fn_to_f32((uint8_t)c);
        if (silq_f32_to_fp8_e4m3fn_pos(v) != (uint8_t)c) bij_ok = 0;
    }
    if (!isnan(silq_fp8_e4m3fn_to_f32(0x7Fu)) || !isnan(silq_fp8_e4m3fn_to_f32(0xFFu))) bij_ok = 0;
    for (uint32_t c = 1u; c <= 0x7Bu; ++c) {
        const float v = silq_fp8_e5m2_to_f32((uint8_t)c);
        if (silq_f32_to_fp8_e5m2_pos(v) != (uint8_t)c) bij_ok = 0;
    }
    if (!isinf(silq_fp8_e5m2_to_f32(0x7Cu)) || !isnan(silq_fp8_e5m2_to_f32(0x7Du))) bij_ok = 0;
    if (out_pack_bijection_ok) *out_pack_bijection_ok = bij_ok;
    return (bij_ok == 1 && max_err == 0.0) ? 0 : -3;
}

int silqing_avx512_run_selftest(int verbose) {
    uint64_t rng = 0x5185FEEDCAFEBEEFULL;
    int fail = 0;

    /* 1. Verify 3.125 bpw & 4.500 bpw GEMV (0-ULP vs scalar, <= 1e-4 vs FP64, SEC 3/3, DED 3/3) */
    const int gemv_rows = 64;
    const int n_grp128 = SILQ_HIDDEN_SIZE / 128; /* 18 */
    const int n_grp32  = SILQ_HIDDEN_SIZE / 32;  /* 72 */
    float* x_test = (float*)calloc((size_t)SILQ_HIDDEN_SIZE, sizeof(float));
    uint8_t* w3_planes = (uint8_t*)calloc((size_t)gemv_rows * (size_t)n_grp128 * 48u, 1u);
    uint16_t* w3_sc = (uint16_t*)calloc((size_t)gemv_rows * (size_t)n_grp128, sizeof(uint16_t));
    uint64_t* w45_u64 = (uint64_t*)calloc((size_t)gemv_rows * (size_t)n_grp32 * 2u, sizeof(uint64_t));
    uint16_t* w45_sc = (uint16_t*)calloc((size_t)gemv_rows * (size_t)n_grp32, sizeof(uint16_t));
    float* y_avx = (float*)calloc((size_t)gemv_rows, sizeof(float));
    float* y_sca = (float*)calloc((size_t)gemv_rows, sizeof(float));
    float* y_sec = (float*)calloc((size_t)gemv_rows, sizeof(float));
    double* y_fp64 = (double*)calloc((size_t)gemv_rows, sizeof(double));

    /* Full cold-expert FFN buffers (w13: 2304 x 2304, w2: 2304 x 1152) */
    const int ffn_w13_rows = 2 * SILQ_MOE_INTER;
    const int ffn_w2_cols = SILQ_MOE_INTER;
    const int ffn_w2_grp128 = ffn_w2_cols / 128; /* 9 */
    const int ffn_w2_grp32  = ffn_w2_cols / 32;  /* 36 */
    uint8_t*  ffn3_w13 = (uint8_t*)calloc((size_t)ffn_w13_rows * (size_t)n_grp128 * 48u, 1u);
    uint16_t* ffn3_s13 = (uint16_t*)calloc((size_t)ffn_w13_rows * (size_t)n_grp128, sizeof(uint16_t));
    uint8_t*  ffn3_w2  = (uint8_t*)calloc((size_t)SILQ_HIDDEN_SIZE * (size_t)ffn_w2_grp128 * 48u, 1u);
    uint16_t* ffn3_s2  = (uint16_t*)calloc((size_t)SILQ_HIDDEN_SIZE * (size_t)ffn_w2_grp128, sizeof(uint16_t));
    uint64_t* ffn4_w13 = (uint64_t*)calloc((size_t)ffn_w13_rows * (size_t)n_grp32 * 2u, sizeof(uint64_t));
    uint16_t* ffn4_s13 = (uint16_t*)calloc((size_t)ffn_w13_rows * (size_t)n_grp32, sizeof(uint16_t));
    uint64_t* ffn4_w2  = (uint64_t*)calloc((size_t)SILQ_HIDDEN_SIZE * (size_t)ffn_w2_grp32 * 2u, sizeof(uint64_t));
    uint16_t* ffn4_s2  = (uint16_t*)calloc((size_t)SILQ_HIDDEN_SIZE * (size_t)ffn_w2_grp32, sizeof(uint16_t));
    float* y_ffn_1t = (float*)calloc((size_t)SILQ_HIDDEN_SIZE, sizeof(float));
    float* y_ffn_8t = (float*)calloc((size_t)SILQ_HIDDEN_SIZE, sizeof(float));
    float* y_ffn_sec = (float*)calloc((size_t)SILQ_HIDDEN_SIZE, sizeof(float));
    float* y_ffn_ded = (float*)calloc((size_t)SILQ_HIDDEN_SIZE, sizeof(float));

    uint64_t ulp_3125 = 0ULL, ulp_45 = 0ULL, ulp_sec3 = 0ULL, ulp_sec45 = 0ULL;
    uint64_t ulp_ffn3 = 0ULL, ulp_ffn45 = 0ULL, ulp_ffn_sec = 0ULL;
    double fp64_diff_3125 = 0.0, fp64_diff_45 = 0.0;
    SilqingSecdedStats st3 = {0u, 0u, 0}, st45 = {0u, 0u, 0};
    SilqingSecdedStats st3_sec = {0u, 0u, 0}, st3_ded = {0u, 0u, 0};
    SilqingSecdedStats st45_sec = {0u, 0u, 0}, st45_ded = {0u, 0u, 0};
    SilqingSecdedStats st_ffn_sec = {0u, 0u, 0}, st_ffn_ded = {0u, 0u, 0};
    int ded_rc = 0;

    if (!x_test || !w3_planes || !w3_sc || !w45_u64 || !w45_sc ||
        !y_avx || !y_sca || !y_sec || !y_fp64 ||
        !ffn3_w13 || !ffn3_s13 || !ffn3_w2 || !ffn3_s2 ||
        !ffn4_w13 || !ffn4_s13 || !ffn4_w2 || !ffn4_s2 ||
        !y_ffn_1t || !y_ffn_8t || !y_ffn_sec || !y_ffn_ded) {
        fail = 1;
        goto cleanup;
    }

    for (int i = 0; i < SILQ_HIDDEN_SIZE; ++i) x_test[i] = silq_rand_f32(&rng, 0.8f);
    silq_fill_3125_matrix(&rng, gemv_rows, SILQ_HIDDEN_SIZE, w3_planes, w3_sc);
    silq_fill_45_matrix(&rng, gemv_rows, SILQ_HIDDEN_SIZE, w45_u64, w45_sc);

    SilqingActQ22 act;
    silqing_quant_act22_h4_c(x_test, SILQ_HIDDEN_SIZE, &act);

    silqing_avx512_gemv_3125bpw_rows(&act, w3_planes, w3_sc, y_avx, 0, gemv_rows, &st3);
    silqing_scalar_gemv_3125bpw_rows(&act, w3_planes, w3_sc, y_sca, 0, gemv_rows, &st3);
    silqing_fp64_ref_gemv_3125bpw(x_test, w3_planes, w3_sc, y_fp64, gemv_rows, SILQ_HIDDEN_SIZE);
    ulp_3125 = silq_max_ulp_diff(y_avx, y_sca, gemv_rows);
    for (int r = 0; r < gemv_rows; ++r) {
        const double d = fabs((double)y_avx[r] - y_fp64[r]);
        if (d > fp64_diff_3125) fp64_diff_3125 = d;
    }
    if (ulp_3125 != 0ULL || fp64_diff_3125 > 1.0e-4 || st3.sec_repaired != 0u || st3.ded_trapped != 0u) fail = 1;

    /* 3.125 bpw 3/3 SEC + 3/3 DED */
    w3_planes[(size_t)1 * (size_t)n_grp128 * 48u + 0u] ^= (1u << 3);
    w3_planes[(size_t)17 * (size_t)n_grp128 * 48u + 48u + 5u] ^= (1u << 5);
    w3_planes[(size_t)41 * (size_t)n_grp128 * 48u + 2u * 48u + 12u] ^= (1u << 7);
    silqing_avx512_gemv_3125bpw_rows(&act, w3_planes, w3_sc, y_sec, 0, gemv_rows, &st3_sec);
    ulp_sec3 = silq_max_ulp_diff(y_avx, y_sec, gemv_rows);
    if (st3_sec.sec_repaired != 3u || st3_sec.ded_trapped != 0u || st3_sec.safe_halt != 0 || ulp_sec3 != 0ULL) fail = 1;

    /* Flip back the 3 repaired sites in caller's copy or inject 2-bit DED at 3 distinct blocks */
    w3_planes[(size_t)2 * (size_t)n_grp128 * 48u + 0u] ^= 0x05u;
    w3_planes[(size_t)19 * (size_t)n_grp128 * 48u + 48u + 4u] ^= 0x12u;
    w3_planes[(size_t)55 * (size_t)n_grp128 * 48u + 3u * 48u + 8u] ^= 0x28u;
    silqing_avx512_gemv_3125bpw_rows(&act, w3_planes, w3_sc, y_sec, 0, gemv_rows, &st3_ded);
    if (st3_ded.ded_trapped != 3u || st3_ded.safe_halt != 1) fail = 1;

    /* 4.500 bpw GEMV parity + SEC/DED */
    silqing_avx512_gemv_45bpw_rows(&act, w45_u64, w45_sc, y_avx, 0, gemv_rows, &st45);
    silqing_scalar_gemv_45bpw_rows(&act, w45_u64, w45_sc, y_sca, 0, gemv_rows, &st45);
    silqing_fp64_ref_gemv_45bpw(x_test, w45_u64, w45_sc, y_fp64, gemv_rows, SILQ_HIDDEN_SIZE);
    ulp_45 = silq_max_ulp_diff(y_avx, y_sca, gemv_rows);
    for (int r = 0; r < gemv_rows; ++r) {
        const double d = fabs((double)y_avx[r] - y_fp64[r]);
        if (d > fp64_diff_45) fp64_diff_45 = d;
    }
    if (ulp_45 != 0ULL || fp64_diff_45 > 1.0e-4 || st45.sec_repaired != 0u || st45.ded_trapped != 0u) fail = 1;

    w45_u64[(size_t)0 * (size_t)n_grp32 * 2u + 0u] ^= (1ULL << 12);
    w45_u64[(size_t)23 * (size_t)n_grp32 * 2u + 5u] ^= (1ULL << 28);
    w45_u64[(size_t)59 * (size_t)n_grp32 * 2u + 11u] ^= (1ULL << 44);
    silqing_avx512_gemv_45bpw_rows(&act, w45_u64, w45_sc, y_sec, 0, gemv_rows, &st45_sec);
    ulp_sec45 = silq_max_ulp_diff(y_avx, y_sec, gemv_rows);
    if (st45_sec.sec_repaired != 3u || st45_sec.ded_trapped != 0u || st45_sec.safe_halt != 0 || ulp_sec45 != 0ULL) fail = 1;

    w45_u64[(size_t)3 * (size_t)n_grp32 * 2u + 0u] ^= ((1ULL << 4) | (1ULL << 20));
    w45_u64[(size_t)29 * (size_t)n_grp32 * 2u + 7u] ^= ((1ULL << 8) | (1ULL << 36));
    w45_u64[(size_t)61 * (size_t)n_grp32 * 2u + 14u] ^= ((1ULL << 16) | (1ULL << 52));
    silqing_avx512_gemv_45bpw_rows(&act, w45_u64, w45_sc, y_sec, 0, gemv_rows, &st45_ded);
    if (st45_ded.ded_trapped != 3u || st45_ded.safe_halt != 1) fail = 1;

    /* 2. Full cold-expert FFN 1T vs 8T 0-ULP parity (3.125 bpw + 4.5 bpw) + SEC + DED SafeHalt */
    silq_fill_3125_matrix(&rng, ffn_w13_rows, SILQ_HIDDEN_SIZE, ffn3_w13, ffn3_s13);
    silq_fill_3125_matrix(&rng, SILQ_HIDDEN_SIZE, ffn_w2_cols, ffn3_w2, ffn3_s2);
    silq_fill_45_matrix(&rng, ffn_w13_rows, SILQ_HIDDEN_SIZE, ffn4_w13, ffn4_s13);
    silq_fill_45_matrix(&rng, SILQ_HIDDEN_SIZE, ffn_w2_cols, ffn4_w2, ffn4_s2);

    SilqingSecdedStats s1 = {0u, 0u, 0}, s8 = {0u, 0u, 0};
    if (silqing_avx512_run_cold_expert_ffn(x_test, ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, y_ffn_1t, 0, 1, &s1) != 0) fail = 1;
    if (silqing_avx512_run_cold_expert_ffn(x_test, ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, y_ffn_8t, 0, 8, &s8) != 0) fail = 1;
    ulp_ffn3 = silq_max_ulp_diff(y_ffn_1t, y_ffn_8t, SILQ_HIDDEN_SIZE);
    if (ulp_ffn3 != 0ULL || s1.sec_repaired != 0u || s8.sec_repaired != 0u) fail = 1;

    ffn3_w13[12u] ^= (1u << 2);
    ffn3_w2[(size_t)100 * (size_t)ffn_w2_grp128 * 48u + 4u] ^= (1u << 6);
    if (silqing_avx512_run_cold_expert_ffn(x_test, ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, y_ffn_sec, 0, 4, &st_ffn_sec) != 0) fail = 1;
    ulp_ffn_sec = silq_max_ulp_diff(y_ffn_1t, y_ffn_sec, SILQ_HIDDEN_SIZE);
    if (st_ffn_sec.sec_repaired != 2u || st_ffn_sec.ded_trapped != 0u || ulp_ffn_sec != 0ULL) fail = 1;

    ffn3_w13[(size_t)5 * (size_t)n_grp128 * 48u + 2u] ^= 0x09u;
    ded_rc = silqing_avx512_run_cold_expert_ffn(x_test, ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, y_ffn_ded, 0, 4, &st_ffn_ded);
    if (ded_rc == 0 || st_ffn_ded.safe_halt != 1) fail = 1;

    if (silqing_avx512_run_cold_expert_ffn(x_test, ffn4_w13, ffn4_s13, ffn4_w2, ffn4_s2, y_ffn_1t, 1, 1, &s1) != 0) fail = 1;
    if (silqing_avx512_run_cold_expert_ffn(x_test, ffn4_w13, ffn4_s13, ffn4_w2, ffn4_s2, y_ffn_8t, 1, 8, &s8) != 0) fail = 1;
    ulp_ffn45 = silq_max_ulp_diff(y_ffn_1t, y_ffn_8t, SILQ_HIDDEN_SIZE);
    if (ulp_ffn45 != 0ULL || s1.sec_repaired != 0u || s8.sec_repaired != 0u) fail = 1;

    /* 3. V2 Carry-free [1..127] SWAR negation + negative guards + run_cold_batch parity */
    for (int sample = 0; sample < 64; ++sample) {
        uint64_t packed = 0ULL;
        int8_t expected[8];
        for (int b = 0; b < 8; ++b) {
            const int8_t val = (int8_t)(1 + (int)(silq_splitmix64(&rng) % 127ULL));
            expected[b] = (int8_t)(-val);
            packed |= ((uint64_t)(uint8_t)val << (b * 8));
        }
        uint64_t swar_checked = 0ULL;
        if (silqing_swar127_in_domain_u64(packed) != 1) fail = 1;
        if (silqing_swar127_negate_u64_checked(packed, &swar_checked) != 0) fail = 1;
        const uint64_t swar_res = silqing_swar127_negate_u64(packed);
        if (swar_res != swar_checked) fail = 1;
        for (int b = 0; b < 8; ++b) {
            if ((int8_t)((swar_res >> (b * 8)) & 0xFFu) != expected[b]) fail = 1;
        }
    }
    /* Out-of-domain SWAR127 negative controls (0x00 borrow, 0x80 INT8_MIN, 0xFF negative byte) */
    {
        const uint64_t bad_samples[3] = {
            0x0101010101010001ULL,
            0x0101018001010101ULL,
            0x01010101FF010101ULL,
        };
        for (int k = 0; k < 3; ++k) {
            uint64_t bad_out = 0xDEADBEEFULL;
            if (silqing_swar127_in_domain_u64(bad_samples[k]) != 0) fail = 1;
            if (silqing_swar127_negate_u64_checked(bad_samples[k], &bad_out) == 0 || bad_out != 0ULL) fail = 1;
            if (silqing_swar127_negate_u64(bad_samples[k]) != 0ULL) fail = 1;
        }
    }
    SilqingColdJob cj = {ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, 1.0f, 0, 0};
    SilqingSecdedStats c_st = {0u, 0u, 0};
    memset(y_ffn_8t, 0, sizeof(float) * (size_t)SILQ_HIDDEN_SIZE);
    /* Reset bit flip before run_cold_batch test: use ffn4 instead for clean checksum */
    cj.w13_ptr = ffn4_w13; cj.w13_sc = ffn4_s13; cj.w2_ptr = ffn4_w2; cj.w2_sc = ffn4_s2; cj.is_45bpw = 1;
    if (silqing_avx512_run_cold_batch(x_test, 1, 1, &cj, y_ffn_8t, &c_st) != 0) fail = 1;
    if (silq_max_ulp_diff(y_ffn_1t, y_ffn_8t, SILQ_HIDDEN_SIZE) != 0ULL) fail = 1;
    /* Verify run_cold_batch fails closed & zeros output buffer on DED fault (ffn3_w13 still has flipped bit) */
    SilqingColdJob cj_ded = {ffn3_w13, ffn3_s13, ffn3_w2, ffn3_s2, 1.0f, 0, 0};
    SilqingSecdedStats c_st_ded = {0u, 0u, 0};
    for (int i = 0; i < SILQ_HIDDEN_SIZE; ++i) y_ffn_ded[i] = 1.25f;
    if (silqing_avx512_run_cold_batch(x_test, 1, 1, &cj_ded, y_ffn_ded, &c_st_ded) == 0) fail = 1;
    if (c_st_ded.safe_halt != 1 || c_st_ded.ded_trapped == 0u) fail = 1;
    for (int i = 0; i < SILQ_HIDDEN_SIZE; ++i) {
        if (y_ffn_ded[i] != 0.0f) { fail = 1; break; }
    }

    /* 4. Silqing 2.0: u<=128 guard, 16x16 AVX2 transpose, 64/64 GF(2^61-1) Freivalds, & H_8 x Had.16.3 KV */
    int fr_clean_ok = 0, fr_det = 0, fr_tot = 0, u129_rc = 0, tr16_ok = 0;
    if (silqing_s216_run_freivalds_audit(&fr_clean_ok, &fr_det, &fr_tot, &u129_rc, &tr16_ok) != 0) fail = 1;
    double h8_ortho_err = 1.0;
    int kv_bij_ok = 0;
    if (silqing_kv_h8_had163_selftest(&h8_ortho_err, &kv_bij_ok) != 0) fail = 1;
    int isa_avx2 = -1, isa_avx512bw = -1, isa_avx512vnni = -1;
    (void)silqing_s216_cpu_features(&isa_avx2, &isa_avx512bw, &isa_avx512vnni);

    if (verbose) {
        printf("{\"status\":\"%s\",\"ulp_3125\":%llu,\"fp64_diff_3125\":%.3e,"
               "\"ulp_45\":%llu,\"fp64_diff_45\":%.3e,"
               "\"sec3_repaired\":%u,\"sec3_ulp\":%llu,\"ded3_trapped\":%u,"
               "\"sec45_repaired\":%u,\"sec45_ulp\":%llu,\"ded45_trapped\":%u,"
               "\"ffn_1t_8t_ulp_3125\":%llu,\"ffn_1t_8t_ulp_45\":%llu,"
               "\"ffn_sec_ulp\":%llu,\"ffn_ded_rc\":%d,"
               "\"freivalds_clean_ok\":%d,\"freivalds_detected\":%d,\"freivalds_total\":%d,"
               "\"u129_guard_rc\":%d,\"transpose_16x16_ok\":%d,"
               "\"kv_h8_had163_ortho_err\":%.3e,\"kv_pack_bijection_ok\":%d,"
               "\"cpu_features\":{\"avx2\":%d,\"avx512bw\":%d,\"avx512vnni\":%d}}\n",
               fail == 0 ? "PASS" : "FAIL",
               (unsigned long long)ulp_3125, fp64_diff_3125,
               (unsigned long long)ulp_45, fp64_diff_45,
               st3_sec.sec_repaired, (unsigned long long)ulp_sec3, st3_ded.ded_trapped,
               st45_sec.sec_repaired, (unsigned long long)ulp_sec45, st45_ded.ded_trapped,
               (unsigned long long)ulp_ffn3, (unsigned long long)ulp_ffn45,
               (unsigned long long)ulp_ffn_sec, ded_rc,
               fr_clean_ok, fr_det, fr_tot, u129_rc, tr16_ok,
               h8_ortho_err, kv_bij_ok,
               isa_avx2, isa_avx512bw, isa_avx512vnni);
    }

cleanup:
    free(x_test); free(w3_planes); free(w3_sc); free(w45_u64); free(w45_sc);
    free(y_avx); free(y_sca); free(y_sec); free(y_fp64);
    free(ffn3_w13); free(ffn3_s13); free(ffn3_w2); free(ffn3_s2);
    free(ffn4_w13); free(ffn4_s13); free(ffn4_w2); free(ffn4_s2);
    free(y_ffn_1t); free(y_ffn_8t); free(y_ffn_sec); free(y_ffn_ded);
    return fail;
}

#ifdef __cplusplus
}
#endif

#ifndef SILQING_AVX512_LIB
int main(int argc, char** argv) {
    int self_test = 0;
    int verbose = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--self-test") == 0) {
            self_test = 1;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            verbose = 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (!self_test && argc == 1) self_test = 1;
    return silqing_avx512_run_selftest(verbose) == 0 ? 0 : 1;
}
#endif
