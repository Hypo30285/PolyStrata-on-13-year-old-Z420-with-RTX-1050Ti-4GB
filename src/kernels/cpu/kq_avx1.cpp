// src/kernels/cpu/kq_avx1.cpp - the AVX1 router dot for older CPUs (see kq_avx1.hpp).  From rwkeyes' Strata_Dirigo
// fork (MIT), its AVX1 floor.
//
// Measured on the hardware this exists for (Xeon E5-2665, 2x8 cores, AVX only) for one layer's router
// [512 experts x 5120 embeddings]: the scalar std::fma fallback it replaces took 362 ms/layer, a scalar
// mul+add 4.9 ms, and this kernel 2.6 ms - 137x, with no extra memory (the weights stay bf16).
//
// Compiled for AVX (/arch:AVX, -mavx; CMakeLists.txt sets that per source); it is only ever called behind
// cpu_avx1_ok(), so no CPU that lacks AVX can reach it.
#include "strata/kernels/cpu/kq_avx1.hpp"

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(__AVX__)
#error "kq_avx1.cpp must be compiled with AVX enabled (see the per-source flags in CMakeLists.txt)"
#endif

#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;

std::atomic<int> g_kq128_state{-1};   // -1: uninitialized (reads STRATA_NO_KQ128), 0: off, 1: on

// 8 floats -> one float, the same reduction order the AVX2 kernel's hsum_float_8 uses.
inline float hsum_float_8_avx1(__m256 v) {
    __m128 res = _mm256_extractf128_ps(v, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(v));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// fp16 -> fp32 bit-exact via hardware F16C when compiled with -mf16c (fallback to software if not).
inline float h2f_avx1(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
#else
    const uint32_t sign = (uint32_t) (u >> 15) & 1u;
    uint32_t exp = (u >> 10) & 0x1Fu, man = u & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

// 8 bf16 -> 8 f32: a bf16 is the top half of its f32, so widen in 128-bit halves (AVX1 has no
// 256-bit integer ops) and shift each 32-bit lane into the high half.
inline __m256 bf16x8_to_f32x8_avx1(const uint16_t* p) {
    const __m128i v = _mm_loadu_si128((const __m128i*) p);
    const __m128i z = _mm_setzero_si128();
    const __m128 lo = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(v, z), 16));
    const __m128 hi = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(v, z), 16));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

alignas(16) constexpr uint8_t k_scale_shuffle_128[128] = {
     0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15
};

inline __m128i get_scale_shuffle_avx1(int i) {
    return _mm_loadu_si128((const __m128i*) k_scale_shuffle_128 + i);
}

// Single-token fused Gate+Up Q6_K x Q8_K row pair: loads y[i].qs and y[i].bsums ONCE per block and computes
// both gate row r and up row r simultaneously with the exact integer and FP32 instructions of ggml_vec_dot_q6_K_q8_K.
inline void q6k_gu_row_1tok_avx1(const block_q6_K* xg, const block_q6_K* xu, const block_q8_K* y, int nb,
                                 float& out_g, float& out_u) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m12 = _mm_set1_epi8(12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m128i m48 = _mm_set1_epi8(48);
    const __m128i mn64 = _mm_set1_epi8(-64);

    __m256 acc_g = _mm256_setzero_ps();
    __m256 acc_u = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        const float dg = yd * h2f_avx1(xg[i].d);
        const float du = yd * h2f_avx1(xu[i].d);

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*) y[i].bsums);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*) y[i].bsums + 1);

        const __m128i scales_g = _mm_loadu_si128((const __m128i*) xg[i].scales);
        const __m128i q8sclsub_g0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, _mm_cvtepi8_epi16(scales_g)), 5);
        const __m128i q8sclsub_g1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, _mm_cvtepi8_epi16(_mm_bsrli_si128(scales_g, 8))), 5);

        const __m128i scales_u = _mm_loadu_si128((const __m128i*) xu[i].scales);
        const __m128i q8sclsub_u0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, _mm_cvtepi8_epi16(scales_u)), 5);
        const __m128i q8sclsub_u1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, _mm_cvtepi8_epi16(_mm_bsrli_si128(scales_u, 8))), 5);

        __m128i sumi_g0 = _mm_setzero_si128(), sumi_g1 = _mm_setzero_si128();
        __m128i sumi_u0 = _mm_setzero_si128(), sumi_u1 = _mm_setzero_si128();

        const uint8_t* q4g = xg[i].ql;
        const uint8_t* qhg = xg[i].qh;
        const uint8_t* q4u = xu[i].ql;
        const uint8_t* qhu = xu[i].qh;
        const int8_t*  q8  = y[i].qs;

        int is = 0;
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m128i q8_0 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*) q8); q8 += 16;

            const __m128i sh0 = get_scale_shuffle_avx1(is + 0);
            const __m128i sh1 = get_scale_shuffle_avx1(is + 1);
            const __m128i sh2 = get_scale_shuffle_avx1(is + 2);
            const __m128i sh3 = get_scale_shuffle_avx1(is + 3);
            is += 4;

            // Gate half-block
            {
                const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*) qhg); qhg += 16;
                const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*) qhg); qhg += 16;
                const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*) q4g); q4g += 16;
                const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*) q4g); q4g += 16;
                const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*) q4g); q4g += 16;
                const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*) q4g); q4g += 16;

                const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4));
                const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4));
                const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m12), 2));
                const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m12), 2));
                const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), _mm_and_si128(q4bitsH_0, m48));
                const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), _mm_and_si128(q4bitsH_1, m48));
                const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_0, mn64), 2));
                const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_1, mn64), 2));

                const __m128i sc0 = _mm_shuffle_epi8(scales_g, sh0);
                const __m128i sc1 = _mm_shuffle_epi8(scales_g, sh1);
                const __m128i sc2 = _mm_shuffle_epi8(scales_g, sh2);
                const __m128i sc3 = _mm_shuffle_epi8(scales_g, sh3);

                const __m128i p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc0), _mm_maddubs_epi16(q4_0, q8_0));
                const __m128i p16_1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc0, 8)), _mm_maddubs_epi16(q4_1, q8_1));
                const __m128i p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc1), _mm_maddubs_epi16(q4_2, q8_2));
                const __m128i p16_3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc1, 8)), _mm_maddubs_epi16(q4_3, q8_3));
                const __m128i p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc2), _mm_maddubs_epi16(q4_4, q8_4));
                const __m128i p16_5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc2, 8)), _mm_maddubs_epi16(q4_5, q8_5));
                const __m128i p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc3), _mm_maddubs_epi16(q4_6, q8_6));
                const __m128i p16_7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc3, 8)), _mm_maddubs_epi16(q4_7, q8_7));

                sumi_g0 = _mm_add_epi32(sumi_g0, _mm_add_epi32(p16_0, p16_2));
                sumi_g1 = _mm_add_epi32(sumi_g1, _mm_add_epi32(p16_1, p16_3));
                sumi_g0 = _mm_add_epi32(sumi_g0, _mm_add_epi32(p16_4, p16_6));
                sumi_g1 = _mm_add_epi32(sumi_g1, _mm_add_epi32(p16_5, p16_7));
            }
            // Up half-block
            {
                const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*) qhu); qhu += 16;
                const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*) qhu); qhu += 16;
                const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*) q4u); q4u += 16;
                const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*) q4u); q4u += 16;
                const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*) q4u); q4u += 16;
                const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*) q4u); q4u += 16;

                const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4));
                const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4));
                const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m12), 2));
                const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m12), 2));
                const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), _mm_and_si128(q4bitsH_0, m48));
                const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), _mm_and_si128(q4bitsH_1, m48));
                const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_0, mn64), 2));
                const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_1, mn64), 2));

                const __m128i sc0 = _mm_shuffle_epi8(scales_u, sh0);
                const __m128i sc1 = _mm_shuffle_epi8(scales_u, sh1);
                const __m128i sc2 = _mm_shuffle_epi8(scales_u, sh2);
                const __m128i sc3 = _mm_shuffle_epi8(scales_u, sh3);

                const __m128i p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc0), _mm_maddubs_epi16(q4_0, q8_0));
                const __m128i p16_1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc0, 8)), _mm_maddubs_epi16(q4_1, q8_1));
                const __m128i p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc1), _mm_maddubs_epi16(q4_2, q8_2));
                const __m128i p16_3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc1, 8)), _mm_maddubs_epi16(q4_3, q8_3));
                const __m128i p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc2), _mm_maddubs_epi16(q4_4, q8_4));
                const __m128i p16_5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc2, 8)), _mm_maddubs_epi16(q4_5, q8_5));
                const __m128i p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(sc3), _mm_maddubs_epi16(q4_6, q8_6));
                const __m128i p16_7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(sc3, 8)), _mm_maddubs_epi16(q4_7, q8_7));

                sumi_u0 = _mm_add_epi32(sumi_u0, _mm_add_epi32(p16_0, p16_2));
                sumi_u1 = _mm_add_epi32(sumi_u1, _mm_add_epi32(p16_1, p16_3));
                sumi_u0 = _mm_add_epi32(sumi_u0, _mm_add_epi32(p16_4, p16_6));
                sumi_u1 = _mm_add_epi32(sumi_u1, _mm_add_epi32(p16_5, p16_7));
            }
        }

        sumi_g0 = _mm_sub_epi32(sumi_g0, q8sclsub_g0);
        sumi_g1 = _mm_sub_epi32(sumi_g1, q8sclsub_g1);
        acc_g = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(MM256_SET_M128I(sumi_g1, sumi_g0))), acc_g);

        sumi_u0 = _mm_sub_epi32(sumi_u0, q8sclsub_u0);
        sumi_u1 = _mm_sub_epi32(sumi_u1, q8sclsub_u1);
        acc_u = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(MM256_SET_M128I(sumi_u1, sumi_u0))), acc_u);
    }

    out_g = hsum_float_8_avx1(acc_g);
    out_u = hsum_float_8_avx1(acc_u);
}

// Zero-spill compile-time unrolled multi-token Q6_K x Q8_K dot product (NT = 2, 3, 4):
// Unpacks 64 weights (4 XMM registers) + 4 scale vectors (4 XMM registers) at a time while keeping
// sumi_0[0..NT-1] and sumi_1[0..NT-1] in hardware XMM registers (total <= 14 XMM registers, zero stack spills).
template <int NT>
inline void q6k_dot_nt_avx1(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m12 = _mm_set1_epi8(12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m128i m48 = _mm_set1_epi8(48);
    const __m128i mn64 = _mm_set1_epi8(-64);

    __m256 acc[NT];
    #pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float xd = h2f_avx1(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);

        __m128i sumi_0[NT], sumi_1[NT];
        #pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) {
            sumi_0[t] = _mm_setzero_si128();
            sumi_1[t] = _mm_setzero_si128();
        }

        const uint8_t* q4 = x[i].ql;
        const uint8_t* qh = x[i].qh;
        int is = 0;

        for (int j = 0; j < QK_K / 128; ++j) {
            const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*) qh); qh += 16;
            const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*) qh); qh += 16;
            const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*) q4); q4 += 16;
            const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*) q4); q4 += 16;
            const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*) q4); q4 += 16;
            const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*) q4); q4 += 16;

            {
                const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4));
                const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4));
                const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m12), 2));
                const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m12), 2));

                const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle_avx1(is + 0));
                const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle_avx1(is + 1));
                const __m128i sc16_0 = _mm_cvtepi8_epi16(scale_0);
                const __m128i sc16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_0, 8));
                const __m128i sc16_2 = _mm_cvtepi8_epi16(scale_1);
                const __m128i sc16_3 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_1, 8));

                #pragma GCC unroll 4
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + j * 128;
                    const __m128i p16_0 = _mm_madd_epi16(sc16_0, _mm_maddubs_epi16(q4_0, _mm_loadu_si128((const __m128i*) (q8 +  0))));
                    const __m128i p16_1 = _mm_madd_epi16(sc16_1, _mm_maddubs_epi16(q4_1, _mm_loadu_si128((const __m128i*) (q8 + 16))));
                    const __m128i p16_2 = _mm_madd_epi16(sc16_2, _mm_maddubs_epi16(q4_2, _mm_loadu_si128((const __m128i*) (q8 + 32))));
                    const __m128i p16_3 = _mm_madd_epi16(sc16_3, _mm_maddubs_epi16(q4_3, _mm_loadu_si128((const __m128i*) (q8 + 48))));
                    sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_add_epi32(p16_0, p16_2));
                    sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_add_epi32(p16_1, p16_3));
                }
            }
            {
                const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), _mm_and_si128(q4bitsH_0, m48));
                const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), _mm_and_si128(q4bitsH_1, m48));
                const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_0, mn64), 2));
                const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_1, mn64), 2));

                const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle_avx1(is + 2));
                const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle_avx1(is + 3));
                const __m128i sc16_4 = _mm_cvtepi8_epi16(scale_2);
                const __m128i sc16_5 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_2, 8));
                const __m128i sc16_6 = _mm_cvtepi8_epi16(scale_3);
                const __m128i sc16_7 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_3, 8));
                is += 4;

                #pragma GCC unroll 4
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + j * 128;
                    const __m128i p16_4 = _mm_madd_epi16(sc16_4, _mm_maddubs_epi16(q4_4, _mm_loadu_si128((const __m128i*) (q8 +  64))));
                    const __m128i p16_5 = _mm_madd_epi16(sc16_5, _mm_maddubs_epi16(q4_5, _mm_loadu_si128((const __m128i*) (q8 +  80))));
                    const __m128i p16_6 = _mm_madd_epi16(sc16_6, _mm_maddubs_epi16(q4_6, _mm_loadu_si128((const __m128i*) (q8 +  96))));
                    const __m128i p16_7 = _mm_madd_epi16(sc16_7, _mm_maddubs_epi16(q4_7, _mm_loadu_si128((const __m128i*) (q8 + 112))));
                    sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_add_epi32(p16_4, p16_6));
                    sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_add_epi32(p16_5, p16_7));
                }
            }
        }

        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));

        #pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*) y->bsums);
            const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*) y->bsums + 1);
            const __m128i q8sclsub_0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
            const __m128i q8sclsub_1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);
            const __m128i s0 = _mm_sub_epi32(sumi_0[t], q8sclsub_0);
            const __m128i s1 = _mm_sub_epi32(sumi_1[t], q8sclsub_1);
            const __m256i sumi = MM256_SET_M128I(s1, s0);
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc[t]);
        }
    }

    #pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8_avx1(acc[t]);
}

inline void q6k_dot_multi_avx1(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    switch (nt) {
        case 2: q6k_dot_nt_avx1<2>(x, nb, act, res); return;
        case 3: q6k_dot_nt_avx1<3>(x, nb, act, res); return;
        case 4: q6k_dot_nt_avx1<4>(x, nb, act, res); return;
        default: break;
    }
    int t0 = 0;
    for (; t0 + 4 <= nt; t0 += 4) q6k_dot_nt_avx1<4>(x, nb, act + t0, res + t0);
    const int rem = nt - t0;
    if (rem == 3) q6k_dot_nt_avx1<3>(x, nb, act + t0, res + t0);
    else if (rem == 2) q6k_dot_nt_avx1<2>(x, nb, act + t0, res + t0);
    else if (rem == 1) q6k_dot_nt_avx1<1>(x, nb, act + t0, res + t0);
}

inline __m128i mul_add_epi8_sse_avx1(const __m128i x, const __m128i y) {
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    return _mm_maddubs_epi16(ax, sy);
}

inline __m256 mul_sum_i8_quad_float_avx1(const __m128i x_1_0, const __m128i x_1_1, const __m128i x_2_0, const __m128i x_2_1,
                                         const __m128i y_1_0, const __m128i y_1_1, const __m128i y_2_0, const __m128i y_2_1) {
    const __m128i mone = _mm_set1_epi16(1);
    const __m128i p16_1_0 = mul_add_epi8_sse_avx1(x_1_0, y_1_0);
    const __m128i p16_1_1 = mul_add_epi8_sse_avx1(x_1_1, y_1_1);
    const __m128i p16_2_0 = mul_add_epi8_sse_avx1(x_2_0, y_2_0);
    const __m128i p16_2_1 = mul_add_epi8_sse_avx1(x_2_1, y_2_1);
    const __m128i p_1_0 = _mm_madd_epi16(p16_1_0, mone);
    const __m128i p_1_1 = _mm_madd_epi16(p16_1_1, mone);
    const __m128i p_2_0 = _mm_madd_epi16(p16_2_0, mone);
    const __m128i p_2_1 = _mm_madd_epi16(p16_2_1, mone);
    const __m128i p_1 = _mm_add_epi32(p_1_0, p_1_1);
    const __m128i p_2 = _mm_add_epi32(p_2_0, p_2_1);
    return _mm256_cvtepi32_ps(MM256_SET_M128I(p_2, p_1));
}

// Single-token 2-row tiled Q8_0 x Q8_0 dot product: loads y[ib..ib+1].qs once per 2 weight rows and pre-reads yd[ib].
// Bit-exact against ggml_vec_dot_q8_0_q8_0 (__AVX__).
inline void q8_0_2rows_1tok_avx1(const block_q8_0* x0, const block_q8_0* x1, const block_q8_0* y, const float* yd,
                                 int nb, float& out0, float& out1) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i qy_1_0 = _mm_loadu_si128((const __m128i*) y[ib].qs);
        const __m128i qy_1_1 = _mm_loadu_si128((const __m128i*) y[ib].qs + 1);
        const __m128i qy_2_0 = _mm_loadu_si128((const __m128i*) y[ib + 1].qs);
        const __m128i qy_2_1 = _mm_loadu_si128((const __m128i*) y[ib + 1].qs + 1);
        const float yd0 = yd[ib], yd1 = yd[ib + 1];

        {
            const __m128i qx_1_0 = _mm_loadu_si128((const __m128i*) x0[ib].qs);
            const __m128i qx_1_1 = _mm_loadu_si128((const __m128i*) x0[ib].qs + 1);
            const __m128i qx_2_0 = _mm_loadu_si128((const __m128i*) x0[ib + 1].qs);
            const __m128i qx_2_1 = _mm_loadu_si128((const __m128i*) x0[ib + 1].qs + 1);
            const __m256 p = mul_sum_i8_quad_float_avx1(qx_1_0, qx_1_1, qx_2_0, qx_2_1, qy_1_0, qy_1_1, qy_2_0, qy_2_1);
            const __m256 deltas = _mm256_set_m128(_mm_set1_ps(h2f_avx1(x0[ib + 1].d) * yd1),
                                                  _mm_set1_ps(h2f_avx1(x0[ib].d) * yd0));
            acc0 = _mm256_add_ps(_mm256_mul_ps(deltas, p), acc0);
        }
        {
            const __m128i qx_1_0 = _mm_loadu_si128((const __m128i*) x1[ib].qs);
            const __m128i qx_1_1 = _mm_loadu_si128((const __m128i*) x1[ib].qs + 1);
            const __m128i qx_2_0 = _mm_loadu_si128((const __m128i*) x1[ib + 1].qs);
            const __m128i qx_2_1 = _mm_loadu_si128((const __m128i*) x1[ib + 1].qs + 1);
            const __m256 p = mul_sum_i8_quad_float_avx1(qx_1_0, qx_1_1, qx_2_0, qx_2_1, qy_1_0, qy_1_1, qy_2_0, qy_2_1);
            const __m256 deltas = _mm256_set_m128(_mm_set1_ps(h2f_avx1(x1[ib + 1].d) * yd1),
                                                  _mm_set1_ps(h2f_avx1(x1[ib].d) * yd0));
            acc1 = _mm256_add_ps(_mm256_mul_ps(deltas, p), acc1);
        }
    }
    float s0 = hsum_float_8_avx1(acc0);
    float s1 = hsum_float_8_avx1(acc1);
    for (; ib < nb; ++ib) {
        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < QK8_0; ++j) {
            sumi0 += x0[ib].qs[j] * y[ib].qs[j];
            sumi1 += x1[ib].qs[j] * y[ib].qs[j];
        }
        s0 += sumi0 * (h2f_avx1(x0[ib].d) * yd[ib]);
        s1 += sumi1 * (h2f_avx1(x1[ib].d) * yd[ib]);
    }
    out0 = s0;
    out1 = s1;
}

template <int NT>
inline void q8_0_dot_nt_avx1(const block_q8_0* x, int nb, const void* const* hq, const float yd[MAXT][64], float* res) {
    const __m128i mone = _mm_set1_epi16(1);
    __m256 acc[NT];
    #pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i qx_1_0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m128i qx_1_1 = _mm_loadu_si128((const __m128i*) x[ib].qs + 1);
        const __m128i qx_2_0 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs);
        const __m128i qx_2_1 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs + 1);

        const __m128i ax_1_0 = _mm_sign_epi8(qx_1_0, qx_1_0);
        const __m128i ax_1_1 = _mm_sign_epi8(qx_1_1, qx_1_1);
        const __m128i ax_2_0 = _mm_sign_epi8(qx_2_0, qx_2_0);
        const __m128i ax_2_1 = _mm_sign_epi8(qx_2_1, qx_2_1);

        const float xd0 = h2f_avx1(x[ib].d);
        const float xd1 = h2f_avx1(x[ib + 1].d);

        #pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) hq[t];
            const __m128i qy_1_0 = _mm_loadu_si128((const __m128i*) y[ib].qs);
            const __m128i qy_1_1 = _mm_loadu_si128((const __m128i*) y[ib].qs + 1);
            const __m128i qy_2_0 = _mm_loadu_si128((const __m128i*) y[ib + 1].qs);
            const __m128i qy_2_1 = _mm_loadu_si128((const __m128i*) y[ib + 1].qs + 1);

            const __m128i p16_1_0 = _mm_maddubs_epi16(ax_1_0, _mm_sign_epi8(qy_1_0, qx_1_0));
            const __m128i p16_1_1 = _mm_maddubs_epi16(ax_1_1, _mm_sign_epi8(qy_1_1, qx_1_1));
            const __m128i p16_2_0 = _mm_maddubs_epi16(ax_2_0, _mm_sign_epi8(qy_2_0, qx_2_0));
            const __m128i p16_2_1 = _mm_maddubs_epi16(ax_2_1, _mm_sign_epi8(qy_2_1, qx_2_1));

            const __m128i p_1 = _mm_add_epi32(_mm_madd_epi16(p16_1_0, mone), _mm_madd_epi16(p16_1_1, mone));
            const __m128i p_2 = _mm_add_epi32(_mm_madd_epi16(p16_2_0, mone), _mm_madd_epi16(p16_2_1, mone));
            const __m256 p = _mm256_cvtepi32_ps(MM256_SET_M128I(p_2, p_1));
            const __m256 deltas = _mm256_set_m128(_mm_set1_ps(xd1 * yd[t][ib + 1]),
                                                  _mm_set1_ps(xd0 * yd[t][ib]));
            acc[t] = _mm256_add_ps(_mm256_mul_ps(deltas, p), acc[t]);
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        float s = hsum_float_8_avx1(acc[t]);
        const block_q8_0* y = (const block_q8_0*) hq[t];
        for (int b = ib; b < nb; ++b) {
            int sumi = 0;
            for (int j = 0; j < QK8_0; ++j) sumi += x[b].qs[j] * y[b].qs[j];
            s += sumi * (h2f_avx1(x[b].d) * yd[t][b]);
        }
        res[t] = s;
    }
}

inline void q8_0_dot_multi_avx1(const block_q8_0* x, int nb, const void* const* hq, const float yd[MAXT][64], int nt,
                                float* res) {
    switch (nt) {
        case 2: q8_0_dot_nt_avx1<2>(x, nb, hq, yd, res); return;
        case 3: q8_0_dot_nt_avx1<3>(x, nb, hq, yd, res); return;
        case 4: q8_0_dot_nt_avx1<4>(x, nb, hq, yd, res); return;
        default: q8_0_dot_nt_avx1<1>(x, nb, hq, yd, res); return;
    }
}

}  // namespace

bool kq128_enabled() noexcept {
    int st = g_kq128_state.load(std::memory_order_relaxed);
    if (st < 0) {
        const char* v = std::getenv("STRATA_NO_KQ128");
        st = (v != nullptr && std::atoi(v) != 0) ? 0 : 1;
        g_kq128_state.store(st, std::memory_order_relaxed);
    }
    return st != 0;
}

void set_kq128_enabled(bool on) noexcept {
    g_kq128_state.store(on ? 1 : 0, std::memory_order_relaxed);
}

bool kq128_gu_supported(int ggml_type) noexcept {
    return ggml_type == (int) GGML_TYPE_Q6_K;
}

bool kq128_down_supported(int ggml_type) noexcept {
    return ggml_type == (int) GGML_TYPE_Q8_0;
}

void kq128_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (type != (int) GGML_TYPE_Q6_K) return;
    const int nb = n / QK_K;
    if (nt == 1) {
        const block_q8_K* y = (const block_q8_K*) act[0];
        for (int r = r0; r < r1; ++r) {
            float g = 0.f, u = 0.f;
            q6k_gu_row_1tok_avx1((const block_q6_K*) (blob + (size_t) r * gu_row),
                                 (const block_q6_K*) (blob + up_off + (size_t) r * gu_row),
                                 y, nb, g, u);
            ff[0][r] = (g / (1.f + std::exp(-g))) * u;
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            q6k_dot_multi_avx1((const block_q6_K*) (blob + (size_t) r * gu_row), nb, act + t0, m, g);
            q6k_dot_multi_avx1((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, act + t0, m, u);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq128_down_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                     float* const* out, int r0, int r1) {
    if (type != (int) GGML_TYPE_Q8_0) return;
    const int nb = n / QK8_0;
    if (nb > 64) return;
    if (nt == 1) {
        const block_q8_0* y = (const block_q8_0*) hq[0];
        float yd[64];
        for (int ib = 0; ib < nb; ++ib) yd[ib] = h2f_avx1(y[ib].d);
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float s0 = 0.f, s1 = 0.f;
            q8_0_2rows_1tok_avx1((const block_q8_0*) (w + (size_t) r * row_bytes),
                                 (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes),
                                 y, yd, nb, s0, s1);
            out[0][r]     = s0;
            out[0][r + 1] = s1;
        }
        if (r < r1) {
            float s = 0.f;
            q8_0_dot_multi_avx1((const block_q8_0*) (w + (size_t) r * row_bytes), nb, hq,
                                reinterpret_cast<const float(*)[64]>(yd), 1, &s);
            out[0][r] = s;
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float yd[MAXT][64];
        for (int t = 0; t < m; ++t) {
            const block_q8_0* y = (const block_q8_0*) hq[t0 + t];
            for (int ib = 0; ib < nb; ++ib) yd[t][ib] = h2f_avx1(y[ib].d);
        }
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            q8_0_dot_multi_avx1((const block_q8_0*) (w + (size_t) r * row_bytes), nb, hq + t0, yd, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    // each row is read once for all `nt` (<= 8) tokens, exactly as the AVX2 kernel does
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 wf = bf16x8_to_f32x8_avx1(wr + c);
            for (int t = 0; t < nt; ++t) {
                const __m256 xv = _mm256_loadu_ps(x + (size_t) t * (size_t) cols + c);
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(wf, xv));   // no FMA on AVX1: mul, then add
            }
        }
        for (int t = 0; t < nt; ++t) {
            float s = hsum_float_8_avx1(acc[t]);
            for (; c < cols; ++c) {                                      // cols % 8 != 0 tail (cols % 8 == 0 today)
                const uint32_t bits = (uint32_t) wr[c] << 16;
                float wf; std::memcpy(&wf, &bits, sizeof wf);
                s += wf * x[(size_t) t * (size_t) cols + c];
            }
            out[(size_t) t * (size_t) rows + r] = s;
        }
    }
}

}  // namespace strata::kernels::cpu
