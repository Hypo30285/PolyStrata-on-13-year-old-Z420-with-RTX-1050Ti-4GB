// include/strata/kernels/cpu/kq_avx1.hpp - the AVX1 router dot for older CPUs (from the Strata_Dirigo fork).
//
// bf16_rows_dot_multi (kq_avx2.cpp) is compiled with -mavx2 and uses instructions an AVX-only CPU does
// not have (`vpmovzxwd`, `vfmadd`), so an AVX-only host cannot call it at all.  This is the same
// arithmetic on AVX1 instructions: 8 float lanes per token, one weight stream per row shared by all
// `nt` tokens, one horizontal sum per (row, token).  AVX1 has no FMA, so the multiply and the add stay
// separate; it has no 256-bit integer ops, so the bf16 -> f32 widening runs in 128-bit halves.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Mirrors bf16_rows_dot_multi's arithmetic (same accumulation shape, mul+add instead of FMA).
/// Requires cols % 8 == 0 and nt <= 8, exactly like the AVX2 kernel it stands in for.
void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

/// Runtime toggle for the AVX1 fused/multi-token K-quant / Q8_0 expert kernels (default true; GEN key kq128=0|1).
bool kq128_enabled() noexcept;
void set_kq128_enabled(bool on) noexcept;

/// Bit-exact AVX1 (SSE4.2 + AVX, no AVX2/FMA) fused Gate+Up and multi-token K-quant expert rows (Q6_K = 14).
bool kq128_gu_supported(int ggml_type) noexcept;
void kq128_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1);

/// Bit-exact AVX1 2-row tiled and multi-token Q8_0 (type = 8) down expert rows.
bool kq128_down_supported(int ggml_type) noexcept;
void kq128_down_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                     float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
