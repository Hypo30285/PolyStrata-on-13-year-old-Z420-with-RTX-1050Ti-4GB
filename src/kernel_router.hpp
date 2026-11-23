// src/kernel_router.hpp - Zero-Copy Mapped Pinned GPU-to-CPU MoE Router Handoff
//
// Architectural Boundary (Trail Decision):
//   - ik_llama.cpp owns models that fit 100% in VRAM (<= 23 GB on 1x Quadro P6000).
//   - strata-poly is strictly the out-of-core hybrid engine for MoE models that exceed available VRAM.
//
// In strata-poly's hybrid out-of-core execution regime, the per-layer GPU-to-CPU router handoff stays intact,
// replacing blocking cudaMemcpy router readbacks and host-side softmax/top-k with a zero-copy mapped pinned host
// buffer (cudaHostAllocMapped | cudaHostAllocWriteCombined). The GPU router kernel writes the top-8 expert IDs,
// normalized weights, and token hidden states directly into write-combined pinned host memory over PCIe 3.0 x16,
// allowing CpuExpertPool (24 threads, -march=ivybridge -mavx -mf16c) to stream-load the top-8 IDs via SSE4.1
// MOVNTDQA (_mm_stream_load_si128) and compute cold DDR3 experts concurrently with the P6000's hot-expert and
// shared-expert pass.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__SSE4_1__) || defined(__AVX__) || defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <smmintrin.h>
#endif

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strata::router {

constexpr float kRouterMinWeightSum = 6.103515625e-5f; // 2^-14, matches Qwen35::route

inline bool zero_copy_router_enabled(bool gpu_route_ok = true, bool dump = false) noexcept {
    return gpu_route_ok && !dump;
}

// Host-side SSE4.1 MOVNTDQA (_mm_stream_load_si128) burst reader for Write-Combined (cudaHostAllocWriteCombined)
// zero-copy mapped router top-k buffers. Pulls 64-byte cache lines through the x86 streaming load buffer without
// uncached scalar read penalties on Ivy Bridge Xeon E5-2697 v2.
inline void read_wc_topk_handoff(const int32_t* wc_ids,
                                 const float* wc_weights,
                                 int32_t* dst_ids,
                                 float* dst_weights,
                                 int n_used) noexcept {
#if defined(__SSE4_1__) || defined(__AVX__)
    int k = 0;
    if (((reinterpret_cast<std::uintptr_t>(wc_ids) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(wc_weights) & 15u) == 0u)) {
        for (; k + 4 <= n_used; k += 4) {
            const __m128i vi = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_ids + k)));
            const __m128i vw = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_weights + k)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_ids + k), vi);
            _mm_storeu_ps(dst_weights + k, _mm_castsi128_ps(vw));
        }
    }
    for (; k < n_used; ++k) {
        dst_ids[k] = wc_ids[k];
        dst_weights[k] = wc_weights[k];
    }
#else
    std::memcpy(dst_ids, wc_ids, static_cast<std::size_t>(n_used) * sizeof(int32_t));
    std::memcpy(dst_weights, wc_weights, static_cast<std::size_t>(n_used) * sizeof(float));
#endif
}

inline void stream_load_wc_floats(float* dst, const float* wc_src, std::size_t count) noexcept {
#if defined(__SSE4_1__) || defined(__AVX__)
    std::size_t i = 0;
    if ((reinterpret_cast<std::uintptr_t>(wc_src) & 15u) == 0u) {
        for (; i + 16 <= count; i += 16) {
            const __m128i v0 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i + 0)));
            const __m128i v1 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i + 4)));
            const __m128i v2 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i + 8)));
            const __m128i v3 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i + 12)));
            _mm_storeu_ps(dst + i + 0, _mm_castsi128_ps(v0));
            _mm_storeu_ps(dst + i + 4, _mm_castsi128_ps(v1));
            _mm_storeu_ps(dst + i + 8, _mm_castsi128_ps(v2));
            _mm_storeu_ps(dst + i + 12, _mm_castsi128_ps(v3));
        }
        for (; i + 4 <= count; i += 4) {
            const __m128i v0 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i)));
            _mm_storeu_ps(dst + i, _mm_castsi128_ps(v0));
        }
    }
    for (; i < count; ++i) dst[i] = wc_src[i];
#else
    std::memcpy(dst, wc_src, count * sizeof(float));
#endif
}

inline void stream_load_wc_ints(int32_t* dst, const int32_t* wc_src, std::size_t count) noexcept {
#if defined(__SSE4_1__) || defined(__AVX__)
    std::size_t i = 0;
    if ((reinterpret_cast<std::uintptr_t>(wc_src) & 15u) == 0u) {
        for (; i + 4 <= count; i += 4) {
            const __m128i v0 = _mm_stream_load_si128(
                const_cast<__m128i*>(reinterpret_cast<const __m128i*>(wc_src + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v0);
        }
    }
    for (; i < count; ++i) dst[i] = wc_src[i];
#else
    std::memcpy(dst, wc_src, count * sizeof(int32_t));
#endif
}

void launch_gpu_router_topk_zero_copy(const float* d_logits,
                                      int32_t* d_zc_topk_indices,
                                      float* d_zc_topk_weights,
                                      const float* d_x,
                                      float* d_zc_x,
                                      int n_tokens,
                                      int n_expert,
                                      int n_used,
                                      int n_embd,
                                      void* stream);

void launch_gpu_router_topk(const float* d_logits,
                            int32_t* d_topk_indices,
                            float* d_topk_weights,
                            int n_tokens,
                            int n_expert,
                            int n_used,
                            void* stream);

#if defined(__CUDACC__)

// Fused Zero-Copy GPU Router Top-K + Write-Combined Hidden-State Handoff Kernel:
// - Blocks [0, router_blocks): 1 warp (32 lanes) per token row; 4 warps (128 threads) per block.
//   Computes Qwen35::route() fp64-accumulated softmax + greedy top-k selection with lowest-expert-index tie-breaking
//   and writes the top-k expert IDs and normalized weights directly to the zero-copy mapped pinned host buffer
//   (cudaHostAllocMapped | cudaHostAllocWriteCombined).
// - Blocks [router_blocks, router_blocks + x_blocks): streams d_x (n_tokens * n_embd floats) via 128-bit float4
//   writes directly into the zero-copy mapped pinned host buffer d_zc_x so CpuExpertPool (24 threads) can immediately
//   quantize and compute cold DDR3 experts without a separate copy2 kernel launch or blocking cudaMemcpy readback.
template <int MAX_EXPERTS_PER_LANE = 8>
__global__ void __launch_bounds__(128)
gpu_route_qwen35_topk_zero_copy_kernel(const float* __restrict__ d_logits,
                                       int32_t* __restrict__ d_zc_topk_indices,
                                       float* __restrict__ d_zc_topk_weights,
                                       const float* __restrict__ d_x,
                                       float* __restrict__ d_zc_x,
                                       int n_tokens,
                                       int n_expert,
                                       int n_used,
                                       int router_blocks,
                                       int x_vec4_count) {
    if (int(blockIdx.x) >= router_blocks) {
        if (d_x != nullptr && d_zc_x != nullptr) {
            const int copy_block = int(blockIdx.x) - router_blocks;
            const int idx4 = copy_block * int(blockDim.x) + int(threadIdx.x);
            if (idx4 < x_vec4_count) {
                reinterpret_cast<float4*>(d_zc_x)[idx4] = __ldg(reinterpret_cast<const float4*>(d_x) + idx4);
            }
        }
        return;
    }

    constexpr int WARP_SIZE = 32;
    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) / WARP_SIZE;
    const int lane = int(threadIdx.x) % WARP_SIZE;
    if (warp_id >= n_tokens) return;

    const float* __restrict__ row = d_logits + std::size_t(warp_id) * std::size_t(n_expert);
    float p[MAX_EXPERTS_PER_LANE];
    float mx = -3.402823466e+38f;

#pragma unroll
    for (int r = 0; r < MAX_EXPERTS_PER_LANE; ++r) {
        const int e = lane + WARP_SIZE * r;
        if (e < n_expert) {
            const float v = __ldg(row + e);
            p[r] = v;
            if (v > mx) mx = v;
        } else {
            p[r] = -3.402823466e+38f;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, mx, offset);
        if (other > mx) mx = other;
    }

    double local_sum = 0.0;
#pragma unroll
    for (int r = 0; r < MAX_EXPERTS_PER_LANE; ++r) {
        const int e = lane + WARP_SIZE * r;
        if (e < n_expert) {
            const float ev = expf(p[r] - mx);
            p[r] = ev;
            local_sum += double(ev);
        } else {
            p[r] = -1.0f;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    }

    const float inv = float(1.0 / local_sum);
    int32_t picked_id = 0;
    float picked_w = 0.0f;
    float weight_sum = 0.0f;

    for (int k = 0; k < n_used; ++k) {
        float best_p = -1.0f;
        int best_e = n_expert;
#pragma unroll
        for (int r = 0; r < MAX_EXPERTS_PER_LANE; ++r) {
            const int e = lane + WARP_SIZE * r;
            if (e < n_expert) {
                const float vp = p[r];
                if (vp > best_p || (vp == best_p && e < best_e)) {
                    best_p = vp;
                    best_e = e;
                }
            }
        }

#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float other_p = __shfl_xor_sync(0xffffffffu, best_p, offset);
            const int other_e = __shfl_xor_sync(0xffffffffu, best_e, offset);
            if (other_p > best_p || (other_p == best_p && other_e < best_e)) {
                best_p = other_p;
                best_e = other_e;
            }
        }

        const float wk = best_p * inv;
        weight_sum += wk;
        if (lane == k) {
            picked_id = best_e;
            picked_w = wk;
        }
        if ((best_e % WARP_SIZE) == lane) {
            const int r_win = best_e / WARP_SIZE;
#pragma unroll
            for (int r = 0; r < MAX_EXPERTS_PER_LANE; ++r) {
                if (r == r_win) p[r] = -1.0f;
            }
        }
    }

    const float denom = fmaxf(weight_sum, kRouterMinWeightSum);
    if (lane < n_used) {
        const std::size_t out_idx = std::size_t(warp_id) * std::size_t(n_used) + std::size_t(lane);
        d_zc_topk_indices[out_idx] = picked_id;
        d_zc_topk_weights[out_idx] = picked_w / denom;
    }
}

#endif // defined(__CUDACC__)

} // namespace strata::router
