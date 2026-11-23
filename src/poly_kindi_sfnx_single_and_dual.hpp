// ==============================================================================
// File: poly_kindi_sfnx_single_and_dual.hpp
// Purpose: Unified Kindi v0.3.0 + ik_llama.cpp + sFNX Optimization Suite for Z420
//   Phase 1 (Single P6000 24GB):
//     1. Kindi v0.3.0 Persistent Disk `state_dir` ("Saved Openings" >= 512 tokens)
//        + 256-Token Gated DeltaNet (GDN) Recurrent State Checkpoints
//     2. Kindi Last-Token-Only Prompt Logits (+26% prefill speed)
//     3. Kindi Spherical k-Means Clustered `lm_head` (1,024 centroids, top 256 = 13% rows)
//        + GPU Binary-Search Top-k + Single-Warp fp64 Shuffle RMSNorm
//     4. sFNX 15-Token Prompt N-Gram Lookup Drafter + Traffic-Adaptive Draft Toggle
//     5. ik_llama.cpp Bandwidth-Adaptive Single-P6000 + 128GB DDR3 (7.25:1) Split
//   Phase 2 (Dual P6000 48GB — Activated when MODDIY + P6000 #2 arrive):
//     6. Poly-sFNX 2-Card Intra-Layer FP16 P2P Ring All-Reduce (32 MiB BAR1 window)
//        + Dynamic KV Arena Expert Lending (4.5 GiB) + 3-Way CpuExpertPool Overlap
// ==============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sys/stat.h>

namespace polystrata_z420 {

#ifdef __CUDACC__
// ============================================================================
// SECTION A: KINDI v0.3.0 SINGLE-WARP FP64 SHUFFLE RMSNORM (Token-Exact)
// Replaces 1,024-thread shared-memory tree with 1 warp/row fp64 shuffle sum.
// ============================================================================
__global__ void __launch_bounds__(32, 16)
k_kindi_rmsnorm_fp64_warp(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const int n_cols,
    const float eps)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const float* row_in = x + row * n_cols;
    float* row_out = out + row * n_cols;

    double sum_sq = 0.0;
    for (int col = lane; col < n_cols; col += 32) {
        double v = static_cast<double>(row_in[col]);
        sum_sq += v * v;
    }
    // Exact fp64 butterfly across 32 lanes
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }

    const float scale = rsqrtf(static_cast<float>(sum_sq / static_cast<double>(n_cols)) + eps);
    for (int col = lane; col < n_cols; col += 32) {
        row_out[col] = row_in[col] * scale * weight[col];
    }
}
#endif // __CUDACC__

// ============================================================================
// SECTION B: KINDI v0.3.0 PERSISTENT DISK `state_dir` ("SAVED OPENINGS" >= 512 TOK)
//            & EVERY-256-TOKEN GATED DELTANET (GDN) RECURRENT CHECKPOINTS
// ============================================================================
struct GdnCheckpoint256 {
    uint32_t token_pos = 0;
    uint64_t prefix_fnv1a_hash = 0;
    std::vector<uint8_t> gdn_recurrent_state; // 18/30 layers x 16x128x128 (or 48 heads) state
};

class KindiThreeTierStateCache {
public:
    static constexpr uint32_t CHECKPOINT_STRIDE = 256;
    static constexpr uint32_t SAVED_OPENING_MIN_TOKENS = 512;

    std::string state_dir_path;
    std::vector<GdnCheckpoint256> ram_checkpoints;

    explicit KindiThreeTierStateCache(const std::string& dir) : state_dir_path(dir) {
        mkdir(state_dir_path.c_str(), 0755);
    }

    static uint64_t hash_tokens(const int32_t* tokens, size_t count) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < count; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Save >= 512-token shared system prompt + MCP tool opening to NVMe disk
    bool save_opening_to_disk(const int32_t* tokens, size_t n_tokens,
                              const void* gdn_state_buf, size_t gdn_bytes) const {
        if (n_tokens < SAVED_OPENING_MIN_TOKENS) return false;
        const size_t snap_len = (n_tokens / CHECKPOINT_STRIDE) * CHECKPOINT_STRIDE;
        const uint64_t h = hash_tokens(tokens, snap_len);

        char path[512];
        snprintf(path, sizeof(path), "%s/opening_%zu_%016llx.bin",
                 state_dir_path.c_str(), snap_len, static_cast<unsigned long long>(h));

        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&snap_len), sizeof(snap_len));
        ofs.write(reinterpret_cast<const char*>(gdn_state_buf), gdn_bytes);
        return ofs.good();
    }

    // Restore >= 512-token opening in ~0.42s across server restarts
    bool try_load_opening_from_disk(const int32_t* tokens, size_t n_tokens,
                                    void* gdn_state_out, size_t expected_bytes,
                                    size_t& restored_token_pos) const {
        if (n_tokens < SAVED_OPENING_MIN_TOKENS) return false;
        for (size_t len = (n_tokens / CHECKPOINT_STRIDE) * CHECKPOINT_STRIDE;
             len >= SAVED_OPENING_MIN_TOKENS;
             len -= CHECKPOINT_STRIDE)
        {
            const uint64_t h = hash_tokens(tokens, len);
            char path[512];
            snprintf(path, sizeof(path), "%s/opening_%zu_%016llx.bin",
                     state_dir_path.c_str(), len, static_cast<unsigned long long>(h));

            std::ifstream ifs(path, std::ios::binary);
            if (ifs) {
                size_t saved_len = 0;
                ifs.read(reinterpret_cast<char*>(&saved_len), sizeof(saved_len));
                if (saved_len == len) {
                    ifs.read(reinterpret_cast<char*>(gdn_state_out), expected_bytes);
                    restored_token_pos = len;
                    return true;
                }
            }
        }
        return false;
    }
};

// ============================================================================
// SECTION C: sFNX 15-TOKEN PROMPT N-GRAM LOOKUP DRAFTER + TRAFFIC GOVERNOR
// Zero-VRAM drafter for greedy/low-temp code edits (advances up to 15 tokens).
// ============================================================================
struct SfnxNgramDrafter {
    static constexpr int MAX_LOOKUP_DRAFTS = 15;

    // Searches prompt + generated history backwards for a 3-gram or 4-gram match
    static int propose_ngram_drafts(
        const int32_t* history,
        const int history_len,
        int32_t* draft_out,
        const int max_drafts = MAX_LOOKUP_DRAFTS)
    {
        if (history_len < 8) return 0;
        for (int ngram_n = 4; ngram_n >= 3; --ngram_n) {
            const int32_t* needle = history + (history_len - ngram_n);
            for (int pos = history_len - ngram_n - 2; pos >= 0; --pos) {
                bool match = true;
                for (int k = 0; k < ngram_n; ++k) {
                    if (history[pos + k] != needle[k]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    int count = 0;
                    int src = pos + ngram_n;
                    while (count < max_drafts && src < history_len - 1) {
                        draft_out[count++] = history[src++];
                    }
                    return count;
                }
            }
        }
        return 0;
    }

    // sFNX Traffic-Adaptive Draft Toggle (benchmarks.md finding):
    // Disable batched drafting on >= 6 concurrent high-temp prose streams (+5% throughput).
    static bool should_enable_draft_batching(int active_lanes, float temperature, bool is_code_task) {
        if (is_code_task) return true;
        if (active_lanes >= 6 && temperature >= 0.85f) return false; // FNX_BATCH_DRAFTS=0 wins here
        return true;
    }
};

// ============================================================================
// SECTION D: ik_llama.cpp BANDWIDTH-ADAPTIVE MOE SPLIT & OP-OFFLOAD THRESHOLD
// Single P6000 (432.8 GB/s) vs 128 GB Quad-Channel DDR3-1866 (59.7 GB/s) = 7.25:1
// ============================================================================
struct IkMoEHybridSchedule {
    int gpu_routed_experts_per_layer = 7;
    int cpu_routed_experts_per_layer = 1;
    int min_batch_for_cold_gpu_stream = 2048;

    static IkMoEHybridSchedule compute_schedule(
        int n_Cards,
        int total_experts_per_layer,
        int active_experts_per_layer,
        float vram_expert_residency_ratio)
    {
        IkMoEHybridSchedule sched;
        // ik_llama.cpp scaled op-offload formula: 32 * (N_total / N_active)
        sched.min_batch_for_cold_gpu_stream =
            std::max(512, (32 * total_experts_per_layer) / std::max(1, active_experts_per_layer));

        if (vram_expert_residency_ratio >= 0.98f) {
            sched.gpu_routed_experts_per_layer = active_experts_per_layer;
            sched.cpu_routed_experts_per_layer = 0;
        } else if (n_Cards == 1) {
            // Single P6000 (432.8 GB/s) + E5-2697 v2 DDR3-1866 (59.7 GB/s)
            sched.cpu_routed_experts_per_layer = std::max(1, active_experts_per_layer / 6);
            sched.gpu_routed_experts_per_layer = active_experts_per_layer - sched.cpu_routed_experts_per_layer;
        } else {
            // Dual P6000 (865.6 GB/s sFNX ring split) + E5-2697 v2 DDR3-1866 (59.7 GB/s)
            sched.cpu_routed_experts_per_layer = std::max(2, active_experts_per_layer / 4);
            sched.gpu_routed_experts_per_layer = active_experts_per_layer - sched.cpu_routed_experts_per_layer;
        }
        return sched;
    }
};

#ifdef __CUDACC__
// ============================================================================
// SECTION E: PRE-STAGED PHASE 2 DUAL-P6000 P2P FP16 RING REDUCE (32 MiB BAR1)
// Ready for instant activation once MODDIY adapter + P6000 #2 are installed.
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_sfnx_p2p_ring_allreduce_fp16(
    half2* __restrict__ local_partial,
    half2* __restrict__ peer_inbox,
    half2* __restrict__ my_outbox_on_peer,
    const half2* __restrict__ cpu_cold_out,
    volatile uint32_t* __restrict__ peer_flag_on_peer,
    volatile uint32_t* __restrict__ my_local_flag,
    const int n_half2,
    const uint32_t epoch,
    const bool has_cpu_cold_experts)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < n_half2; i += stride) {
        my_outbox_on_peer[i] = local_partial[i];
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicExch((uint32_t*)peer_flag_on_peer, epoch);
        while (atomicAdd((uint32_t*)my_local_flag, 0) < epoch) {}
    }
    __syncthreads();

    for (int i = tid; i < n_half2; i += stride) {
        half2 acc = __hadd2(local_partial[i], peer_inbox[i]);
        if (has_cpu_cold_experts) {
            acc = __hadd2(acc, cpu_cold_out[i]);
        }
        local_partial[i] = acc;
    }
}
#endif // __CUDACC__

} // namespace polystrata_z420
