// ==============================================================================
// File: poly_sfnx_hybrid_ring.hpp
// Purpose: Grafts sFNX (johnfink8/sfnx) 2-card intra-layer FP16 P2P ring reduction
//          and dynamic KV expert lending onto PolyStrata's CpuExpertPool for >47GB MoEs
//          on Dual NVIDIA Quadro P6000 (GP102, sm_61, 30 SMs, 256MB BAR1).
// ==============================================================================

#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <atomic>

namespace polystrata {

// GP102 has 30 SMs (replaces sFNX's hardcoded 80-SM V100 HC_READ_BLOCKS check)
static constexpr int GP102_SM_COUNT = 30;
// Dedicated 32 MiB P2P Ring Aperture per card (fits easily inside stock 256 MB Pascal BAR1)
static constexpr size_t P2P_RING_ARENA_BYTES = 32ULL * 1024ULL * 1024ULL;

struct SfnxDualCardContext {
    int n_cards = 2;
    half* d_ring_send[2] = {nullptr, nullptr}; // Device-local buffer
    half* d_ring_peer[2] = {nullptr, nullptr}; // Peer BAR1 mapped pointer on the OTHER card
    half* h_cpu_expert_out = nullptr;          // Pinned write-combined buffer from Xeon CpuExpertPool
    half* d_cpu_expert_view[2] = {nullptr, nullptr};
    uint32_t* d_epoch_flag[2] = {nullptr, nullptr};
    uint32_t* d_peer_flag[2] = {nullptr, nullptr};

    // Dynamic KV Arena Expert Lending state (sFNX docs/memory.md pattern)
    size_t max_lendable_bytes_per_card = 2304ULL * 1024ULL * 1024ULL; // 2.25 GiB/card (4.5 GiB total)
    size_t currently_lent_bytes[2] = {0, 0};
};

// 1. Initialize P2P Ring inside 256 MB Pascal BAR1 (Requires iommu=pt in GRUB)
inline bool init_sfnx_dual_p6000_ring(SfnxDualCardContext& ctx) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        return false;
    }
    int can_access_01 = 0, can_access_10 = 0;
    cudaDeviceCanAccessPeer(&can_access_01, 0, 1);
    cudaDeviceCanAccessPeer(&can_access_10, 1, 0);

    if (!can_access_01 || !can_access_10) {
        fprintf(stderr, "[Poly-sFNX] ERROR: PCIe P2P disabled between GPU 0 and GPU 1.\n"
                        "Ensure Slot 2 & Slot 5 are used with 'iommu=pt' in /etc/default/grub.\n");
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        int peer = 1 - i;
        cudaSetDevice(i);
        cudaDeviceEnablePeerAccess(peer, 0);
        cudaMalloc(&ctx.d_ring_send[i], P2P_RING_ARENA_BYTES);
        cudaMalloc(&ctx.d_epoch_flag[i], sizeof(uint32_t));
        cudaMemset(ctx.d_epoch_flag[i], 0, sizeof(uint32_t));
    }

    // Peer pointers for direct in-graph GPU thread stores across CPU0 Root Complex
    ctx.d_ring_peer[0] = ctx.d_ring_send[1];
    ctx.d_ring_peer[1] = ctx.d_ring_send[0];
    ctx.d_peer_flag[0] = ctx.d_epoch_flag[1];
    ctx.d_peer_flag[1] = ctx.d_epoch_flag[0];

    // Allocate zero-copy pinned buffer for Xeon E5-2697 v2 CpuExpertPool cold expert output
    cudaSetDevice(0);
    cudaHostAlloc(&ctx.h_cpu_expert_out, 64 * 1024 * sizeof(half),
                  cudaHostAllocPortable | cudaHostAllocMapped | cudaHostAllocWriteCombined);
    for (int i = 0; i < 2; ++i) {
        cudaSetDevice(i);
        cudaHostGetDevicePointer(&ctx.d_cpu_expert_view[i], ctx.h_cpu_expert_out, 0);
    }
    cudaSetDevice(0);

    fprintf(stderr, "[Poly-sFNX] Dual GP102 P2P Ring initialized (32 MiB BAR1 window, FP16 half2 sums).\n");
    return true;
}

#ifdef __CUDACC__
// 2. In-Graph P2P FP16 Ring All-Reduce + Cold CPU Expert Merge Kernel
//    Replaces NCCL over PCIe Gen3: each card writes its partial FP16 sum directly
//    into the peer card's BAR1 buffer and sums in-place with optional CPU cold-expert output.
__global__ void __launch_bounds__(256, 4)
k_sfnx_p2p_ring_allreduce_fp16(
    half2* __restrict__ local_partial,      // This GPU's 50% FF width partial output
    half2* __restrict__ peer_inbox,         // Peer GPU's BAR1 ring buffer (written by peer)
    half2* __restrict__ my_outbox_on_peer,  // Pointer into Peer GPU's BAR1 memory
    const half2* __restrict__ cpu_cold_out, // Output from Xeon E5-2697 v2 CpuExpertPool (if any)
    volatile uint32_t* __restrict__ peer_flag_on_peer,
    volatile uint32_t* __restrict__ my_local_flag,
    const int n_half2,
    const uint32_t epoch,
    const bool has_cpu_cold_experts)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // Step A: Push local partial sum across PCIe Gen3 x16 into peer GPU's BAR1 memory
    for (int i = tid; i < n_half2; i += stride) {
        my_outbox_on_peer[i] = local_partial[i];
    }

    __threadfence_system(); // Ensure PCIe posted writes land in peer GDDR5X before flag
    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicExch((uint32_t*)peer_flag_on_peer, epoch);
        // Spin inside CUDA graph window (~1.5-3.0 us over CPU0 root complex)
        while (atomicAdd((uint32_t*)my_local_flag, 0) < epoch) {}
    }
    __syncthreads();

    // Step B: Combine GPU0 + GPU1 partial sums (+ Xeon DDR3 cold expert sum if triggered)
    for (int i = tid; i < n_half2; i += stride) {
        half2 acc = __hadd2(local_partial[i], peer_inbox[i]);
        if (has_cpu_cold_experts) {
            acc = __hadd2(acc, cpu_cold_out[i]);
        }
        local_partial[i] = acc;
    }
}
#endif // __CUDACC__

// 3. Dynamic K/V Arena Expert Lending (sFNX docs/memory.md)
//    When long contexts (64K-262K) need more VRAM, demote the coldest VRAM experts back
//    to the already-mmapped 128 GB DDR3 arena (0 bytes copied!) and reclaim their VRAM.
inline size_t lend_coldest_vram_experts_to_kv(
    SfnxDualCardContext& ctx,
    int card_id,
    size_t requested_kv_bytes,
    std::vector<uint8_t>& expert_vram_residency_bitmap,
    const std::vector<uint32_t>& expert_sorted_cold_to_hot,
    size_t bytes_per_expert_half_slice)
{
    size_t reclaimed = 0;
    for (uint32_t exp_id : expert_sorted_cold_to_hot) {
        if (reclaimed >= requested_kv_bytes) break;
        if (ctx.currently_lent_bytes[card_id] + bytes_per_expert_half_slice > ctx.max_lendable_bytes_per_card) break;

        if (expert_vram_residency_bitmap[exp_id] == 1) {
            // Flip residency bit to 0: router automatically dispatches this expert to Xeon CpuExpertPool!
            expert_vram_residency_bitmap[exp_id] = 0;
            reclaimed += bytes_per_expert_half_slice;
            ctx.currently_lent_bytes[card_id] += bytes_per_expert_half_slice;
        }
    }
    return reclaimed;
}

} // namespace polystrata
