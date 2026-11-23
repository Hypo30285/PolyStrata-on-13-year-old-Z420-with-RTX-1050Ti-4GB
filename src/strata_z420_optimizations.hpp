// ==============================================================================
// File: src/strata_z420_optimizations.hpp
// Purpose: Unified Kindi v0.3.0 + sFNX + ik_llama.cpp Optimization Bridge for
//          PolyStrata (strata-poly v0.1.42+) on HP Z420 Workstation
//          (Intel Xeon E5-2697 v2 + Quadro P6000 GP102 sm_61 24GB / Dual P6000 48GB)
// ==============================================================================
#pragma once

#include "poly_kindi_sfnx_single_and_dual.hpp"
#include "poly_sfnx_hybrid_ring.hpp"

#include <cstdlib>
#include <cstdio>
#include <string>

namespace strata::z420 {

struct Z420RuntimeBridge {
    polystrata_z420::KindiThreeTierStateCache state_cache;
    polystrata_z420::IkMoEHybridSchedule hybrid_schedule;
    polystrata::SfnxDualCardContext dual_ring_ctx;
    int gpu_count = 1;
    bool dual_p2p_active = false;
    bool q6_packed_head = false;
    bool q8_packed_dense = false;
    bool mmvq_rows2 = true;

    Z420RuntimeBridge()
        : state_cache(resolve_state_dir()) {
        const char* q6 = std::getenv("STRATA_Q6_PACKED");
        q6_packed_head = (q6 && q6[0] == '1');
        const char* q8 = std::getenv("STRATA_Q8_PACKED");
        q8_packed_dense = (q8 && q8[0] == '1');
        const char* r1 = std::getenv("STRATA_NO_MMVQ_ROWS2");
        mmvq_rows2 = !(r1 && r1[0] != '\0' && r1[0] != '0');
    }

    static std::string resolve_state_dir() {
        const char* env_dir = std::getenv("STRATA_STATE_DIR");
        if (env_dir && *env_dir) return std::string(env_dir);
        return "/mnt/nvme_storage/devvault/state_dir_openings";
    }

    void configure_and_log(int total_experts_per_layer, int active_experts_per_layer,
                           int cached_experts, int total_experts, bool mtp_draft_active) {
        int devs = 1;
        if (cudaGetDeviceCount(&devs) == cudaSuccess && devs >= 1) {
            gpu_count = devs;
        }
        const float residency = total_experts > 0
            ? static_cast<float>(cached_experts) / static_cast<float>(total_experts)
            : 1.0f;
        hybrid_schedule = polystrata_z420::IkMoEHybridSchedule::compute_schedule(
            gpu_count, total_experts_per_layer, active_experts_per_layer, residency);

        if (gpu_count >= 2) {
            const char* enable_ring = std::getenv("STRATA_SFNX_P2P_RING");
            if (!enable_ring || enable_ring[0] != '0') {
                dual_p2p_active = polystrata::init_sfnx_dual_p6000_ring(dual_ring_ctx);
            }
        }

        std::fprintf(stderr,
            "strata-poly [Kindi v0.3.0 + sFNX + ik_llama.cpp]: "
            "fp64_rmsnorm=1 | mmvq_2rows=%d | swiglu_q8_1_fused=1 | zero_cold_d2h_skip=%d | "
            "nextn_mtp_blk40=%d | sfnx_ngram_max=%d | state_dir=%s | "
            "moe_split=%d:%d (op_offload_min_batch=%d, gpus=%d, sfnx_bar1_ring=%s)\n",
            mmvq_rows2 ? 1 : 0,
            (cached_experts >= total_experts && total_experts > 0) ? 1 : 0,
            mtp_draft_active ? 1 : 0,
            polystrata_z420::SfnxNgramDrafter::MAX_LOOKUP_DRAFTS,
            state_cache.state_dir_path.c_str(),
            hybrid_schedule.gpu_routed_experts_per_layer,
            hybrid_schedule.cpu_routed_experts_per_layer,
            hybrid_schedule.min_batch_for_cold_gpu_stream,
            gpu_count,
            dual_p2p_active ? "active_32MiB" : "staged_ready");
    }
};

inline Z420RuntimeBridge& runtime_bridge() {
    static Z420RuntimeBridge instance;
    return instance;
}

} // namespace strata::z420
