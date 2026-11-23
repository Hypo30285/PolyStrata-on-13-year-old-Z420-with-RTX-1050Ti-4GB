#!/usr/bin/env bash
# ==============================================================================
# PolyStrata (strata-poly v0.1.42+) Out-of-Core Hybrid MoE Engine Build & Bench
# Hardware: HP Z420 Workstation | Xeon E5-2697 v2 (12C/24T Ivy Bridge-EP, AVX+F16C)
#           Quadro P6000 24GB (GP102, sm_61, Slot 2 PCIe 3.0 x16, 185W cap)
# Architectural Role (Trail Decision in src/kernel_router.hpp):
#   - ik_llama.cpp owns models that fit 100% in VRAM (<= 23 GB on 1x P6000).
#   - strata-poly is strictly the out-of-core hybrid engine for MoE models that
#     exceed available VRAM.
# Optimizations:
#   1. Zero-Copy Mapped Pinned Router Handoff (cudaHostAllocMapped | cudaHostAllocWriteCombined)
#      with SSE4.1 MOVNTDQA (_mm_stream_load_si128) burst reads in src/kernel_router.hpp
#   2. Concurrent CpuExpertPool (24 threads, -march=ivybridge -mavx -mf16c) cold DDR3 expert
#      execution overlapping with P6000 hot-expert + shared-expert pass
#   3. Out-of-Core Operating Regime Benchmarks on P6000:
#      - Regime A: --vram-reserve-mib 8192  (16 GB usable VRAM -> ~30% expert spill to DDR3)
#      - Regime B: --vram-reserve-mib 12288 (12 GB usable VRAM -> ~50% expert spill to DDR3)
# ==============================================================================
set -euo pipefail

export PATH="/mnt/nvme_storage/ai_projects/polystrata/.toolchain/bin:/mnt/nvme_storage/ai_projects/polystrata/.toolchain/lib/python3.12/site-packages/cmake/data/bin:$PATH"

POLY_ROOT="/mnt/nvme_storage/ai_projects/polystrata"
BUILD_DIR="${POLY_ROOT}/build-poly"
ENGINE_BIN="${POLY_ROOT}/engine-poly/strata-poly"
MODEL_DIR="/mnt/nvme_storage/ai_projects/strata_models/ornith-APEX-I-QUALITY"
P6000_BASE_GGUF="${MODEL_DIR}/Ornith-1.5-35B-A3B-APEX-MTP-P6000-Optimum.gguf"
P6000_Q6K_GGUF="${MODEL_DIR}/Ornith-1.5-35B-A3B-Q6_K-MTP-P6000-Optimum.gguf"
PACK_SRC="/mnt/nvme_storage/ai_projects/PolyStrata-data/packs/ornith-apex-i-quality"
PACK_DST="/mnt/nvme_storage/ai_projects/PolyStrata-data/packs/ornith-p6000-q6k-optimum"
BENCH_LOG="/home/tom/projects/PolyStrata_Z420/bench/strata_poly_out_of_core_zero_copy_3pass.log"

mkdir -p "${PACK_DST}"
ln -sfn "${P6000_BASE_GGUF}" "${P6000_Q6K_GGUF}"
cp -f "${PACK_SRC}/expert-profile.txt" "${PACK_DST}/expert-profile.txt"
cp -f "${PACK_SRC}/ornith_hot_experts_pascal_q4_dp4a.bin" "${PACK_DST}/ornith_hot_experts_pascal_q4_dp4a.bin"
ln -sfn "${PACK_SRC}/tokenizer" "${PACK_DST}/tokenizer"
cp -f "/home/tom/projects/PolyStrata_Z420/strata-ornith-p6000-optimum.json" "/mnt/nvme_storage/ai_projects/PolyStrata-data/profiles/strata-ornith-p6000-optimum.json" 2>/dev/null || true

echo "=== [1/3] Compiling native strata-poly (-j 24, Ivy Bridge AVX+F16C + CUDA sm_61) ==="
cmake --build "${BUILD_DIR}" --target strata-poly -j 24
cp -f "${BUILD_DIR}/strata-poly" "${ENGINE_BIN}"
ls -lh "${ENGINE_BIN}"

echo "=== [2/3] Verifying startup pack & model registry ==="
"${ENGINE_BIN}" --check-startup-pack --pascal-q4-pack "${PACK_DST}/ornith_hot_experts_pascal_q4_dp4a.bin"

TOKENS_508=$(python3 -c 'base=[151644,872,198]+[3838,374,264,1196,4226,13,358,1079,311,15460,279,8256,315,7985,6865,304,4226,13]*30; toks=base[:504]+[151645,198,151644,77091]; assert len(toks)==508; print(",".join(map(str,toks)))')

echo "=== [3/3] Running Out-of-Core 3-Pass strata-poly Benchmarks (Regime A: 8192 MiB Reserve | Regime B: 12288 MiB Reserve) ==="
: > "${BENCH_LOG}"

for reserve in 8192 12288; do
    echo "================================================================================" | tee -a "${BENCH_LOG}"
    echo "=== OUT-OF-CORE REGIME: --vram-reserve-mib ${reserve} ===" | tee -a "${BENCH_LOG}"
    echo "================================================================================" | tee -a "${BENCH_LOG}"
    for pass in 1 2 3; do
        echo "--- REGIME ${reserve} MiB | PASS ${pass}/3 ---" | tee -a "${BENCH_LOG}"
        SMI_TMP="/tmp/strata_smi_${reserve}_pass_${pass}.txt"
        : > "${SMI_TMP}"
        nvidia-smi --query-gpu=power.draw,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 250 > "${SMI_TMP}" 2>/dev/null &
        SMI_PID=$!
        "${ENGINE_BIN}" \
            --model "${P6000_Q6K_GGUF}" \
            --max-context 32768 \
            --expert-profile "${PACK_DST}/expert-profile.txt" \
            --pascal-q4-pack "${PACK_DST}/ornith_hot_experts_pascal_q4_dp4a.bin" \
            --threads 24 \
            --window 8 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib "${reserve}" \
            --tokens "${TOKENS_508}" \
            --max-new 128 2>&1 | tee -a "${BENCH_LOG}"
        kill "${SMI_PID}" 2>/dev/null || true
        wait "${SMI_PID}" 2>/dev/null || true
        python3 -c "
rows = [ [float(x.strip()) for x in line.split(',')] for line in open('${SMI_TMP}') if line.strip() and len(line.split(','))==4 ]
if rows:
    max_p = max(r[0] for r in rows)
    max_m = int(max(r[1] for r in rows))
    max_t = int(max(r[2] for r in rows))
    max_u = int(max(r[3] for r in rows))
    print(f'Quadro P6000 In-Flight Peak (reserve=${reserve} MiB): {max_p:.2f} W | {max_m} MiB / 24576 MiB VRAM | {max_t} C | {max_u}% GPU Util ({len(rows)} samples)')
" | tee -a "${BENCH_LOG}"
    done
done
