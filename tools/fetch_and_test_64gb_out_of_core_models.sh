#!/usr/bin/env bash
# ==============================================================================
# PolyStrata Z420 Out-of-Core 64GB RAM + 24GB P6000 Model Fetch & Spillover Bench
# Hardware: HP Z420 Workstation | Intel Xeon E5-2697 v2 (12C/24T Ivy Bridge-EP, AVX+F16C)
#           NVIDIA Quadro P6000 24GB GDDR5X (GP102, sm_61, Slot 2 PCIe 3.0 x16)
#           64 GB Quad-Channel DDR3 ECC Host RAM
#
# Modes:
#   1. --mode graduated-spill
#      Immediate 0-wait Out-of-Core Spillover Benchmark across graduated VRAM caps:
#        - 16 GB Usable VRAM (--vram-reserve-mib 8192  -> ~33% expert spill to DDR3)
#        - 12 GB Usable VRAM (--vram-reserve-mib 12288 -> ~53% expert spill to DDR3)
#        -  8 GB Usable VRAM (--vram-reserve-mib 16384 -> ~73% expert spill to DDR3)
#
#   2. --mode download-and-bench [--target all|mixtral|qwen3-next|qwen36-q6k]
#      Downloads >24 GB out-of-core MoE models (fitting within 64 GB DDR3 RAM)
#      using pure K-Quant (Q6_K / Q4_K_M) formats and benchmarks them upon completion:
#        - Mixtral-8x7B-Instruct-v0.1.Q6_K.gguf        (38.38 GB, Q6_K)
#        - Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf     (48.51 GB, Q4_K_M)
#        - Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf             (32.61 GB, Q6_K_XL, qwen35moe)
# ==============================================================================
set -euo pipefail

export PATH="/mnt/nvme_storage/ai_projects/polystrata/.toolchain/bin:/mnt/nvme_storage/ai_projects/polystrata/.toolchain/lib/python3.12/site-packages/cmake/data/bin:$PATH"

MODE="graduated-spill"
TARGET="all"
PASSES=3

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --target)
            TARGET="$2"
            shift 2
            ;;
        --passes)
            PASSES="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

POLY_ROOT="/mnt/nvme_storage/ai_projects/polystrata"
ENGINE_BIN="${POLY_ROOT}/engine-poly/strata-poly"
IK_LLAMA_BENCH="/mnt/nvme_storage/ai_projects/ik_llama.cpp/build/bin/llama-bench"
MODEL_DIR="/mnt/nvme_storage/ai_projects/strata_models/ornith-APEX-I-QUALITY"
P6000_Q6K_GGUF="${MODEL_DIR}/Ornith-1.5-35B-A3B-Q6_K-MTP-P6000-Optimum.gguf"
PACK_DST="/mnt/nvme_storage/ai_projects/PolyStrata-data/packs/ornith-p6000-q6k-optimum"
DL_DIR="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core"
BENCH_DIR="/home/tom/projects/PolyStrata_Z420/bench"

mkdir -p "${DL_DIR}" "${BENCH_DIR}"

TOKENS_508=$(python3 -c 'base=[151644,872,198]+[3838,374,264,1196,4226,13,358,1079,311,15460,279,8256,315,7985,6865,304,4226,13]*30; toks=base[:504]+[151645,198,151644,77091]; assert len(toks)==508; print(",".join(map(str,toks)))')

run_graduated_spill() {
    local LOG_FILE="${BENCH_DIR}/strata_poly_graduated_spill_64gb.log"
    : > "${LOG_FILE}"

    echo "================================================================================" | tee -a "${LOG_FILE}"
    echo "=== PolyStrata (strata-poly) Immediate 0-Wait Graduated Out-of-Core Spillover ===" | tee -a "${LOG_FILE}"
    echo "=== GPU: NVIDIA Quadro P6000 24GB (GP102, sm_61, Slot 2 PCIe 3.0 x16)        ===" | tee -a "${LOG_FILE}"
    echo "=== CPU: Intel Xeon E5-2697 v2 (12C/24T Ivy Bridge-EP, -mavx -mf16c)         ===" | tee -a "${LOG_FILE}"
    echo "=== RAM: 64 GB Quad-Channel DDR3 ECC | Zero-Copy Mapped WC Router Handoff    ===" | tee -a "${LOG_FILE}"
    echo "================================================================================" | tee -a "${LOG_FILE}"

    for reserve in 8192 12288 16384; do
        local usable_gb=$(( (24576 - reserve) / 1024 ))
        echo "" | tee -a "${LOG_FILE}"
        echo "--------------------------------------------------------------------------------" | tee -a "${LOG_FILE}"
        echo ">>> GRADUATED CAP: ${usable_gb} GB Usable VRAM (--vram-reserve-mib ${reserve}) <<<" | tee -a "${LOG_FILE}"
        echo "--------------------------------------------------------------------------------" | tee -a "${LOG_FILE}"

        for pass in $(seq 1 "${PASSES}"); do
            echo "--- [${usable_gb} GB Usable VRAM | Reserve=${reserve} MiB | Pass ${pass}/${PASSES}] ---" | tee -a "${LOG_FILE}"
            local SMI_TMP="/tmp/strata_grad_smi_${reserve}_${pass}.txt"
            : > "${SMI_TMP}"
            nvidia-smi --query-gpu=power.draw,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 250 > "${SMI_TMP}" 2>/dev/null &
            local SMI_PID=$!

            "${ENGINE_BIN}" \
                --model "${P6000_Q6K_GGUF}" \
                --max-context 32768 \
                --expert-profile "${PACK_DST}/expert-profile.txt" \
                --pascal-q4-pack "${PACK_DST}/ornith_hot_experts_pascal_q4_dp4a.bin" \
                --threads 24 \
                --window 8 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib "${reserve}" \
                --tokens "${TOKENS_508}" \
                --max-new 128 2>&1 | tee -a "${LOG_FILE}"

            kill "${SMI_PID}" 2>/dev/null || true
            wait "${SMI_PID}" 2>/dev/null || true

            python3 -c "
rows = [ [float(x.strip()) for x in line.split(',')] for line in open('${SMI_TMP}') if line.strip() and len(line.split(','))==4 ]
if rows:
    max_p = max(r[0] for r in rows)
    max_m = int(max(r[1] for r in rows))
    max_t = int(max(r[2] for r in rows))
    max_u = int(max(r[3] for r in rows))
    print(f'Quadro P6000 Telemetry (usable=${usable_gb}GB, reserve=${reserve}MiB): {max_p:.2f} W | {max_m} MiB / 24576 MiB VRAM | {max_t} C | {max_u}% GPU Util ({len(rows)} samples)')
" | tee -a "${LOG_FILE}"
        done
    done

    echo "" | tee -a "${LOG_FILE}"
    echo "=== Graduated Out-of-Core Spillover Summary (Medians Across ${PASSES} Passes) ===" | tee -a "${LOG_FILE}"
    python3 - "${LOG_FILE}" << 'PYEOF' | tee -a "${LOG_FILE}"
import re, statistics, sys

log_text = open(sys.argv[1]).read()
blocks = re.split(r">>> GRADUATED CAP: (\d+) GB Usable VRAM \(--vram-reserve-mib (\d+)\) <<<", log_text)
print(f"{'Usable VRAM':<14} | {'Reserve MiB':<11} | {'VRAM Exp':<14} | {'Hit Rate':<9} | {'CPU ms/tok':<10} | {'Router ms/tok':<13} | {'Prefill (t/s)':<14} | {'Decode (t/s)':<14} | {'Peak VRAM / Power'}")
print("-" * 132)
for i in range(1, len(blocks), 3):
    usable_gb = blocks[i]
    reserve = blocks[i+1]
    body = blocks[i+2]
    loaded = re.findall(r"(\d+) of (\d+) routed experts in VRAM \(([0-9.]+) GiB\)", body)
    perf = re.findall(r"prompt \d+ tokens ([0-9.]+) tok/s, generated \d+ tokens ([0-9.]+) tok/s \(length\); experts from VRAM ([0-9.]+)%, CPU experts ([0-9.]+) ms/token, router wait ([0-9.]+) ms/token", body)
    smi = re.findall(r"([0-9.]+) W \| (\d+) MiB / 24576 MiB VRAM", body)
    if perf:
        pp = statistics.median([float(x[0]) for x in perf])
        tg = statistics.median([float(x[1]) for x in perf])
        tg_pk = max([float(x[1]) for x in perf])
        hit = statistics.median([float(x[2]) for x in perf])
        cpu_ms = statistics.median([float(x[3]) for x in perf])
        rw_ms = statistics.median([float(x[4]) for x in perf])
        exp_str = f"{loaded[0][0]}/{loaded[0][1]}" if loaded else "N/A"
        w_pk = max([float(x[0]) for x in smi]) if smi else 0.0
        m_med = int(statistics.median([int(x[1]) for x in smi])) if smi else 0
        print(f"{usable_gb + ' GB':<14} | {reserve:<11} | {exp_str:<14} | {hit:>7.1f}% | {cpu_ms:>8.1f} ms | {rw_ms:>11.1f} ms | {pp:>12.1f} | {tg:>6.2f} ({tg_pk:>5.2f}p) | {m_med} MiB / {w_pk:.1f} W")
PYEOF
}

download_and_bench() {
    local DL_LOG="${BENCH_DIR}/polystrata_64gb_out_of_core_models.log"
    echo "[$(date -Is)] Starting background download & benchmark (--target ${TARGET}) into ${DL_DIR}" | tee -a "${DL_LOG}"

    # 1. Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (32.61 GB, native strata-poly qwen35moe + blk.40 MTP)
    if [[ "${TARGET}" == "all" || "${TARGET}" == "qwen36-q6k" ]]; then
        local Q36_URL="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
        local Q36_OUT="${DL_DIR}/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
        echo "[$(date -Is)] Fetching Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (32.61 GB, pure K-Quant qwen35moe)..." | tee -a "${DL_LOG}"
        wget -c -O "${Q36_OUT}" "${Q36_URL}" 2>&1 | tee -a "${DL_LOG}"
        echo "[$(date -Is)] Completed download: ${Q36_OUT}. Running strata-poly 3-pass out-of-core benchmark..." | tee -a "${DL_LOG}"
        for pass in 1 2 3; do
            "${ENGINE_BIN}" \
                --model "${Q36_OUT}" \
                --max-context 32768 \
                --threads 24 \
                --window 8 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 512 \
                --tokens "${TOKENS_508}" \
                --max-new 128 2>&1 | tee -a "${DL_LOG}"
        done
    fi

    # 2. Mixtral-8x7B-Instruct-v0.1.Q6_K.gguf (38.38 GB, pure Q6_K)
    if [[ "${TARGET}" == "all" || "${TARGET}" == "mixtral" ]]; then
        local MIX_URL="https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF/resolve/main/mixtral-8x7b-instruct-v0.1.Q6_K.gguf"
        local MIX_OUT="${DL_DIR}/mixtral-8x7b-instruct-v0.1.Q6_K.gguf"
        echo "[$(date -Is)] Fetching mixtral-8x7b-instruct-v0.1.Q6_K.gguf (38.38 GB, pure Q6_K)..." | tee -a "${DL_LOG}"
        wget -c -O "${MIX_OUT}" "${MIX_URL}" 2>&1 | tee -a "${DL_LOG}"
        echo "[$(date -Is)] Completed download: ${MIX_OUT}. Running hybrid CPU+GPU benchmark..." | tee -a "${DL_LOG}"
        if [[ -x "${IK_LLAMA_BENCH}" ]]; then
            "${IK_LLAMA_BENCH}" -m "${MIX_OUT}" -p 512 -n 128 -r 3 -ngl 22 -t 24 2>&1 | tee -a "${DL_LOG}"
        fi
    fi

    # 3. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (48.51 GB, Q4_K_M, qwen3next)
    if [[ "${TARGET}" == "all" || "${TARGET}" == "qwen3-next" ]]; then
        local Q80_URL="https://huggingface.co/unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF/resolve/main/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"
        local Q80_OUT="${DL_DIR}/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"
        echo "[$(date -Is)] Fetching Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (48.51 GB, Q4_K_M)..." | tee -a "${DL_LOG}"
        wget -c -O "${Q80_OUT}" "${Q80_URL}" 2>&1 | tee -a "${DL_LOG}"
        echo "[$(date -Is)] Completed download: ${Q80_OUT}. Running strata-poly & hybrid CPU+GPU benchmark..." | tee -a "${DL_LOG}"
        for pass in 1 2 3; do
            "${ENGINE_BIN}" \
                --model "${Q80_OUT}" \
                --max-context 32768 \
                --threads 24 \
                --window 8 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 512 \
                --tokens "${TOKENS_508}" \
                --max-new 128 2>&1 | tee -a "${DL_LOG}" || true
        done
        if [[ -x "${IK_LLAMA_BENCH}" ]]; then
            "${IK_LLAMA_BENCH}" -m "${Q80_OUT}" -p 512 -n 128 -r 3 -ngl 18 -t 24 2>&1 | tee -a "${DL_LOG}"
        fi
    fi

    echo "[$(date -Is)] All requested downloads and out-of-core benchmarks finished." | tee -a "${DL_LOG}"
}

case "${MODE}" in
    graduated-spill)
        run_graduated_spill
        ;;
    download-and-bench)
        download_and_bench
        ;;
    *)
        echo "Unknown --mode: ${MODE} (expected graduated-spill or download-and-bench)" >&2
        exit 1
        ;;
esac
