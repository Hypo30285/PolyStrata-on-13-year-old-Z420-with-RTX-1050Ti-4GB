#!/usr/bin/env bash
# ==============================================================================
# Row #7b Evaluation Suite: PLL-Tuned PolyStrata Engine (strata-poly)
# Closed-Loop DDR3-1866 (51.01 GB/s) Harmonic Phase-Lock & Duplicate Coalescing
# ==============================================================================
set -euo pipefail

export PATH="/mnt/nvme_storage/ai_projects/polystrata/.toolchain/bin:/mnt/nvme_storage/ai_projects/polystrata/.toolchain/lib/python3.12/site-packages/cmake/data/bin:$PATH"

ROOT="/home/tom/projects/PolyStrata_Z420"
POLY_ROOT="/mnt/nvme_storage/ai_projects/polystrata"
ENGINE_BIN="${POLY_ROOT}/engine-poly/strata-poly"

OUT_DIR="${ROOT}/bench/results/row_7_128gb_ddr3_1866"
LOG_FILE="${OUT_DIR}/row7b_pll_tuned_128gb_bench.log"
JSON_OUT="${OUT_DIR}/row7b_pll_tuned_128gb_results.json"

MODEL_Q36="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
MODEL_Q80="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"
MODEL_Q80_MTP="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf"
PROFILE_Q80_48L="/mnt/nvme_storage/ai_projects/PolyStrata-data/profiles/qwen3-next-80b-a3b-48l.profile"
PROFILE_Q80_49L="/mnt/nvme_storage/ai_projects/PolyStrata-data/profiles/qwen3-next-80b-a3b.profile"

mkdir -p "${OUT_DIR}"
: > "${LOG_FILE}"

# Preserve separate 48-layer (--no-draft) and 49-layer (blk.48 MTP sidecar) profiles so 48L runs do not wipe layer 48
cp -f "${PROFILE_Q80_49L}" "${PROFILE_Q80_48L}"

TOKENS_508=$(python3 -c 'base=[151644,872,198]+[3838,374,264,1196,4226,13,358,1079,311,15460,279,8256,315,7985,6865,304,4226,13]*30; toks=base[:504]+[151645,198,151644,77091]; assert len(toks)==508; print(",".join(map(str,toks)))')

echo "=== [Row #7b] Pre-Benchmark Telemetry (free -h, sensors, nvidia-smi) ===" | tee -a "${LOG_FILE}"
free -h 2>&1 | tee -a "${LOG_FILE}"
sensors | grep -E "Package id 0:|Core 0:|Composite:" 2>&1 | tee -a "${LOG_FILE}"
nvidia-smi --query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total,memory.used,power.draw,power.limit,temperature.gpu --format=csv 2>&1 | tee -a "${LOG_FILE}"

run_strata_3pass() {
    local label="$1"
    shift
    echo "" | tee -a "${LOG_FILE}"
    echo "================================================================================" | tee -a "${LOG_FILE}"
    echo ">>> TEST: ${label} <<<" | tee -a "${LOG_FILE}"
    echo "================================================================================" | tee -a "${LOG_FILE}"
    for pass in 1 2 3; do
        echo "--- [${label} | Pass ${pass}/3] ---" | tee -a "${LOG_FILE}"
        "${ENGINE_BIN}" "$@" --tokens "${TOKENS_508}" --max-new 128 2>&1 | tee -a "${LOG_FILE}"
    done
    free -h | grep -E "Mem:|Swap:" | tee -a "${LOG_FILE}"
    nvidia-smi --query-gpu=power.draw,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader | tee -a "${LOG_FILE}"
    sensors | grep -E "Package id 0:|Composite:" | tee -a "${LOG_FILE}"
}

# 1. Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (30.4 GiB) - Standard Out-of-Core (--vram-reserve-mib 500) with PLL-Tuned DualPllStage
run_strata_3pass "Q36_35B_Q6K_XL_PLL_TUNED_500MIB_RESERVE" \
    --model "${MODEL_Q36}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0

# 2. Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (30.4 GiB) - Heavy Forced DDR3-1866 Spill (--vram-reserve-mib 16384 = 8GB Usable VRAM)
run_strata_3pass "Q36_35B_Q6K_XL_PLL_TUNED_8GB_VRAM" \
    --model "${MODEL_Q36}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 16384 --tail-skip 0

# 3. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB) - Unprofiled Heavy DDR3-1866 Spill (--window 4 --lookup 3, no profile)
run_strata_3pass "Q80B_UNPROFILED_PLL_TUNED_WINDOW4_LOOKUP3" \
    --model "${MODEL_Q80}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0 --no-draft

# 4. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB) - Warmed 48L Profile (--expert-profile, --no-draft, --window 4 --lookup 3)
run_strata_3pass "Q80B_PROFILED_PLL_TUNED_NO_DRAFT_WINDOW4_LOOKUP3" \
    --model "${MODEL_Q80}" \
    --max-context 32768 \
    --expert-profile "${PROFILE_Q80_48L}" \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0 --no-draft

# 5. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB) + 1.00 GiB blk.48 NextN MTP Sidecar (46.2 GiB total, 49L profile)
run_strata_3pass "Q80B_PROFILED_PLL_TUNED_WITH_BLK48_MTP_SIDECAR" \
    --model "${MODEL_Q80}" \
    --draft-model "${MODEL_Q80_MTP}" \
    --max-context 32768 \
    --expert-profile "${PROFILE_Q80_49L}" \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0

echo "" | tee -a "${LOG_FILE}"
echo "=== [Complete] Parsing Row #7b PLL-Tuned Results to JSON & Summary Table ===" | tee -a "${LOG_FILE}"
python3 - "${LOG_FILE}" "${JSON_OUT}" << 'PYEOF' | tee -a "${LOG_FILE}"
import json, re, statistics, sys

log_path, json_path = sys.argv[1], sys.argv[2]
text = open(log_path).read()

sections = re.split(r">>> TEST: ([A-Z0-9_]+) <<<", text)
results = {"tests": {}}

print("\n" + "=" * 128)
print(f"{'Test Regime (Row #7b: PLL-Tuned 128GB DDR3-1866 @ 51.01 GB/s)':<48} | {'VRAM Exp':<14} | {'Hit %':<7} | {'CPU ms':<7} | {'Wait ms':<7} | {'Prefill (t/s)':<16} | {'Decode (t/s)':<16}")
print("-" * 128)

for i in range(1, len(sections), 2):
    name = sections[i]
    body = sections[i + 1]
    loaded = re.findall(r"(\d+) of (\d+) routed experts in VRAM \(([0-9.]+) GiB\)", body)
    perf = re.findall(r"prompt \d+ tokens ([0-9.]+) tok/s, generated \d+ tokens ([0-9.]+) tok/s \(length\); experts from VRAM ([0-9.]+)%, CPU experts ([0-9.]+) ms/token, router wait ([0-9.]+) ms/token", body)
    if perf:
        pps = [float(x[0]) for x in perf]
        tgs = [float(x[1]) for x in perf]
        hits = [float(x[2]) for x in perf]
        cpus = [float(x[3]) for x in perf]
        waits = [float(x[4]) for x in perf]
        exp_str = f"{loaded[0][0]}/{loaded[0][1]}" if loaded else "N/A"
        entry = {
            "runs": len(perf),
            "vram_experts": exp_str,
            "vram_hit_pct_med": round(statistics.median(hits), 2),
            "cpu_ms_per_tok_med": round(statistics.median(cpus), 2),
            "router_wait_ms_per_tok_med": round(statistics.median(waits), 2),
            "prefill_tps_med": round(statistics.median(pps), 2),
            "prefill_tps_peak": round(max(pps), 2),
            "decode_tps_med": round(statistics.median(tgs), 2),
            "decode_tps_peak": round(max(tgs), 2),
            "all_prefill_tps": pps,
            "all_decode_tps": tgs,
        }
        results["tests"][name] = entry
        print(f"{name:<48} | {exp_str:<14} | {entry['vram_hit_pct_med']:>6.1f}% | {entry['cpu_ms_per_tok_med']:>6.2f} | {entry['router_wait_ms_per_tok_med']:>7.2f} | {entry['prefill_tps_med']:>7.2f} ({entry['prefill_tps_peak']:>6.1f}p) | {entry['decode_tps_med']:>6.2f} ({entry['decode_tps_peak']:>5.2f}p)")

print("=" * 128)
with open(json_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved structured JSON to {json_path}")
PYEOF
