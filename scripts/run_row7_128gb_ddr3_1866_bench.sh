#!/usr/bin/env bash
# ==============================================================================
# Row #7 Evaluation Suite: 128 GB Samsung DDR3-1866 ECC RDIMM (8x 16GB 2Rx4)
# Out-of-Core (>24 GB VRAM) MoE Performance & Multi-Model Co-Residency Benchmark
# ==============================================================================
set -euo pipefail

export PATH="/mnt/nvme_storage/ai_projects/polystrata/.toolchain/bin:/mnt/nvme_storage/ai_projects/polystrata/.toolchain/lib/python3.12/site-packages/cmake/data/bin:$PATH"

ROOT="/home/tom/projects/PolyStrata_Z420"
POLY_ROOT="/mnt/nvme_storage/ai_projects/polystrata"
ENGINE_BIN="${POLY_ROOT}/engine-poly/strata-poly"
IK_BENCH="/mnt/nvme_storage/ai_projects/ik_llama.cpp/build/bin/llama-bench"

OUT_DIR="${ROOT}/bench/results/row_7_128gb_ddr3_1866"
LOG_FILE="${OUT_DIR}/row7_128gb_out_of_core_bench.log"
JSON_OUT="${OUT_DIR}/row7_128gb_out_of_core_results.json"

MODEL_Q36="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
MODEL_Q80="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"
MODEL_Q80_MTP="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf"
PROFILE_Q80="/mnt/nvme_storage/ai_projects/PolyStrata-data/profiles/qwen3-next-80b-a3b.profile"

mkdir -p "${OUT_DIR}" "${ROOT}/bin"
: > "${LOG_FILE}"

echo "=== [Step 0] Compiling & Running Native C++17 DDR3-1866 AVX Bandwidth Benchmark ===" | tee -a "${LOG_FILE}"
g++ -O3 -std=c++17 -march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma -pthread \
    "${ROOT}/src/tools/bench_ddr3_1866_avx_bw.cpp" -o "${ROOT}/bin/bench_ddr3_1866_avx_bw"
"${ROOT}/bin/bench_ddr3_1866_avx_bw" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== [Step 1] Pre-Benchmark Hardware Telemetry (free -h, sensors, nvidia-smi) ===" | tee -a "${LOG_FILE}"
free -h 2>&1 | tee -a "${LOG_FILE}"
sensors 2>&1 | tee -a "${LOG_FILE}"
nvidia-smi --query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total,memory.used,power.draw,power.limit,temperature.gpu --format=csv 2>&1 | tee -a "${LOG_FILE}"

TOKENS_508=$(python3 -c 'base=[151644,872,198]+[3838,374,264,1196,4226,13,358,1079,311,15460,279,8256,315,7985,6865,304,4226,13]*30; toks=base[:504]+[151645,198,151644,77091]; assert len(toks)==508; print(",".join(map(str,toks)))')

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

# 1. Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (30.4 GiB / 32.61 GB, 1.27x VRAM) - Standard Out-of-Core (--vram-reserve-mib 500)
run_strata_3pass "Q36_35B_Q6K_XL_STANDARD_500MIB_RESERVE" \
    --model "${MODEL_Q36}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0

# 2. Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf (30.4 GiB / 32.61 GB) - Heavy Forced DDR3-1866 Spill (--vram-reserve-mib 16384 = 8GB Usable VRAM, ~78% in DDR3-1866)
run_strata_3pass "Q36_35B_Q6K_XL_HEAVY_SPILL_8GB_VRAM" \
    --model "${MODEL_Q36}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 16384 --tail-skip 0

# 3. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB / 48.51 GB, 1.88x VRAM) - Unprofiled Heavy DDR3-1866 Spill (Pure DDR3-1866 Bandwidth Test, --lookup 0)
# Notice: We do NOT run clear_model_cache.sh! Both 30.4 GiB Qwen3.6-35B and 45.2 GiB Qwen3-Next-80B stay co-resident in 128 GB DDR3-1866!
run_strata_3pass "Q80B_UNPROFILED_PURE_DDR3_BW_LOOKUP0" \
    --model "${MODEL_Q80}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 0 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0 --no-draft

# 4. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB) - Warmed Profile (--expert-profile, --no-draft, --window 4 --lookup 3)
run_strata_3pass "Q80B_PROFILED_NO_DRAFT_WINDOW4_LOOKUP3" \
    --model "${MODEL_Q80}" \
    --max-context 32768 \
    --expert-profile "${PROFILE_Q80}" \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0 --no-draft

# 5. Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf (45.2 GiB) + 1.00 GiB blk.48 NextN MTP Sidecar (46.2 GiB total)
run_strata_3pass "Q80B_PROFILED_WITH_BLK48_MTP_SIDECAR" \
    --model "${MODEL_Q80}" \
    --draft-model "${MODEL_Q80_MTP}" \
    --max-context 32768 \
    --expert-profile "${PROFILE_Q80}" \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0

# 6. Zero-Eviction Multi-Model Hot-Switch Verification: Immediately switch back to Qwen3.6-35B-A3B (76.6 GiB combined in DDR3-1866 page cache!)
echo "" | tee -a "${LOG_FILE}"
echo "================================================================================" | tee -a "${LOG_FILE}"
echo ">>> TEST: MULTI_MODEL_76_6GIB_CO_RESIDENCY_HOT_SWITCH_BACK_TO_Q36 <<<" | tee -a "${LOG_FILE}"
echo "================================================================================" | tee -a "${LOG_FILE}"
free -h 2>&1 | tee -a "${LOG_FILE}"
"${ENGINE_BIN}" \
    --model "${MODEL_Q36}" \
    --max-context 32768 \
    --threads 12 \
    --window 4 --lookup 3 --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0 \
    --tokens "${TOKENS_508}" --max-new 128 2>&1 | tee -a "${LOG_FILE}"
free -h 2>&1 | tee -a "${LOG_FILE}"

# 7. ik_llama.cpp Out-of-Core (-ot CPU expert offload) on 30.4 GiB Qwen3.6-35B-A3B (12/40 layers on CPU DDR3-1866)
echo "" | tee -a "${LOG_FILE}"
echo "================================================================================" | tee -a "${LOG_FILE}"
echo ">>> TEST: IK_LLAMA_CPP_OUT_OF_CORE_Q36_35B_OT_CPU <<<" | tee -a "${LOG_FILE}"
echo "================================================================================" | tee -a "${LOG_FILE}"
"${IK_BENCH}" -m "${MODEL_Q36}" -p 512 -n 128 -r 3 -ngl 99 -fa 1 -t 12 -ot "blk\.(2[8-9]|3[0-9])\.ffn_.*_exps\.=CPU" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== [Complete] Parsing Row #7 Results to JSON & Summary Table ===" | tee -a "${LOG_FILE}"
python3 - "${LOG_FILE}" "${JSON_OUT}" << 'PYEOF' | tee -a "${LOG_FILE}"
import json, re, statistics, sys

log_path, json_path = sys.argv[1], sys.argv[2]
text = open(log_path).read()

bw_matches = re.findall(r"Threads =\s*(\d+)\s*\(([^)]+)\)\s*\|\s*AVX Read:\s*([0-9.]+)\s*GB/s\s*\(([0-9.]+)%\s*of\s*59\.7\s*GB/s\)\s*\|\s*Copy:\s*([0-9.]+)\s*GB/s\s*\|\s*Triad:\s*([0-9.]+)\s*GB/s", text)
bw_summary = {}
for th, desc, rd, pct, cp, tr in bw_matches:
    bw_summary[f"threads_{th}"] = {
        "description": desc.strip(),
        "avx_read_gbps": float(rd),
        "pct_of_theoretical_59_7_gbps": float(pct),
        "avx_copy_gbps": float(cp),
        "avx_triad_gbps": float(tr),
    }

sections = re.split(r">>> TEST: ([A-Z0-9_]+) <<<", text)
results = {"memory_bandwidth_stream_avx": bw_summary, "tests": {}}

print("\n" + "=" * 128)
print(f"{'Test Regime (Row #7: 128GB DDR3-1866 2Rx4 @ 59.7 GB/s)':<46} | {'VRAM Exp':<14} | {'Hit %':<7} | {'CPU ms':<7} | {'Wait ms':<7} | {'Prefill (t/s)':<16} | {'Decode (t/s)':<16}")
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
            "raw_runs": [{"pp": float(x[0]), "tg": float(x[1]), "hit_pct": float(x[2]), "cpu_ms": float(x[3]), "wait_ms": float(x[4])} for x in perf],
        }
        results["tests"][name] = entry
        print(f"{name:<46} | {exp_str:<14} | {entry['vram_hit_pct_med']:>6.1f}% | {entry['cpu_ms_per_tok_med']:>6.2f} | {entry['router_wait_ms_per_tok_med']:>7.2f} | {entry['prefill_tps_med']:>7.2f} ({entry['prefill_tps_peak']:>6.1f}p) | {entry['decode_tps_med']:>6.2f} ({entry['decode_tps_peak']:>5.2f}p)")
    else:
        ik_pp = re.findall(r"pp512\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", body)
        ik_tg = re.findall(r"tg128\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", body)
        if ik_pp and ik_tg:
            entry = {
                "engine": "ik_llama.cpp",
                "prefill_tps_mean": float(ik_pp[0][0]),
                "prefill_tps_std": float(ik_pp[0][1]),
                "decode_tps_mean": float(ik_tg[0][0]),
                "decode_tps_std": float(ik_tg[0][1]),
            }
            results["tests"][name] = entry
            print(f"{name:<46} | {'28/40 layers':<14} | {'70.0%':>7} | {'N/A':>6} | {'N/A':>7} | {entry['prefill_tps_mean']:>7.2f} (±{entry['prefill_tps_std']:>4.2f}) | {entry['decode_tps_mean']:>6.2f} (±{entry['decode_tps_std']:>4.2f})")

print("=" * 128)
with open(json_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved structured JSON to {json_path}")
PYEOF
