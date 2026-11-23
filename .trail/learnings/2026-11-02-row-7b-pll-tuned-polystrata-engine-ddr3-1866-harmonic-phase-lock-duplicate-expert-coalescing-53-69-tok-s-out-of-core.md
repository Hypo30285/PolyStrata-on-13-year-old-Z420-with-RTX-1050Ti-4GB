---
title: "Row #7b PLL-Tuned PolyStrata Engine: DDR3-1866 Harmonic Phase-Lock & Duplicate-Expert Coalescing (53.69 tok/s Out-of-Core)"
kind: learning
author: Tom & Antigravity
date: 2026-11-02
touches:
  - /mnt/nvme_storage/ai_projects/polystrata/src/poly/engine.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/poly/engine.hpp
  - scripts/run_row7b_pll_tuned_128gb_bench.sh
  - bench/results/row_7_128gb_ddr3_1866/row7b_pll_tuned_128gb_results.json
  - docs/Z420_POLYSTRATA_EVAL_TRACKER.md
---

## Context

After upgrading the HP Z420 to 128 GB Quad-Channel Samsung DDR3-1866 ECC RDIMMs (`51.01 GB/s` sustained 12-core AVX Read), the untuned `DualPllStage` in `src/poly/engine.cpp` achieved `47.15 tok/s` when forced into heavy spill (`--vram-reserve-mib 16384`), but remained stuck at `43.94 tok/s` under standard `--vram-reserve-mib 500` (`80.7%` VRAM / `19.3%` CPU, `CPU experts = 1.30 ms/tok`, `router wait = 3.10 ms/tok`).

## Root Cause Discovery & PLL Tuning (`DualPllStage` in `src/poly/engine.cpp`)

1. **Reference Window Scaling Bug (`kCpuRows = 8` vs `kPllRefRows = 4`):**
   - `runtime.hpp` defines `kCpuRows = 8`, whereas `pll.harmonic_gpu_slots` (`19..24`) and `pll.harmonic_cpu_cap` (`7..12`) are calibrated for a 4-token speculative window (`m = 4`). Dividing by `kCpuRows` (`8`) cut `max_cpu_cap` in half (`5` slots across 4 tokens), shutting off harmonic spilling as soon as 5 cold misses occurred.
2. **Closed-Loop Residual Wait Equation (`wait_dt` vs `cpu_dt`):**
   - Because `cudaEventSynchronize(ev_)` runs *after* the previous layer's `cpu_experts()`, the measured router wait is:
     `wait_dt = tau_bridge + max(0, tau_GPU_hot - tau_CPU)`.
   - At the global latency minimum where `tau_GPU_hot == tau_CPU` (`~1.9–2.0 ms/tok`), `wait_dt` drops to the irreducible bridge floor `tau_bridge` (`~1.70 ms/tok`), yielding a steady-state ratio `tau_gpu_wait_ema / tau_cpu_exp_ema` of `0.68..0.88`. The legacy bang-bang threshold (`< 0.92`) falsely treated this balanced state (`0.79`) as CPU overload and snapped `harmonic_gpu_slots` back to `24`.
3. **Multi-Token Duplicate-Expert Coalescing (Pass 1) + Tail Rank Spilling (Pass 2):**
   - On the GPU (`MmvqSlots`), duplicate picks of the same expert `e` across tokens in a 4-token window occupy separate CTA slots (`1` slot per token). On the CPU (`cpu_experts()`), all uses of the same expert `e` are sorted into a single `run[u]` (`cpu_experts.cpp:210-258`), reading `e`'s `2.95 MB` weights from `51.01 GB/s` DDR3-1866 **once** while applying them in L1 cache across all matching tokens.
   - Pre-routing all `m` tokens in the sub-window and coalescing multi-token duplicate cached experts (`dup_candidates >= 2`, `keep_gpu_min = 4..5`) onto the 12-core Xeon before spilling singleton tail picks (`k = n_used_ - 1` down to `keep_gpu_min`) sheds `2..4` GPU MMVQ slots per single DDR3-1866 expert read.

## Measured Results (`Row #7b`, 3-Pass Medians)

- **`30.4 GiB` `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (`--vram-reserve-mib 500`, `7,528–7,537 / 10,496` experts in VRAM):**
  - **Prefill (`pp508`):** **`591.20 tok/s` med (`596.50 tok/s` peak)** (`+15.3%` vs `Row #4o` `512.8 tok/s`, **`6.55x` vs `ik_llama.cpp` `90.20 tok/s`**).
  - **Decode (`tg128`):** **`52.76–53.67 tok/s` med (`53.69 tok/s` peak)** (`+20.1%–22.1%` / **`+9.73 tok/s`** vs untuned `Row #7` `43.94 tok/s`, **`1.46x–1.49x` vs `ik_llama.cpp` `-ot CPU` `36.02 tok/s`**).
  - **Phase-Locked Split:** `64.9%–65.0%` VRAM / `35.0%–35.1%` CPU (`CPU experts: 1.90 ms/tok`, `router wait: 1.70 ms/tok` = **`-45.2%` wait reduction**).
- **`30.4 GiB` `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (`--vram-reserve-mib 16384`, `8 GB` Usable VRAM / `83.8%` in DDR3-1866):**
  - **Prefill (`pp508`):** **`274.60–275.00 tok/s` med (`275.30 tok/s` peak)**.
  - **Decode (`tg128`):** **`48.66 tok/s` med (`49.49 tok/s` peak)** (`+15.0%` vs `Row #4k` `42.32 tok/s`, `CPU experts: 2.60 ms/tok`, `router wait: 1.40 ms/tok`).
- **`45.2 GiB` `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf`:**
  - **Unprofiled (`--window 4 --lookup 3`):** **`142.40 tok/s` med prefill**, **`12.94–13.46 tok/s` med (`13.56 tok/s` peak) decode** (`+19.9%` vs untuned `11.23 tok/s`, **`2.51x` vs 64 GB cold `5.40 tok/s`**).
  - **Profiled (`--expert-profile`, `--no-draft`):** **`361.80–364.10 tok/s` med (`365.90` peak) prefill** (`15.9x` vs `ik_llama.cpp`), **`23.52–23.83 tok/s` med (`24.12` peak) decode**.

## Guardrail

- Keep `kPllRefRows = 4` as the scaling denominator for `pll.harmonic_gpu_slots` and `pll.harmonic_cpu_cap` in `Engine::moe()`, and coalesce multi-token duplicate cached experts (`dup_candidates >= 2`) onto the CPU before spilling singleton tail picks.
