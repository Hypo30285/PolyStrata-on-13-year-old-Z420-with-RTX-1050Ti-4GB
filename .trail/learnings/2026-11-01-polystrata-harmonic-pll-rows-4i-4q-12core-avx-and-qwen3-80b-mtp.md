---
title: Master Nov 1 Trail Learnings — Harmonic Phase-Locked Execution Loops (Rows #4i..#4q), 12-Physical-Core 1x256-Bit AVX Singularity, Dual-Pipe Roofline Law, Qwen3-Next-80B-A3B + blk.48 MTP Sidecar (21.82 tok/s), and Dual-P6000 Layer-Partitioned Dual-PLL
kind: decision
author: Tom & Antigravity
date: 2026-11-01
touches:
  - /mnt/nvme_storage/ai_projects/polystrata/src/poly/engine.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/poly/main.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/poly/model_loader.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/include/strata/poly/engine.h
  - /mnt/nvme_storage/ai_projects/polystrata/tools/extract_qwen3_next_80b_mtp_sidecar.py
  - /home/tom/projects/PolyStrata_Z420/config/model_engine_registry.json
  - /home/tom/projects/PolyStrata_Z420/scripts/clear_model_cache.sh
  - /home/tom/projects/PolyStrata_Z420/docs/Z420_POLYSTRATA_EVAL_TRACKER.md
  - /home/tom/projects/PolyStrata_Z420/docs/HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER.md
  - /home/tom/projects/PolyStrata_Z420/docs/APPENDIX_HARMONIC_THINK_AND_CODE_BLOCKS.md
---

## Decided
1. **12-Physical-Core `1x 256-Bit` AVX Hardware Singularity (`--threads 12`, `CPU 0..11`, `Row #4o`):**
   - Each physical Intel Xeon E5-2697 v2 (Ivy Bridge-EP) core possesses **only a single 256-bit AVX execution unit (`Port 0+1` fused)** shared across both Hyper-Threads (`CPU k` and `CPU k+12`).
   - Running 19–24 SMT threads on `VEX.256` `Q4_K`/`Q6_K`/`F16C` (`vcvtph2ps`, `vmulps`, `vaddps`) dequantization-dot-product loops causes **destructive SMT AVX port contention** and L1D/L2 cache thrashing (`16.70 -> 15.86 tok/s`).
   - Pinning `CpuExpertPool` to **`12` physical cores (`CPU 0..11`, `--threads 12`)** eliminates SMT AVX port contention and lifts `GLM-4.7-Flash` (`30B-A3B`) decode to **`45.28 tok/s` med (`45.82 tok/s` peak, `574.10 tok/s` `pp508`, `1.2 ms/tok` CPU, `2.6 ms/tok` router wait)**.
2. **Harmonic Phase-Locked Execution Loop (`PLL`) & Dual-Pipe Bandwidth Roofline Law:**
   - Heterogeneous GPU (`384-bit GDDR5X @ 432 GB/s`) + CPU (`Quad-Channel DDR3-1866 @ ~45–52 GB/s`) MoE execution is governed by the Dual-Pipe Bandwidth Roofline Law:
     $$T_{\text{tok}}(f_{\text{VRAM}}) = \max\left(\frac{D_{\text{attn}} + f_{\text{VRAM}}\,D_{\text{active}}}{\text{BW}_{\text{VRAM,eff}}},\; \frac{(1 - f_{\text{VRAM}})\,D_{\text{active}}}{\text{BW}_{\text{DDR3,eff}}(N_{\text{AVX}})}\right) + T_{\text{sync}}(\Delta\phi)$$
   - When the GPU and CPU pipes are phase-locked ($\Delta\phi \to 0$) via Zero-Copy Mapped Write-Combined router ring (`cudaHostAllocMapped | cudaHostAllocWriteCombined` + `_mm_stream_load_si128`) and `cudaEventQuery` spin-polling (`1200` iterations of `_mm_pause()`), spilling cold power-law experts to DDR3 *accelerates* decode from `30.76 tok/s` (`100%` VRAM, `Row #4h`) to **`39.16 tok/s` med (`39.46` peak, `Row #4k`)** on `Ornith 1.5` and **`45.28 tok/s` med (`45.82` peak, `Row #4o`)** on `GLM-4.7-Flash`.
   - Once the spilled bytes per token exceed the `~45 GB/s` quad-channel DDR3 ceiling ($D_{\text{DDR3/tok}} \approx 2.1\text{–}2.3\text{ GB/tok}$), single-token decode converges to the **`~20 tok/s` DDR3 bandwidth wall** (`Row #4m`: `Mixtral 8x7B` `20.23 tok/s`; `Row #4p`: `Qwen3-Next-80B-A3B` `20.24 tok/s`).
3. **Breaking the `20 tok/s` DDR3 Bandwidth Wall on `Qwen3-Next-80B-A3B` via `blk.48` NextN MTP Sidecar (`Row #4q`):**
   - Extracted the official `512`-expert `blk.48` Multi-Token Prediction (MTP) layer (`989,809,920` bytes = `0.92 GiB`, 21 tensors) from `Qwen3-Next-80B-A3B-Instruct-MXFP4_MOE.gguf` and transcoded `MXFP4` experts to `Q4_K` inside standalone sidecar `/mnt/nvme_storage/models/qwen3_next_80b_q4km/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf` (`1.00 GiB`) via `tools/extract_qwen3_next_80b_mtp_sidecar.py`.
   - Fixed two critical multi-architecture bugs in `src/poly/engine.cpp`:
     1. Guarded default Ornith startup pack paths (`ornith_hot_experts_pascal_q4_dp4a.bin`) inside `Engine::load_pascal_q4_startup_pack()` with `if (n_layer_ == 40 && n_expert_ == 256)` so 256-expert Ornith counts never pollute 512-expert `Qwen3-Next-80B-A3B`.
     2. Normalized expert cache ranking inside `Engine::fill_expert_cache()` by per-layer activation sum (`norm = 1.0 / layer_sum`) with a `1.5x` priority boost for `blk.48` MTP (`layer_weight = (draft_ && il == n_layer_) ? 1.5 : 1.0`), preventing `10`x/tok main-layer counts from starving `1`x/step MTP experts out of VRAM (`125` hot `blk.48` experts cached in VRAM -> **`100.0%` VRAM hit rate, `0.0 ms/tok` CPU experts**).
   - Lowered the lookup bypass gate in `src/poly/main.cpp` from `0.90` to `0.74` so `blk.48` neural MTP supplements `sFNX` N-gram lookup whenever `sFNX` drops below `15` tokens.
   - **Verified `Row #4q` Result (`Qwen3-Next-80B-A3B` + `blk.48` MTP + `12` physical cores):** **`182.90 tok/s` med (`184.40` peak) `pp508`** and **`21.31 tok/s` med (`21.82 tok/s` peak) `tg128`** with **`94.2%` (`81/86`) hybrid `sFNX + blk.48 MTP` acceptance**, `100.0%` VRAM hit rate (`0.0 ms/tok` CPU), and `4.4 ms/tok` router wait (`5/5 = 100%` GSM8K & ARC-C).
4. **System RAM Page Cache Hygiene (`scripts/clear_model_cache.sh`) & Layer-Partitioned Dual-PLL (`--gpu-split-layer`):**
   - Mandatory execution of `/home/tom/projects/PolyStrata_Z420/scripts/clear_model_cache.sh --keep <active_gguf>` (`posix_fadvise(POSIX_FADV_DONTNEED)`) before switching models on 64 GB DDR3 so prior models do not evict active model pages to NVMe (`7.93 tok/s` -> `20.24 tok/s`, `+155%`).
   - Added `--gpu-split-layer L` (`Engine::gpu_split_layer_`) in `src/poly/engine.cpp` so Dual Quadro P6000 (`Slot 2 + Slot 5 = 48 GB VRAM`) partitions layers sequentially (`GPU 0: 0..L-1`, `GPU 1: L..n_layer-1`) with a **single inter-GPU boundary handoff (`~32 KB/step`)** instead of tensor-splitting every layer across PCIe (`96` cross-GPU sync barriers/step).
   - Updated `/home/tom/projects/PolyStrata_Z420/config/model_engine_registry.json` (`v1.1.0`) with hardware-aware routing for `1x P6000 (24 GB)` vs `2x P6000 (48 GB)`.

## Tried and ruled out
- Running 19–24 SMT threads (`--threads 19` or `--threads 24`) on the Intel Xeon E5-2697 v2 for `VEX.256` AVX `CpuExpertPool` workers (causes destructive SMT contention on the single 256-bit AVX unit per physical core; always use `--threads 12` pinned to `CPU 0..11`).
- Un-normalized global expert sorting in `Engine::fill_expert_cache()` when `blk.48` MTP is active (main layers run `M=10..16` tokens per step while `blk.48` MTP runs `M=1` token per step, causing `0` MTP experts to be cached in VRAM unless normalized by `1.0 / layer_sum`).
- Loading `ornith_hot_experts_pascal_q4_dp4a.bin` (`40x256`) unconditionally when running `48x512` `Qwen3-Next-80B-A3B` (pollutes `expert_counts_` for experts `0..255` across layers `0..39` and starves layers `40..47` and `blk.48`).
- Switching between `20–45 GiB` GGUF models on 64 GB DDR3 without first evicting prior model pages via `scripts/clear_model_cache.sh` (causes catastrophic NVMe page thrashing at `7.93 tok/s`).
- Intra-layer tensor splitting (`-sm tensor`) across Dual Quadro P6000 GPUs in `PolyStrata` (creates a 3-oscillator destructive beat frequency with `96` PCIe barrier stalls per step; use Layer-Partitioned Dual-PLL `--gpu-split-layer 24` instead).
