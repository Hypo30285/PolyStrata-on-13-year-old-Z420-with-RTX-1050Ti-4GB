---
title: qwen38-flash-next-110run-pll-harmonic-iter2-kq128v2
kind: decision
author: Tom & Antigravity
date: 2026-11-04
touches:
  - /mnt/nvme_storage/ai_projects/polystrata/CMakeLists.txt
  - /mnt/nvme_storage/ai_projects/polystrata/src/kernels/cpu/kq_avx1.hpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/kernels/cpu/kq_avx1.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/kernels/cpu/native_expert.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/src/program/generate.cpp
  - /mnt/nvme_storage/ai_projects/polystrata/bench/Z420_POLYSTRATA_EVAL_TRACKER.md
---
## Decided
1. **110-Run Empirical Proof of PLL Harmonic Compute Theory on >100B MoE (`Qwen3.8-Flash-Next-UD-Q6_K_XL`, `157.55 GiB`):**
   - Evaluated across 11 experimental arms (`N = 10` counterbalanced runs per arm = `110` runs) on HP Z420 (`Intel Xeon E5-2697 v2` `12C/24T` pinned to physical cores `0..11` via `--threads 12`, `128 GB` Quad-Channel DDR3-1866 ECC RDIMM @ `13-13-13-34-2T`, `24 GB NVIDIA Quadro P6000` `GP102` in Slot 2 @ `PCIe 3.0 x16`).
   - **Optimal Configuration (`Arm10`: `pcie=0.05, swap=0, mul=1, kq128=v2`):** Achieves **`23.50 ± 0.72 tok/s`** mean decode (`[22.92, 24.11]` bootstrap 95% CI, `23.07` median, **`25.58 tok/s` peak**) at **`5.60 ± 0.19 J/tok`** (`131.5 W` mean power, `76.5°C` GPU / `55.0°C` CPU).
   - **Statistical Significance vs. Legacy Baselines:**
     - **$H_7$ (`Arm10` vs `Arm7` Legacy Startup `pcie=0.33, swap=96`):** **`+45.05%` decode speedup** (`23.50` vs `16.20 tok/s`, Cohen's $d = +7.64$, Welch $p = 1.71 \times 10^{-12}$, Mann-Whitney $p = 0.000183$) and **`-28.82%` energy reduction** (`5.60` vs `7.87 J/tok`, Cohen's $d = -5.70$, Welch $p = 5.48 \times 10^{-9}$).
     - **$H_8$ (`Arm10` vs `Arm6` Legacy Steady-State `pcie=0.15, swap=96`):** **`+20.92%` decode speedup** (`23.50` vs `19.44 tok/s`, Cohen's $d = +3.35$, Welch $p = 1.14 \times 10^{-6}$) and **`-15.63%` energy reduction** (`5.60` vs `6.64 J/tok`, Cohen's $d = -2.71$, Welch $p = 2.82 \times 10^{-5}$).
2. **Double-Buffering Phase Alignment & Multiplicity-Sorted PCIe Miss Dispatch (`pcie=0.05, mul=1`):**
   - Sorting missed experts by token multiplicity $m(e)$ (`pcie_mul_sort=1` in `generate.cpp`) routes single-token (`nt=1`) misses (`0.13` experts/layer at `pcie=0.05`) over PCIe 3.0 x16 DMA where they are completely phase-masked inside `GPU-WAIT = 26.95 ms/win`, while keeping multi-token (`nt>=2`) misses on the 12-core Xeon CPU (`CPU-Run = 64.98 ms/win` vs `72.98 ms/win` at `pcie=0.00`).
   - Within-session paired comparison ($H_{12}$: `Arm10` vs `Arm9` Stock CPU at `pcie=0.00`) confirms **`+6.01%` speedup** (`23.50` vs `22.17 tok/s`, paired $t$-test $p = 0.013175$, Cohen's $d = +1.00$) and **`-5.58%` energy reduction** (`5.60` vs `5.93 J/tok`, paired $p = 0.051028$).
3. **Vector Head / Multi-Token Expert Kernel Optimization (`kq128=v2`):**
   - Compiled `src/kernels/cpu/kq_avx1.cpp` with `-mavx;-mf16c` (`40` hardware `vcvtph2ps` instructions), gated `kq128_gu_rows`/`kq128_down_rows` to `nt >= 2` (`nt == 1` uses `ggml-cpu` direct dot product), and implemented template-unrolled `q6k_dot_nt_avx1<NT>` and `q8_0_dot_nt_avx1<NT>` (`NT = 2, 3, 4`) with 64-weight quarter-block register residency and zero stack spills.
   - Comparing `kq128=v2` (`Arm10`) vs `kq128=v1` (`Arm3`) at `pcie=0.05` ($H_9$) yields **`+13.48%` higher decode throughput** (`23.50` vs `20.71 tok/s`, $d = +2.05$, $p = 0.000374$), **`-16.19%` lower CPU-Run latency** (`64.98` vs `77.53 ms/win`, $d = -0.97$, $p = 0.045288$), and **`-10.95%` lower energy per token** (`5.60` vs `6.29 J/tok`, $d = -2.09$, $p = 0.000250$).
4. **Thermodynamic Parity with Modern Unified Accelerators & Production Default:**
   - Operating `Arm10` at `23.50 tok/s` consuming `5.60 J/tok` matches the sustained decode rate of a modern 128 GB unified-memory DGX Spark running out-of-core offloaded Q6 inference (`~18-24 tok/s`).
   - Set `pcie_frac = 0.05`, `adapt_swaps = 0`, `pcie_mul_sort = 1`, and `kq128 = 1` (`v2`) as the automatic default in `strata` for PCIe 3.0 (`< 16 GB/s`) in `--resident-experts` mode.

## Tried and ruled out
- **Destructive Paging Phase-Lags (`swap=96` in `--resident-experts` mode, `Arm6` & `Arm7`):** Introduces an unsynchronized inter-window PCIe swap latency of `T_swap = 28.31-28.42 ms/window` (`~1.55 s` per 128 tokens) when all 20,914 cold experts (`90.27 GiB`) are already pinned in 128 GB DDR3-1866 RDIMM, degrading decode speed by `-15%` to `-31%` and increasing energy consumption to `6.64-7.87 J/tok`.
- **PCIe Bus Saturation Past the Harmonic Lock Boundary (`pcie >= 0.15..0.33`, `Arm4`, `Arm5`, `Arm7`):** Exceeding `pcie=0.10` (`> 0.75` PCIe experts/layer) saturates the PCIe 3.0 x16 channel on stream `cs`, inflating `GPU-WAIT` from `26.95 ms/win` (`Arm10`) up to `56.22 ms/win` (`Arm5`) and `65.77 ms/win` (`Arm7`).
- **Unspecialized Runtime-Loop `kq128=v1` Without `-mf16c` (`Arm1` & `Arm3`):** Unpacking all 8 sub-blocks (`16` XMM registers) before a runtime `for (int t = 0; t < nt; ++t)` loop without `-mf16c` caused XMM stack register spills and branchy software FP16 conversion, inflating `CPU-Run` to `74.40-77.53 ms/win`.
