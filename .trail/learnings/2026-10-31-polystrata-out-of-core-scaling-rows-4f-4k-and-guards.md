---
title: Master Oct 31 Trail Learnings — Engine Separation, Zero-Copy Write-Combined Router (_mm_stream_load_si128), Rows #4f..#4k Out-of-Core Scaling Curve (39.46 tok/s @ 73.4% DDR3 Spill), and GTK3 Tail-Skip Guardrail
kind: decision
author: Tom & Gemini
date: 2026-10-31
touches:
  - src/kernel_router.hpp
  - /mnt/nvme_storage/ai_projects/polystrata/bench/Z420_POLYSTRATA_EVAL_TRACKER.md
  - /mnt/nvme_storage/ai_projects/polystrata/include/strata/tail_skip_alert.hpp
  - tools/fetch_and_test_64gb_out_of_core_models.sh
  - /mnt/nvme_storage/ai_projects/z420-master.code-workspace
---

## Decided
1. **Strict Two-Engine Routing Architecture (`src/kernel_router.hpp`):**
   - **In-VRAM Models (`<= 23 GB` on 1x P6000; `<= 44-47 GB` on 2x P6000):** Route exclusively to custom Pascal `sm_61` (`cc=610`, `-DGGML_CUDA_FORCE_MMQ=ON`) `ik_llama.cpp` (`commit 9bb70bc+`) with `-ngl 99 -fa on -gr -ctk q8_0 -ctv q8_0 -c 32768 --spec-type mtp:n_max=1,p_min=0.0` and `OT_ARGS=()`. Verified **`989.33 t/s` `pp512` & `68.89 t/s` `tg128`** (`Row #4f`, `18.35 GiB`), **`953.65 t/s` `pp512` & `67.50 t/s` `tg128`** (`Row #4g`, `19.96 GiB`), and **`888.83 t/s` (`19.51 GiB`) / `862.93 t/s` (`20.77/21.62 GiB`) `pp512` & `61.12 t/s` / `59.93 t/s` `tg128` (`63.71 t/s` med Thinking REST, `16.56s` Lighteval)** on Zero-`IQ4_XS` pure arithmetic K-quants (`Q6_K`/`Q4_K`, `Row #4h`).
   - **Out-of-Core Models (`> 23 GB` on 1x P6000; `> 48 GB` on 2x P6000):** Route exclusively to **`PolyStrata` (`strata-poly v0.1.42+`)** with Kindi v0.3.0 `fp64` RMSNorm (`14.653 us`), `sFNX` 15-token N-gram drafting (`blk.40` GDN NextN MTP unlocked), `STRATA_Q6_PACKED=1`, Zero-Copy Mapped Write-Combined Router (`cudaHostAllocMapped | cudaHostAllocWriteCombined` + `_mm_stream_load_si128`), and 7:1 concurrent GPU + 24T Xeon E5-2697 v2 (`-march=ivybridge -mavx -mf16c`) `CpuExpertPool` overlap.
2. **Verified 4-Point Graduated Out-of-Core Scaling Curve (`Rows #4h..#4k` on 24GB Quadro P6000 + 64GB DDR3, `tail_skip=0`, 5/5 = 100% GSM8K & ARC-C):**
   - **Row #4h (`24 GB` Cap — `10,496/10,496 = 100.0%` VRAM, `0%` DDR3 Spill):** `804.20 t/s` med (`813.70` peak) `pp508` | `30.76 t/s` med (`31.03` peak) `tg128` | `0.0 ms/tok` CPU | `6.4 ms/tok` router wait | `23,484 MiB` VRAM.
   - **Row #4i (`--vram-reserve-mib 8192`: `16 GB` Cap — `7,039/10,496 = 67.1%` VRAM, `32.9%` DDR3 Spill):** `562.30 t/s` med (`577.40` peak) `pp508` | **`32.59 t/s` med (`34.71` peak, `+5.95%` vs `4h`)** `tg128` | `90.1%` VRAM hit rate (`+23.0%` power-law lift) | `0.8 ms/tok` CPU | `5.1 ms/tok` router wait | `16,816 MiB` VRAM (`150.19W` med @ `100%` GPU util).
   - **Row #4j (`--vram-reserve-mib 12288`: `12 GB` Cap — `4,945/10,496 = 47.1%` VRAM, `52.9%` DDR3 Spill):** `414.90 t/s` med (`420.40` peak) `pp508` | **`37.66 t/s` med (`38.84` peak, `+22.43%` vs `4h`, `1.95x` vs `4c`)** `tg128` | `78.7%` VRAM hit rate (`+31.6%` power-law lift) | `1.3 ms/tok` CPU | `3.8 ms/tok` router wait | `92.7%` MTP+sFNX accept | `12,687 MiB` VRAM (`154.87W` med @ `99%` GPU util).
   - **Row #4k (`--vram-reserve-mib 16384`: `8 GB` Cap — `2,788/10,496 = 26.6%` VRAM, `73.4%` DDR3 Spill):** `329.80 t/s` med (`330.60` peak) `pp508` | **`39.16 t/s` med (`39.46` peak, `+27.31%` vs `4h`, `2.03x` vs `4c`, `2.80x` vs `4a`)** `tg128` | `67.1%` VRAM hit rate (`+40.5%` power-law lift) | `2.0 ms/tok` CPU | `2.9 ms/tok` router wait | `92.7%` MTP+sFNX accept | `8,607 MiB` VRAM (`4.8 GiB` expert cache, `150.01W` med @ `97%` GPU util).
3. **Out-of-Core Model Tiers (64 GB DDR3 Now vs. 128 GB DDR3-1866 Upgrade) & Accuracy Guardrails:**
   - **64 GB DDR3 Tier (`<= 46 GiB` lockable `mmap`):** `Mixtral 8x7B Instruct Q6_K` (`~38.4 GB`), `Qwen3-Next-80B-A3B Q4_K_M` (`~42-45 GB`), and `Qwen2.5-57B-A14B Q4_K_M` (`~35-38 GB`) via `tools/fetch_and_test_64gb_out_of_core_models.sh`.
   - **128 GB PC3-14900R Tier (`~110 GiB` lockable `mmap`):** `Qwen3.8-Flash-Next UD-Q4_K_XL` (`58 GB`), `GLM-4.5-Air 106B Q4_K_M` (`66 GB`), `GLM 5.3 Flash Q6_K` (`114 GB`), and `Qwen3-235B-A22B Q3_K_M` (`104 GB`).
   - **Native GTK3 C-ABI `--tail-skip` Guardrail (`include/strata/tail_skip_alert.hpp`):** Algorithmically detects `tail_skip > 0` in `src/kernel_router.hpp` and triggers a native desktop warning via `dlopen("libgtk-3.so.0")` with zero Electron/Node/Python daemon overhead.
   - **Antigravity IDE Unattended Execution:** Use `/mnt/nvme_storage/ai_projects/z420-master.code-workspace` + `"chat.tools.terminal.autoApprove": {"/.*/": true}` so multi-folder builds and benchmarks never stall on permission dialogs.

## Tried and ruled out
- Using non-linear `IQ4_XS` lookup table quants for VRAM-resident experts on Quadro P6000 `sm_61` (stalls Pascal warps vs `__dp4a` arithmetic K-quants `Q6_K`/`Q4_K_M`/`Q8_0`).
- Engaging `--tail-skip 5` or `6` on the Quadro P6000 + Xeon E5-2697 v2 (degrades reasoning accuracy when 7:1 concurrent CPU/GPU overlap + Zero-Copy Write-Combined routing already achieves `39.16-39.46 tok/s` with `tail_skip: 0`).
- Running `58 GB` `UD-Q4_K_XL` on 64 GB system RAM (exceeds lockable DDR3 `mmap` budget after OS + conversation cache, forcing NVMe SSD paging at `7-8.5 tok/s`).
- Blocking `cudaMemcpy` router readbacks between `halves_[0]` and `halves_[1]` in `window()` (replaced by `cudaHostAllocMapped | cudaHostAllocWriteCombined` + `_mm_stream_load_si128`, cutting `router wait` from `6.4 ms` down to `2.9 ms/tok`).
