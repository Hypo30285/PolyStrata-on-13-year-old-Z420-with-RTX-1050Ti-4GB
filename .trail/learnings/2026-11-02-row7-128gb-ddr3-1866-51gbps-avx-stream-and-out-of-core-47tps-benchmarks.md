---
title: row7-128gb-ddr3-1866-51gbps-avx-stream-and-out-of-core-47tps-benchmarks
kind: decision
author: Tom & Antigravity
date: 2026-11-02
touches:
  - docs/Z420_POLYSTRATA_EVAL_TRACKER.md
  - scripts/run_row7_128gb_ddr3_1866_bench.sh
  - src/tools/bench_ddr3_1866_avx_bw.cpp
  - bench/results/row_7_128gb_ddr3_1866/row7_128gb_out_of_core_results.json
---
## Decided
- Row #7 Out-of-Core (u003e24 GB VRAM) Benchmark Results on 128 GB Samsung DDR3-1866 ECC RDIMM (8x 16GB M393B2G70DB0-CMA PC3-14900R 2Rx4 Dual-Rank Interleaved):
  1. Sustained Quad-Channel DDR3-1866 AVX-1.0 STREAM Bandwidth (6 GiB working set): 51.01 GB/s AVX Read (85.4% of 59.73 GB/s theoretical peak), 42.72 GB/s Copy, 46.47 GB/s Triad on 12 Physical Xeon Cores (CPU 0..11, 0 SMT) — +19.6% above the entire 42.66 GB/s theoretical ceiling of 1333 MT/s DDR3.
  2. 30.4 GiB (32.61 GB) Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf:
     - Standard Out-of-Core (--vram-reserve-mib 500, 71.8% VRAM): Prefill (pp508) jumped +13.7% from 512.8 tok/s (Row #4o) to 583.20 tok/s med (594.30 peak); CPU cold-expert latency dropped -18.8% from 1.60 ms/tok to 1.30 ms/tok; decode 43.94 tok/s med (44.16 peak).
     - Heavy DDR3-1866 Spill (--vram-reserve-mib 16384 = 8 GB usable VRAM, 83.8% of model in DDR3-1866): Decode accelerated to 47.15 tok/s med (47.20 tok/s peak, +7.5% vs Row #4o 43.85 tok/s) as the 51.01 GB/s DDR3-1866 pipe absorbed 40.6% of active experts in 2.4-2.5 ms/tok and cut GPU router wait from 3.1 ms/tok down to 1.7 ms/tok.
     - ik_llama.cpp Out-of-Core (-ot CPU offload of 12/40 layers): Decode jumped +26.0% from 28.58 tok/s (Row #4l) to 36.02 ± 0.16 tok/s (prefill +6.2% from 84.93 to 90.20 tok/s); strata-poly still beats ik_llama.cpp by 1.31x decode (47.15 vs 36.02 tok/s) and 6.47x prefill (583.2 vs 90.2 tok/s).
  3. 45.2 GiB Qwen3-Next-80B-A3B-Instruct-Q4_K_M + 1.00 GiB blk.48 NextN MTP Sidecar (46.2 GiB total):
     - Warmed Profile (--no-draft): Prefill jumped +8.6% from 333.4 tok/s (Row #4p) to 362.10 tok/s med (364.50 peak).
     - Warmed Profile + blk.48 MTP Sidecar: Prefill jumped +15.6% from 312.2 tok/s (Row #4q) to 361.00 tok/s med (364.40 peak); decode rose +2.4% from 21.31 tok/s med (21.82 peak) to 21.82 tok/s med (22.01 peak).
     - Unprofiled Pure DDR3-1866 Spill (--lookup 0): CPU cold-expert latency dropped -40.1% from 14.7 ms/tok down to 8.8 ms/tok by Pass 3.
  4. Zero-Eviction Multi-Model Co-Residency (76.6 GiB combined = 30.4 GiB Qwen3.6-35B + 46.2 GiB Qwen3-Next-80B+blk.48): Both u003e24 GB models stay 100% co-resident in DDR3-1866 page cache simultaneously (83 GiB buff/cache, 32 GiB free, 0 B swap), enabling 9.6s hot-switching at 592.50 tok/s prefill (4.43x vs 64GB thrashing) and 44.09 tok/s decode (5.56x-8.16x vs 64GB thrashing) without needing clear_model_cache.sh.

## Tried and ruled out
- Do not run clear_model_cache.sh when switching between Qwen3.6-35B-A3B (30.4 GiB) and Qwen3-Next-80B-A3B (46.2 GiB) now that 128 GB DDR3-1866 (121.4 GiB usable) holds both models (76.6 GiB) simultaneously in RAM page cache with 32 GiB free headroom.
