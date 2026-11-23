---
title: polystrata-kindi-v030-sfnx-q4k-q6k-q8-p6000-optimum
kind: decision
author: Tom & Antigravity
date: 2026-10-31
touches:
  - src/poly_kindi_sfnx_single_and_dual.hpp
  - src/poly_sfnx_hybrid_ring.hpp
  - src/strata_z420_optimizations.hpp
  - tools/requant_ornith_p6000_q4k_q6k_q8.cpp
  - strata-ornith-p6000-optimum.json
  - src/kernels/cuda/native_mmvq.cu
  - src/poly/kernels.cu
  - src/poly/qwen35.cpp
  - src/poly/engine.cpp
  - src/poly/main.cpp
---
## Decided
- Upgraded native PolyStrata (`strata-poly v0.1.42+`) with Kindi v0.3.0 `fp64` RMSNorm (`rms_norm_kernel`), sFNX lock-free SPSC ring (`SfnxPcieRingBuffer`) + zero-VRAM N-gram drafting (`SfnxNgramDrafter::propose_ngram_drafts`), `ik_llama.cpp` 2-rows/CTA MMVQ (`ROWS = 2` in `launch_slots<F>`) + 4-plane aligned `Q6_K` (`native_q6_k_pack` / `native_q6_k_unpack`) + fused SwiGLU-Q8_1 quantization (`native_swiglu_rows_quantize_q8_1`), unlocked `blk.40` NextN MTP draft block (`Qwen35::check_draft_block()`), and built the `21.621 GiB` Zero-`IQ4_XS` `Ornith-1.5-35B-A3B-APEX-MTP-P6000-Optimum.gguf` (`90x Q4_K + 30x Q6_K + 3x Q8_0` routed experts, `100%` `10,496 / 10,496` experts in 24GB P6000 VRAM), reaching `804.2 tok/s` median prefill (`2.12x` faster) and `30.76 tok/s` median decode (`2.20x` faster) in `strata-poly` and `862.93 tok/s` `pp512` / `59.93 tok/s` `tg128` in `ik_llama.cpp`.

## Tried and ruled out
- Using 1050 Ti `IQ4_XS` non-linear LUT routed experts on the 24GB Quadro P6000 (`IQ4_XS` adds `kvalues_iq4nl` per-lane LUT overhead on GP102 and leaves 4.8 GB of 24GB GDDR5X unused), keeping `ncols <= 8` shape restriction on `Q8_1` quantization kernels, and blocking NextN MTP `blk.40` GDN draft block in `Qwen35::check_draft_block()`.
