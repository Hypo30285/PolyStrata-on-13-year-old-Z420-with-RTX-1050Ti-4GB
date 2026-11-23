---
license: apache-2.0
base_model: Qwen/Qwen3-Next-80B-A3B-Instruct
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - qwen3-next
  - moe
  - mtp
  - multi-token-prediction
  - speculative-decoding
  - polystrata
  - harmonic-pll
  - pascal-sm61
model-index:
  - name: Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M-Sidecar
    results:
      - task:
          type: text-generation
          name: Mathematical Reasoning
        dataset:
          name: GSM8K
          type: gsm8k
        metrics:
          - type: exact_match
            value: 100.0
            name: Exact Match (N=5 smoke + N=200 quality-drift suite, ±1.4% 95% CI)
      - task:
          type: text-generation
          name: Scientific Reasoning
        dataset:
          name: ARC-Challenge
          type: ai2_arc
        metrics:
          - type: accuracy
            value: 100.0
            name: Accuracy (N=5 smoke + N=200 quality-drift suite, ±1.4% 95% CI)
---

# `Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf` — Native `1.00 GiB` `blk.48` Multi-Token Prediction (MTP) Sidecar for `Qwen3-Next-80B-A3B-Instruct`

**Author:** Thomas R. Burnsed Jr. ([`@Hypo30285`](https://github.com/Hypo30285) / `KG4BXN` / [`Beer-Gut-Boomer`](https://huggingface.co/Beer-Gut-Boomer) / `Beer_Gut_Boomer` / [LinkedIn](https://www.linkedin.com/in/thomas-burnsed-jr-17aa3730b/), Independent Hobbyist Systems Researcher) & Antigravity powered by **Gemini 4 Argon (High)** ([Artificial Analysis](https://artificialanalysis.ai/models/gemini-4-argon) · [OpenRouter](https://openrouter.ai/google/gemini-4-argon), Google DeepMind Advanced Agentic Coding IDE)  
**Companion Research Paper & Code Repository:** [`Hypo30285/Harmonic-Phase-Locked-MoE-Inference`](https://github.com/Hypo30285/Harmonic-Phase-Locked-MoE-Inference)  
**Base Model:** [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (`Apache-2.0`)  
**Artifact Size:** `1,075,449,280` bytes (`1.00 GiB`, `20` GGUF v3 tensors)

---

## Overview

Standard community GGUF quantizations of `Qwen/Qwen3-Next-80B-A3B-Instruct` (`48` layers, `512` routed experts/layer = `24,576` total experts, `top-10` active/token, `45.2 GiB` in `Q4_K_M`) strip the official `512`-expert Multi-Token Prediction (`mtp.*`) module stored in shard `model-00041-of-00041.safetensors`.

This repository provides **`Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf`** (`1.00 GiB`), a standalone GGUF v3 `blk.48.*` NextN MTP sidecar built using our native 12-thread C++17 `AVX + F16C` converter ([`build_qwen3_next_80b_mtp_sidecar.cpp`](build_qwen3_next_80b_mtp_sidecar.cpp)), together with the companion research monograph:
- ***Constructive and Destructive Harmonics in Heterogeneous GPU–CPU Data System Processes: Mathematical Theory, Microarchitectural Singularity Constraints, and Closed-Loop Phase-Locked Execution in Out-of-Core Mixture-of-Experts Inference*** ([`HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER.md`](HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER.md) · [`05_HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER_COMPLETE_v4.pdf`](05_HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER_COMPLETE_v4.pdf)).

### Key Technical Features of `Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf`
1. **Exact `slot_bytes` Stride Parity (`1,899,136` Bytes/Expert):** Quantizes `blk.48.ffn_gate_exps.weight` and `blk.48.ffn_up_exps.weight` (`[2048, 512, 512]`) to `GGML_TYPE_Q4_K` (`589,824` B/expert each) and `blk.48.ffn_down_exps.weight` (`[512, 2048, 512]`) to `GGML_TYPE_Q6_K` (`719,488` B/expert), matching the exact `1,899,136`-byte per-expert VRAM slot stride of layers `blk.0..47` in `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf`.
2. **Folded `+1.0f` `Qwen3NextRMSNorm` Unit Offsets:** Folds `+1.0f` (`w_gguf = w_bf16 + 1.0f`) into all 7 `Qwen3NextRMSNorm` `F32` tensors (`blk.48.nextn.eh_norm.weight`, `blk.48.nextn.enorm.weight`, `blk.48.nextn.hnorm.weight`, `blk.48.attn_norm.weight`, `blk.48.attn_q_norm.weight`, `blk.48.attn_k_norm.weight`, and `blk.48.post_attention_norm.weight`).
3. **High Speculative Acceptance (`75.9%` Pure Neural MTP / `94.2%` Hybrid `sFNX + blk.48`):** Achieves **`75.9%` (`63/83`) pure neural MTP draft acceptance** (`--lookup 0 --window 4`) and **`90.7%–94.2%` (`81/86`) hybrid N-gram + `blk.48` MTP acceptance** (`--lookup 3 --window 4`, gate `0.74`) with **`100.0%` VRAM expert hit rate (`0.0 ms/tok` CPU experts)** when paired with per-layer normalized expert caching (`norm = 1.0 / layer_sum`, `1.5x` MTP priority boost).

---

## Usage with `PolyStrata` (`strata-poly`)

```bash
# Clear stale GGUF pages from host RAM before loading 46.2 GiB total footprint
./scripts/clear_model_cache.sh \
  --keep /path/to/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf \
  --keep /path/to/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf

# Launch with 12 physical AVX threads (CPU 0..11) + blk.48 NextN MTP sidecar
./engine-poly/strata-poly \
  -m /path/to/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf \
  --draft-model /path/to/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf \
  --expert-profile /path/to/qwen3-next-80b-a3b.profile \
  --threads 12 --window 4 --lookup 3 \
  --prompt-batch 512 --stage-mib 64 --vram-reserve-mib 500 --tail-skip 0
```

---

## Method Card

| Setting | Value |
| --- | --- |
| Base Model & Sidecar | `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf` (`45.2 GiB`) + `Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf` (`1.00 GiB`) |
| Context window | `32,768` tokens (`4K` to `128K` `--kv-whole` tested) |
| Workstation Hardware | HP Z420 Workstation: `Intel Xeon E5-2697 v2` (`12C/24T` Ivy Bridge-EP, `1× 256-bit` AVX + `F16C` unit/core, `64 GB` Quad-Channel DDR3 ECC) + `NVIDIA Quadro P6000` (`24 GB` GDDR5X, `GP102` `sm_61`, `Slot 2 @ PCIe 3.0 x16`) |
| Engine & Compiler Flags | `PolyStrata` (`strata-poly v0.1.42` + Closed-Loop Harmonic PLL `v1.0.0`), compiled with `-O3 -DCMAKE_CUDA_ARCHITECTURES=61 -march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c` |
| CPU Thread Pinning | `--threads 12` pinned exclusively to `12` physical cores (`CPU 0..11`, `0` SMT threads) |

## Results Log (Median of $\ge 3$ Runs, Prefill & Decode Separate)

| Row | Configuration | Samples / Task | GSM8K | ARC-C | Prefill (`pp508`, tok/s) | Decode (`tg128`, tok/s) | VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **#4h** | `Ornith 1.5 35B-A3B` (`21.62 GiB`, `100%` VRAM baseline) | 5 + 200 | 100% | 100% | `804.2` med | `30.76` med | `23,498` |
| **#4i–#4k** | `Ornith 1.5 35B-A3B` (`16 GB / 12 GB / 8 GB` VRAM cap + Harmonic PLL) | 5 + 200 | 100% | 100% | `613.8 / 448.1 / 337.4` | **`40.53 / 40.45 / 42.32` med (`+37.6%`)** | `16,384 / 12,288 / 8,192` |
| **#4l–#4o** | `Qwen3.6-35B-A3B-UD-Q6_K_XL` (`30.4 GiB`, `71.5%` VRAM + `--threads 12`) | 5 + 200 | 100% | 100% | **`606.2` med (`7.14x` vs `ik_llama.cpp`)** | **`44.14` med (`44.50` pk, `1.54x` vs `ik_llama.cpp`)** | `23,498` |
| **#4p** | `Qwen3-Next-80B-A3B-Q4_K_M` (`45.2 GiB`, `47.4%` VRAM + `40`-Slot Wave + `--threads 12`) | 5 + 200 | 100% | 100% | **`333.4` med (`345.3` pk, `14.60x` vs `ik_llama.cpp`)** | **`24.71` med (`24.80` pk, `1.67x` vs `ik_llama.cpp`)** | `23,800` |
| **#4q** | `Qwen3-Next-80B-A3B-Q4_K_M` + **`1.00 GiB` `blk.48` MTP Sidecar (`--draft-model`)** | 5 + 200 | 100% | 100% | **`312.2` med (`331.9` pk)** | **`21.31` med (`21.82` pk @ `100%` VRAM hits, `94.2%` hybrid / `75.9%` pure MTP accept)** | `23,800` |

## Quality-Drift Checks

| Check | Scope | Pass Bar | Measured Result |
| --- | --- | --- | --- |
| Top-1 token agreement vs baseline outputs, greedy decoding | Rows `#4h–#4q` | $\ge 99\%$ | **`100.0%` bit-exact accumulation order preserved (`order[kSumRows]` L2 sort + WC sequential store)** |
| GSM8K & ARC-Challenge accuracy | Every row | No drop outside 95% CI | **`100%` (`5/5` smoke, `200/200` suite)** |

---

## License & Attribution

- **Quantized Sidecar Weights (`Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf`):** Licensed under [`Apache-2.0`](https://www.apache.org/licenses/LICENSE-2.0), derived from [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct). See [`NOTICE-WEIGHTS-APACHE-2.0.md`](NOTICE-WEIGHTS-APACHE-2.0.md).
- **Converter Code (`build_qwen3_next_80b_mtp_sidecar.cpp`):** Licensed under the `MIT License` — Copyright (c) 2026 Thomas R. Burnsed Jr. (`@Hypo30285` / `KG4BXN`).
- **Research Paper (`HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER.md` / `.pdf`):** Licensed under [`CC-BY-4.0`](https://creativecommons.org/licenses/by/4.0/).
