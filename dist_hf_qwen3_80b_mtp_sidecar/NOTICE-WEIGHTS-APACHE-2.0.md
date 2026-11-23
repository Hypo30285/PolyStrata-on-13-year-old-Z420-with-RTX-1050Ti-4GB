# Apache License 2.0 Notice for Quantized Model Sidecar Weights

**SPDX Identifier:** `Apache-2.0`  
**Canonical License URL:** [https://www.apache.org/licenses/LICENSE-2.0](https://www.apache.org/licenses/LICENSE-2.0)  
**Upstream Base Model:** [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (Copyright Alibaba Cloud / Qwen Team, licensed under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/LICENSE))  
**Derived Sidecar Artifact:** `Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf` (`1,075,449,280` bytes / `1.00 GiB`)  
**Hugging Face Repository:** [`Hypo30285/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M-Sidecar`](https://huggingface.co/Beer-Gut-Boomer/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M-Sidecar)

## Summary of Modifications (`Apache-2.0` Section 4(b) Notice)

The standalone Multi-Token Prediction (MTP) draft sidecar file `Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf` was derived from shard `model-00041-of-00041.safetensors` of [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) by **Thomas R. Burnsed Jr. (`@Hypo30285` / `KG4BXN` / `Beer_Gut_Boomer` — [LinkedIn](https://www.linkedin.com/in/thomas-burnsed-jr-17aa3730b/))** on November 1, 2026 using the native C++17 converter [`tools/build_qwen3_next_80b_mtp_sidecar.cpp`](tools/build_qwen3_next_80b_mtp_sidecar.cpp):

1. **Extraction of `mtp.*` into GGUF `blk.48.*` (`20` Tensors):** Extracted the official `512`-expert (`top-10` active) NextN Multi-Token Prediction layer (`mtp.*`) from `model-00041-of-00041.safetensors` and mapped all tensors to GGUF v3 `blk.48.*` layout compatible with `PolyStrata` (`strata-poly --draft-model`).
2. **Folding of `+1.0f` `Qwen3NextRMSNorm` Unit Offsets:** Folded the `+1.0f` unit offset (`w_gguf = w_bf16 + 1.0f`) into all 7 `Qwen3NextRMSNorm` F32 tensors (`blk.48.nextn.eh_norm.weight`, `blk.48.nextn.enorm.weight`, `blk.48.nextn.hnorm.weight`, `blk.48.attn_norm.weight`, `blk.48.attn_q_norm.weight`, `blk.48.attn_k_norm.weight`, and `blk.48.post_attention_norm.weight`).
3. **Matched `512`-Expert `Q4_K` / `Q6_K` Quantization (`slot_bytes = 1,899,136` Bytes):** Quantized `blk.48.ffn_gate_exps.weight` and `blk.48.ffn_up_exps.weight` (`[2048, 512, 512]`) to `GGML_TYPE_Q4_K` and `blk.48.ffn_down_exps.weight` (`[512, 2048, 512]`) to `GGML_TYPE_Q6_K` using 12-thread physical AVX + F16C quantization (`CPU 0..11`), matching the exact per-expert byte stride (`1,899,136` bytes/expert) of layers `blk.0..47` in `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf`.
