#!/usr/bin/env bash
# publish_hf_qwen3_80b_mtp_sidecar.sh
# Creates and uploads Beer-Gut-Boomer/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M-Sidecar to Hugging Face Hub
set -euo pipefail

if [[ -f "$HOME/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$HOME/.env"
    set +a
fi

PY_BIN="/mnt/nvme_storage/ai_projects/polystrata/.venv/bin/python3"
REPO_ID="Beer-Gut-Boomer/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M-Sidecar"
STAGE_DIR="/home/tom/projects/PolyStrata_Z420/dist_hf_qwen3_80b_mtp_sidecar"
GGUF_PATH="/mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf"

"$PY_BIN" - <<PYEOF
import os
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=os.environ.get("HF_TOKEN"))
who = api.whoami()
print(f"[1/4] Authenticated as Hugging Face user: {who.get('name')}")

repo_id = "${REPO_ID}"
stage_dir = Path("${STAGE_DIR}")
gguf_path = Path("${GGUF_PATH}")

print(f"[2/4] Ensuring public model repository {repo_id} exists...")
url = api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
print(f"      Repo URL: {url}")

print(f"[3/4] Uploading metadata, Model Card, C++17 converter, and Research Paper from {stage_dir}...")
for fname in [
    "README.md",
    "NOTICE-WEIGHTS-APACHE-2.0.md",
    "build_qwen3_next_80b_mtp_sidecar.cpp",
    "HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER.md",
    "05_HARMONIC_PHASE_LOCKED_EXECUTION_RESEARCH_PAPER_COMPLETE_v4.pdf",
]:
    fpath = stage_dir / fname
    print(f"  -> Uploading {fname} ({fpath.stat().st_size:,} bytes)...")
    api.upload_file(
        path_or_fileobj=str(fpath),
        path_in_repo=fname,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"v1.0.0: Add {fname}",
    )

print(f"[4/4] Uploading 1.00 GiB GGUF sidecar {gguf_path.name} ({gguf_path.stat().st_size:,} bytes)...")
api.upload_file(
    path_or_fileobj=str(gguf_path),
    path_in_repo=gguf_path.name,
    repo_id=repo_id,
    repo_type="model",
    commit_message="v1.0.0: Upload Qwen3-Next-80B-A3B-MTP-blk48-Q4_K_M.gguf (1.00 GiB blk.48 NextN MTP sidecar)",
)
print(f"Done! Published at: https://huggingface.co/{repo_id}")
PYEOF
