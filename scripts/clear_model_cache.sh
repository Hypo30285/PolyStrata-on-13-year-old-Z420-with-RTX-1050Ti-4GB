#!/usr/bin/env bash
# Clear Linux page cache for GGUF & safetensors model files on HP Z420 (60 GiB DDR3 RAM)
# Usage:
#   ./scripts/clear_model_cache.sh                                      # Evict ALL model files from RAM page cache
#   ./scripts/clear_model_cache.sh --keep <main.gguf> [--keep <mtp.gguf>] # Evict all model files EXCEPT specified paths

set -euo pipefail

KEEP_PATHS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--keep" && -n "${2:-}" ]]; then
        KEEP_PATHS+=("$(realpath -m "$2")")
        shift 2
    else
        shift
    fi
done

echo "=== [Before Clear] HP Z420 Memory & GGUF Page Cache ==="
free -h

python3 - "${KEEP_PATHS[@]}" <<'PY'
import os, sys

keeps = set(sys.argv[1:])
roots = [
    "/mnt/nvme_storage/ai_projects/strata_models",
    "/mnt/nvme_storage/models",
    "/mnt/storage_8tb_linux/models",
]
evicted_files = 0
evicted_bytes = 0
for root in roots:
    if not os.path.exists(root):
        continue
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if not (fn.endswith(".gguf") or fn.endswith(".safetensors")):
                continue
            p = os.path.realpath(os.path.join(dirpath, fn))
            if p in keeps:
                continue
            try:
                sz = os.path.getsize(p)
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
                if sz >= (100 << 20):
                    evicted_files += 1
                    evicted_bytes += sz
            except OSError:
                pass

print(f"Evicted {evicted_files} model file(s) ({evicted_bytes / (1024**3):.2f} GiB addressable) via POSIX_FADV_DONTNEED.")
PY

# Only call vm.drop_caches=3 when no --keep files were specified
if [[ ${#KEEP_PATHS[@]} -eq 0 ]]; then
    sync
    sudo -n sysctl -w vm.drop_caches=3 >/dev/null 2>&1 || true
fi

echo "=== [After Clear] HP Z420 Memory & Active GGUF Residency ==="
free -h
fincore /mnt/nvme_storage/ai_projects/strata_models/64gb_out_of_core/*.gguf \
        /mnt/nvme_storage/ai_projects/strata_models/ornith-APEX-I-QUALITY/*.gguf 2>/dev/null || true
