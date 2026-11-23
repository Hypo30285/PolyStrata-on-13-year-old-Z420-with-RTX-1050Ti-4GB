---
title: cuda-below-13-required-for-p6000-gp102-sm61-kernel-compilation
kind: decision
author: Tom & Antigravity
date: 2026-11-05
touches:
  - Makefile
  - CMakeLists.txt
  - tools/optimize_polystrata_native.sh
  - config/system_state.json
  - .trail/learnings/
---
## Decided
- Always compile CUDA kernels for the NVIDIA Quadro P6000 (Pascal GP102 die, Compute Capability 6.1 / sm_61, __dp4a) using a CUDA Toolkit below version 13.0 — specifically our pinned CUDA 12.8 compiler at /mnt/nvme_storage/ai_projects/polystrata/.venv/bin/nvcc (release 12.8, V12.8.93) with -DCMAKE_CUDA_COMPILER=/mnt/nvme_storage/ai_projects/polystrata/.venv/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_EXPERIMENTAL_SM60=ON (or nvcc -arch=sm_61). Although nvidia-smi on Driver 580.178.04 reports 'CUDA Version: 13.0' (driver runtime API ceiling: driver 13000 / runtime 12080), CUDA Toolkit 13.0+ permanently dropped compiler support for the Pascal GP102 architecture and sm_61 / compute_61 instruction set.

## Tried and ruled out
- Never install or invoke CUDA Toolkit 13.0+ nvcc to compile kernels for the Quadro P6000 (GP102 / sm_61); CUDA 13 nvcc rejects compute_61 / sm_61 and fails CMake/NVCC compilation.
