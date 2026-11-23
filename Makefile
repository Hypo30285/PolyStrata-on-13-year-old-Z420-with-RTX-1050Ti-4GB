# HP Z420 PolyStrata Native Engine & Tools Makefile
# Production Hardware Cutover (2026-11-05 — Dual Quadro P6000 + 750W PSU):
#   - PSU: Corsair 750W PSU (via 24-pin to 18-pin HP Z420 ATX harness)
#   - CPU: Intel Xeon E5-2697 v2 (12C/24T Ivy Bridge-EP, 30 MiB L3, Lapped Z440 Heatsink + PTM7950)
#   - RAM: 128 GB (8x 16GB Samsung M393B2G70DB0-CMA DDR3-1866 PC3-14900R 2Rx4 ECC RDIMM, 59.7 GB/s Quad-Channel)
#   - GPU0 (CUDA 0): NVIDIA Quadro P6000 24GB GDDR5X (GP102, sm_61, Slot 5 PCIe 3.0 x16, 0000:04:00.0, Headless Compute)
#   - GPU1 (CUDA 1): NVIDIA Quadro P6000 24GB GDDR5X (GP102, sm_61, Slot 2 PCIe 3.0 x16, 0000:05:00.0, Display + Compute)
#   - Storage: PCIe NVMe (/mnt/nvme_storage, Slot 4 Gen3 x4) + 8TB HDD (/mnt/storage_8tb_linux)
#
# CRITICAL CUDA COMPILER GUARDRAIL FOR PASCAL GP102 (sm_61):
#   CUDA Toolkit < 13.0 (specifically CUDA 12.8 V12.8.93 at $(NVCC)) is REQUIRED when compiling
#   new CUDA kernels for the Quadro P6000. CUDA 13.0+ dropped support for the Pascal GP102 die
#   and compute_61 / sm_61 instruction set (__dp4a). Note: nvidia-smi shows "CUDA Version: 13.0"
#   only because Driver 580.178.04 supports up to the CUDA 13 runtime API (driver 13000 / runtime 12080).

CXX         := g++
NVCC        := /mnt/nvme_storage/ai_projects/polystrata/.venv/bin/nvcc
CUDA_FLAGS  := -arch=sm_61 -O3
IVY_FLAGS   := -march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma -O3
CXXFLAGS    := $(IVY_FLAGS) -std=c++17 -mtune=ivybridge -pthread
CMAKE_FLAGS := -DGGML_F16C=ON -DCMAKE_CUDA_COMPILER=$(NVCC) -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CXX_FLAGS="$(IVY_FLAGS)" -DCMAKE_C_FLAGS="$(IVY_FLAGS)"
JOBS        := 24

.PHONY: all ivybridge tools engine clean

all: ivybridge

ivybridge: tools engine

tools: tools/requant_ornith_p6000_q4k_q6k_q8

tools/requant_ornith_p6000_q4k_q6k_q8: tools/requant_ornith_p6000_q4k_q6k_q8.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

engine:
	bash tools/optimize_polystrata_native.sh

clean:
	rm -f tools/requant_ornith_p6000_q4k_q6k_q8
