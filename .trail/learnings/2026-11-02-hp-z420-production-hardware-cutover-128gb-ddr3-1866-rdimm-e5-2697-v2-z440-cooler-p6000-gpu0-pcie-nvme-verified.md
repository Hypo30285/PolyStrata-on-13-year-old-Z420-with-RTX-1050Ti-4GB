---
title: "HP Z420 Production Hardware Cutover: 128GB DDR3-1866 RDIMM, E5-2697 v2, Z440 Cooler, P6000 GPU0 & PCIe NVMe Verified"
kind: decision
author: Tom & Antigravity
date: 2026-11-02
touches:
  - Makefile
  - config/system_state.json
  - config/strata-ornith-dual-pascal.json
  - /etc/systemd/system/z420-gpu-power-cap.service
  - /etc/default/grub
---

## Decided

- **Memory Subsystem (128 GB 1866 MT/s Quad-Channel):**
  - Fully populated and validated 8x 16GB Samsung DDR3-1866 (PC3-14900R, 2Rx4) ECC Registered RDIMMs (`M393B2G70DB0-CMA`).
  - Successfully mapped all 131,072 MB (~124+ GiB usable) across four direct-attach memory channels on the Xeon CPU0 IMC.
  - Achieved theoretical quad-channel throughput of 59.7 GB/s (+40% lift over previous 1333 MT/s baseline), resolving host-RAM MoE routing overhead.
  - P92 Memory Airflow Guide and Fan securely snapped into place over all 8 slots, maintaining passive-to-active thermal stability.

- **CPU & Thermal Dissipation (Xeon E5-2697 v2 + Lapped Z440 Heatsink):**
  - Retired Sandy Bridge-EP E5-2690 v1; seated 12-Core / 24-Thread Ivy Bridge-EP Intel Xeon E5-2697 v2 (30 MiB L3 cache, 130W TDP).
  - Lapped HP Z440 workstation heatsink installed with Honeywell phase-change material (PTM7950) on 5-pin CPU fan header 25 with pin overhang; idle thermals steady at 30°C–38°C across all 12 cores.
  - Toolchain instruction set floor updated: AVX2/FMA3 disabled to prevent SIGILL faults, with hardware half-precision float conversion (`-mf16c`) unlocked:
    - Host build flags: `-march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma -O3`.
    - llama.cpp / strata-poly rebuild: `-DGGML_F16C=ON`.

- **Primary Compute GPU (NVIDIA Quadro P6000 24GB ECC - GPU0):**
  - Verified NVIDIA Quadro P6000 24GB GDDR5X ECC (`GP102`, `sm_61`, `0000:05:00.0`) seated in Slot 2 (PCIe 3.0 x16).
  - PCIe link trained at Gen3 x16 (8.0 GT/s, width x16) under compute load with ~12–13 GB/s pinned DMA transfers.
  - Power capped persistently via `/etc/systemd/system/z420-gpu-power-cap.service` (`nvidia-smi -pm 1 && nvidia-smi -i 0 -pl 150` on 600W PSU, or `175W` on upgraded 1000W PSU).
  - Display pinned strictly to Slot 2 (`/etc/X11/xorg.conf.d/10-z420-slot2-display.conf`) reserving 23,950+ MiB VRAM for inference.

- **Storage Pipeline (PCIe NVMe /mnt/nvme_storage):**
  - Single-slot M.2 PCIe carrier seated in Slot 4 (PCIe 3.0 x8), operating cool at full Gen3 x4 link rate (~3.5 GB/s sequential reads).
  - Mounted cleanly at `/mnt/nvme_storage` for active model weights, GGUF arenas, and vector database embeddings.

## Guardrail

- Never mix UDIMM/LRDIMM modules with the 16GB RDIMMs (triggers 5-beep POST halt).
- Keep `rdblacklist=nouveau nouveau.modeset=0 iommu=pt` in `/etc/default/grub` for Pascal driver stability and unthrottled C602 PCIe DMA.
- Do not attach SLI bridges when GPU1 (P6000 #2) is added into Slot 5; multi-GPU P2P must remain over GPUDirect BAR1 DMA.
