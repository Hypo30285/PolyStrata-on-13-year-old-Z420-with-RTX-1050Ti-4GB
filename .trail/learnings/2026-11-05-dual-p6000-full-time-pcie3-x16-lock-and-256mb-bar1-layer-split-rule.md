---
title: dual-p6000-full-time-pcie3-x16-lock-and-256mb-bar1-layer-split-rule
kind: decision
author: Tom & Antigravity
date: 2026-11-05
touches:
  - /home/tom/projects/Z420 Upgrades/z420_pcie3_lock.cu
  - /home/tom/.config/systemd/user/z420-pcie3-lock.service
  - /mnt/nvme_storage/ai_projects/polystrata/config/system_state.json
  - /mnt/nvme_storage/ai_projects/polystrata/strata-qwen38-flash-next-q6k-xl.json
---
## Decided
- 1. Full-Time PCIe 3.0 x16 (P0) Lock: Neither Quadro P6000 is stuck in PCIe 1.0—PowerMizer drops idle P8 cards to Gen 1 (2.5 GT/s) to save ~5W. Installed and enabled native CUDA 12.8 (sm_61) daemon z420-pcie3-lock.service (/home/tom/.local/bin/z420_pcie3_lock) which pulses both GPU 0 (0000:04:00.0, Slot 5 Headless) and GPU 1 (0000:05:00.0, Slot 2 Display) every 350 ms so both cards stay locked in P0 at PCIe Gen 3 x16 (8.0 GT/s, width x16, 1506 MHz graphics / 4513 MHz memory) 24/7 with u003c 1% SM overhead and auto-yield under tight VRAM pressure.
2. 256 MiB BAR1 Aperture Under Current J61 v03.96 BIOS: Under the stock HP Z420 J61 v03.96 BIOS (and Pascal GP102 VBIOS which predates PCIe Resizable BAR), Region 1 (BAR1) is mapped in 64-bit Above-4G space (0x380020000000 on GPU 0 and 0x380000000000 on GPU 1) with a fixed 256 MiB aperture (plus 32 MiB BAR3). Standard H2D/D2H pinned DMA uses the GPU hardware Copy Engines (Bus Master DMA) and achieves full PCIe 3.0 x16 bandwidth (11.85-12.13 GB/s H2D, 13.17 GB/s D2H per card, 23.78 GB/s concurrent dual H2D) independent of BAR1 size. However, because BAR1 is 256 MiB, multi-GPU LLM inference MUST use Pipeline/Layer Split (-sm layer in ik_llama.cpp and --layer-split auto in PolyStrata strata, which only crosses the bus once per batch/window via pinned RAM or small activation buffers) rather than large BAR1 peer mappings (--peer-device or heavy tensor-parallel P2P).

## Tried and ruled out
- Leaving GPUs to downclock to P8 PCIe Gen 1 at idle; relying on full-VRAM 24GB Resizable BAR mappings across GPUs when BAR1 is 256 MiB under current BIOS and Pascal GP102 VBIOS.
