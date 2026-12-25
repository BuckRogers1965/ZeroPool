# ZeroPool

**Unified Zero-Copy Heterogeneous Compute Architecture for Snapdragon X Elite (`x1e80100`) on Linux**
*"Zero Cool" — Named in honor of the 1995 film Hackers.*

## Overview

Modern heterogeneous SoCs—like the Qualcomm Snapdragon X Elite—physically share a single high-bandwidth LPDDR5x memory pool across the **Oryon CPU**, **Adreno X1-85 GPU**, and **Hexagon V73 NPU (cDSP)**. Yet traditional software stacks treat each accelerator as an isolated island with its own private memory allocator, forcing developers to serialize, `memcpy`, and bounce buffers back and forth across subsystems.

ZeroPool eliminates memory fragmentation and cross-device copies by establishing persistent `/dev/dma_heap/system` memory pools mapped once into all three execution engines:

1. **Oryon CPU** via `mmap()` + `DMA_BUF_IOCTL_SYNC`
2. **Adreno X1-85 GPU** via Vulkan `VK_KHR_external_memory_fd` / `VK_EXT_external_memory_dma_buf`
3. **Hexagon V73 NPU** via Linux FastRPC (`libcdsprpc`) + `fastrpc_mmap()`

Every processor reads and writes shared physical pages **in-place** and passes only atomic pool ownership down the assembly line—strictly zero copies and zero host bounce buffers from input to output.

## Why Stopping Memory Fragmentation Matters

When heterogeneous runtimes partition unified physical RAM into static, core-assigned pools (one heap for CPU tensors, a separate Vulkan/OpenCL allocation for the GPU, and isolated RPC buffers for the NPU), three structural bottlenecks emerge:

1. **Artificial Capacity Starvation:** On a 16 GB or 32 GB unified-memory laptop, carving memory into rigid per-accelerator budgets prevents large models or working sets from utilizing free physical RAM sitting idle in another subsystem's pool.
2. **Bandwidth & Power Tax from Redundant Copies:** Copying multi-megabyte or multi-gigabyte tensors between CPU, GPU, and NPU buffers burns LPDDR5x memory bandwidth, stalls compute pipelines on cache flushes, and drains battery life—defeating the primary hardware advantage of an integrated SoC.
3. **IOMMU / SMMU Page-Table Churn:** Repeatedly allocating, mapping, and tearing down scatter-gather buffers per call adds driver latency. Persistent ZeroPool pools map physical pages into each device's SMMU once at startup and pass lightweight pool indices across stages.

## Progress & Verified Milestones (`omarchy`, Dell Latitude 7455)

### Phase 1 — Unified Zero-Copy Proof of Concept (`proof_of_concept2/`)
Validates end-to-end zero-copy execution across all three processors on retail Snapdragon X Elite hardware running Linux (`aarch64`):
- **Single Physical Arena (`fd`):** Allocates a contiguous `/dev/dma_heap/system` buffer with non-overlapping slices (`Slice A`, `Slice B`, `Slice C`).
- **Signed PD NPU Dispatch:** Executes production-signed Hexagon V73 HVX kernels (`libbenchmark_skel.so`) directly against SMMU-mapped `dma_heap` slices.
- **3-Stage Pipeline (Zero `memcpy`):** Oryon CPU writes `Slice A` → Adreno X1-85 Vulkan compute shader writes `Slice B` → Hexagon V73 HVX FFT1024 writes `Slice C` → Oryon CPU verifies in-place.

### Phase 3 — Multi-Pool Zero-Copy STFT Assembly Line (`phase3/`)
Scales ZeroPool to a real audio spectrogram & transient-detection pipeline over up to 32 persistent 16 MB `/dev/dma_heap/system` pools (`phase3/PHASE3_WRITEUP.md`):
- Direct zero-copy synthesis into `Region A`, Adreno Vulkan preprocessing & coalesced column-IFFT postprocessing, Hexagon V73 VTCM 2D FFT (`benchmark_fft1024_vtcm`), and 4 Oryon CPU analysis workers reading `Region D` in-place.
- **60 s (`--pools 16 --batch 512`):** `242.91 ms` (`21,267 fps`, **2.41×** faster than CPU-only, `2.88×` stage overlap, `99.8%` peak-bin / `0.14 dB` mean delta).
- **120 s (`--pools 16 --batch 1024`):** `448.19 ms` (`23,057 fps`, **2.61×** faster than CPU-only, `99.7%` peak-bin / `0.14 dB` mean delta).

### Phase 4 — Self-Balancing Heterogeneous Scheduler (`phase4/`)
Replaces the fixed single-lane pipeline with a **multi-lane, work-stealing, adaptive scheduler** over the same zero-copy pools (`phase4/PHASE4_WRITEUP.md`):
- **Multi-Lane Hexagon NPU:** Up to 4 concurrent FastRPC handles (`hvx_threads=2` verified required for full 1024×1024 frame accuracy), scaling dynamically to 3/4 active lanes with **`4.17×` stage overlap** under `--no-spillover`.
- **Multi-Lane Async Adreno GPU + Fused Spillover STFT:** Per-lane Vulkan command pools/fences (**`4.61×`** scaling at 2 lanes, `1.71M fps` probe) plus a fused in-place GPU FFT (`shaders/stft_fft_gpu.comp`, `Region B -> D/E`) that lets idle Adreno lanes steal pools straight off `Q_FFT`.
- **Strict Atomic Pool Ownership & Adaptive `--auto-batch`:** C11 `atomic_compare_exchange_strong` pool state machine (ThreadSanitizer-clean, 60/60 stress runs) with live queue-driven batch sizing and `p50`/`p95`/`p99` pool latency telemetry.
- **Verified Phase 4 Benchmarks (16 × 16 MB pools, `99.7%–99.8%` peak-bin / `0.14 dB` across all modes):**
  - **60 s (`--batch 512`, work-stealing):** **`222.61 ms`** (`23,207 fps`, **2.71×** vs CPU-only — beating Phase 3's `242.91 ms`).
  - **60 s (`--batch 256`, work-stealing):** **`227.50 ms`** (`22,708 fps`, **2.62×** vs CPU-only — **1.84× faster** than Phase 3's `418.67 ms`, cutting `peak_in_flight` from `12` to `5`).
  - **60 s (`--batch 256 --no-spillover`, pure NPU):** **`247.71 ms`** (`20,855 fps`, **2.39×** vs CPU-only, `4.17×` overlap, `peak_lanes: NPU=3/4`).
  - **60 s & 120 s (`--auto-batch`, target `12 ms`):** **`10.95–11.12 ms` p50** per-pool turnaround (~67× faster than real time per 64-frame chunk; faster than a 60 Hz display frame).

## Repository Structure

```text
ZeroPool/
├── AGENTS.md                           # AI agent instructions pointing to ZeroPool skills
├── docs/
│   └── UNIFIED_CROSS_CORE_API.md       # Long-term goal: unified cross-core API, build targets & task grader
├── README.md                           # Project overview, architecture, and verified results
├── skills/
│   └── zeropool-programming/
│       └── SKILL.md                    # AI skill: zero-copy programming rules & anti-copy warnings
├── proof_of_concept2/                  # Phase 1: 3-stage CPU -> GPU -> NPU single-fd PoC
├── phase3/                             # Phase 3: Multi-pool zero-copy STFT assembly line
│   └── PHASE3_WRITEUP.md
└── phase4/                             # Phase 4: Multi-lane work-stealing scheduler + --auto-batch
    ├── PHASE4_PLAN.md
    └── PHASE4_WRITEUP.md
```

## AI Coding Skills

If you use AI coding agents on this repository, see [`AGENTS.md`](AGENTS.md) and [`skills/zeropool-programming/SKILL.md`](skills/zeropool-programming/SKILL.md). The skill documents the ZeroPool pool ownership model, Snapdragon X Elite hardware pitfalls, and explicit warnings to break the default habit of adding `memcpy` calls, staging buffers, or host bounce arrays.

## Building & Running

### Prerequisites
- Snapdragon X Elite (`x1e80100`) running Linux with `/dev/dma_heap/system` and `/dev/fastrpc-cdsp`
- Matching cDSP firmware (`qccdsp8380.mbn`), `fastrpc_shell_3`, and production-signed `libbenchmark_skel.so` in `/usr/lib/rfsa/adsp/cdsp/`
- `gcc`, `libcdsprpc`, `vulkan-headers`, `vulkan-icd-loader`, `mesa` (Turnip), and `glslang` (`glslangValidator`)

### Phase 4 (Self-Balancing Heterogeneous Scheduler)
```bash
cd phase4
./build.sh

# Hardware calibration & multi-lane probes
./build/zeropool_spec --calibrate
./build/zeropool_spec --probe-npu-lanes
./build/zeropool_spec --probe-gpu-lanes

# Throughput mode (NPU + GPU work-stealing)
./build/zeropool_spec --synth 60 --pools 16 --batch 512 --benchmark

# Low-latency adaptive mode (~11 ms p50 pool latency)
./build/zeropool_spec --synth 60 --pools 16 --auto-batch --min-batch 64 --max-batch 512 --target-latency-ms 12.0 --benchmark
```

### Phase 1 (`proof_of_concept2`)
```bash
cd proof_of_concept2
./build.sh --run
```

## Roadmap

- **Phase 1 (Complete):** Unified `dma_heap` arena allocation and zero-copy execution across CPU, Adreno GPU, and production-signed Hexagon NPU kernels.
- **Phase 3 (Complete):** Persistent multi-pool zero-copy STFT spectrogram & transient-detection assembly line (`2.61×` speedup over CPU-only).
- **Phase 4 (Complete):** Multi-lane Hexagon NPU + async Vulkan GPU, fused GPU spillover STFT, cross-core work-stealing scheduler, dynamic lane wake/park, and adaptive `--auto-batch` (`2.71×` peak throughput, `~11 ms` steady p50 latency).
- **Next (Planned):**
  - **Unified Cross-Core API (Long-Term Goal):** One shared memory pool and one execution API across CPU, GPU, and NPU where cores are treated as capability profiles and compiler targets, with runtime task grading for optimal core selection. See [`docs/UNIFIED_CROSS_CORE_API.md`](docs/UNIFIED_CROSS_CORE_API.md) for the full buffer, build-target, and task-grading specification.
  - Live streaming I/O (PipeWire/ALSA microphone capture or video frames directly into `Region A` with sub-5 ms end-to-end latency).
  - HMX tensor operations & Linux-signed QNN/ONNX Runtime graph execution over ZeroPool DMA-BUF pools.
