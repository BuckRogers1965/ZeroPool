# ZeroPool Phase 4 — Self-Balancing Heterogeneous Scheduler Writeup

## Overview

Phase 4 turns ZeroPool from a fixed, single-lane assembly line (Phase 3) into a **self-balancing, multi-lane heterogeneous runtime** across all three compute engines of the Qualcomm Snapdragon X Elite—**Oryon CPU**, **Adreno X1-85 GPU**, and **Hexagon V73 cDSP NPU**—while strictly preserving ZeroPool's core invariant:

> **Zero copies and zero host bounce buffers across all three cores.** Every persistent 16 MB `/dev/dma_heap/system` pool is pre-mapped once into CPU (`mmap`), Adreno Vulkan (`VK_KHR_external_memory_fd`), and Hexagon FastRPC (`fastrpc_mmap`). Processors read and write pools directly in-place and pass only atomic pool ownership down the pipeline.

All benchmarks and verification runs below were captured directly on `omarchy` (Dell Latitude 7455, Linux `aarch64`, Snapdragon X Elite).

---

## What Changed From Phase 3 to Phase 4

In Phase 3, a single NPU lane and single GPU command queue ran with a fixed `--batch` size. At `--batch 256` on 60 s audio, the single NPU lane fell behind the fill thread (`418.67 ms`, `peak_in_flight=12`), requiring manual `--batch` tuning (`512` or `1024`) to reach `242.91 ms` (`2.41x` over CPU-only).

Phase 4 removes that single-accelerator bottleneck and manual tuning across three milestones:

### Milestone 1 — Multi-Lane Hexagon NPU (`--probe-npu-lanes`)
- Added `ZP_MAX_NPU_LANES 4`, `zp_npu_lane_open` / `zp_npu_lane_close`, and `zp_npu_fft1024_batch_thr` so up to 4 independent FastRPC handles execute `benchmark_fft1024_vtcm` concurrently on separate DMA-BUF pools.
- **Hardware probe (16 batches across 4 pools, `rc=0x0`, `4/4 MATCH` at bin 23):**
  - `1 lane × thr=2`: `297.06 ms` (`18.57 ms/batch`, `55,153 fps`, `1.00x`)
  - `2 lanes × thr=1`: `142.54 ms` (`8.91 ms/batch`, `114,942 fps`, `2.08x`)
  - `4 lanes × thr=1`: `82.22 ms` (`5.14 ms/batch`, `199,260 fps`, `3.61x`)
- **Critical hardware finding (`hvx_threads=2`):** Full-frame `[VERIFY]` during Milestone 3 caught that calling `benchmark_fft1024_vtcm` with `hvx_threads=1` (`0x0100`) diverged on roughly half the frames (`49.8%` peak-bin agreement, `41.63 dB` mean delta)—something `--probe-npu-lanes` missed because it filled all rows identically and verified only row 0. Restoring `hvx_threads=2` (`0x0200`) in `sched_npu_worker` returned all NPU batches to **`99.8%` peak-bin agreement and `0.14 dB` mean delta** while still scaling dynamically to 3/4 concurrent NPU lanes (`4.17x` stage overlap).

### Milestone 2 — Multi-Lane Async Vulkan GPU + Fused Spillover STFT (`--probe-gpu-lanes`)
- Added `ZP_MAX_GPU_LANES 4` with per-lane `VkCommandPool`, `VkCommandBuffer`, and `VkFence` (locking `queue_mu` only around `vkQueueSubmit`).
- Added a fused, in-place Adreno compute shader (`shaders/stft_fft_gpu.comp`) that reads windowed frames from `Region B` and writes spectrogram magnitudes and power directly into `Region D` and `Region E` (`scale_norm = 65026.0f`), bypassing the NPU + GPU postprocess hop with zero extra memory traffic.
- **Hardware probe (5 s accuracy + 16 batches × 1,024 frames scaling):**
  - Accuracy: `425/429 (99.1%)` peak-bin agreement, **`0.14 dB` mean |dB delta|** in `0.95 ms`.
  - `1 lane`: `44.15 ms` (`2.76 ms/batch`, `371,097 fps`, `1.00x`)
  - `2 lanes`: **`9.57 ms`** (`0.598 ms/batch`, **`1,711,482 fps`, `4.61x`**)
  - `4 lanes`: `10.40 ms` (`0.650 ms/batch`, `1,575,690 fps`, `4.25x`)

### Milestone 3 — Self-Balancing Work-Stealing Scheduler & Adaptive `--auto-batch`
- Implemented `src/zp_sched.h` and `src/zp_sched.c` and integrated them into `src/main.c` and `build.sh`:
  - **Strict atomic pool ownership:** Every state transition (`FREE -> FILL -> GPU_PRE -> FFT_NPU -> GPU_POST -> ANALYZE -> FREE` or `GPU_PRE -> FFT_GPU -> ANALYZE -> FREE`) is enforced with C11 `atomic_compare_exchange_strong` (acquire-release), aborting immediately on any ownership violation.
  - **Dynamic lane wake/park:** Pre-opens `--npu-lanes K` (default `4`, `thr=2`) and `--gpu-lanes M` (default `2`) at startup, starting at 1 active lane each and waking additional lanes automatically when queue depth reaches `>= 2`.
  - **Cross-core work-stealing on `Q_FFT`:** GPU lanes prioritize `Q_GPU_POST` → `Q_GPU_PRE` → stealing pools straight off `Q_FFT` via `zp_gpu_spillover_fft_lane` into `Q_ANALYZE` (disableable with `--no-spillover`). Four Oryon CPU Analyze workers read `Region D` directly in-place.
  - **Adaptive `--auto-batch` controller:** Dynamically steps batch size (`--min-batch`, `--max-batch`, `--target-latency-ms`, default `12.0 ms`) down by 2× when `Q_FFT <= 1` for low latency and up by 2× when queues build up and all lanes are awake. Uses per-pool `pool_dirty_rows[]` trailing-row zeroing and per-job `job_f_base[]` indexing for exact cross-batch spectral flux across variable batch sizes.
  - **Latency & scheduler telemetry:** Records per-pool `t_done - t_fill_start` and reports `p50`/`p95`/`p99` ms alongside `npu_batches`, `gpu_steals`, `peak_lanes`, `peak_in_flight`, and `overlap`.
  - **Verification:** Compiled cleanly with `-O2 -Wall -Wextra -Werror`, passed 60/60 multi-threaded deadlock stress runs, and passed ThreadSanitizer (`-fsanitize=thread`) with zero data races.

---

## Final Hardware Benchmark Sweep (`omarchy`)

All runs below use `16 × 16 MB` persistent DMA-BUF pools (`NPU=4 thr=2`, `GPU=2`), verified frame-by-frame against the single-threaded CPU reference:

| Configuration | Audio | Wall Time | Throughput | Speedup vs CPU | Overlap | NPU / GPU Steals | Peak Lanes (NPU / GPU) | Pool Latency (`p50` / `p95` / `p99`) | `[VERIFY]` Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 3 baseline** (`--batch 256`) | 60 s | 418.67 ms | 12,339 fps | — | — | 21 / 0 | 1 / 1 | `peak_in_flight=12` | — |
| **Phase 3 baseline** (`--batch 512`) | 60 s | 242.91 ms | 21,267 fps | 2.41× | 2.88× | 11 / 0 | 1 / 1 | — | 99.8% / 0.14 dB |
| **Phase 4** `--batch 256 --no-spillover` | 60 s | **247.71 ms** | 20,855 fps | **2.39×** | **4.17×** | 21 / 0 | **3/4** / 2/2 | 52.81 / 67.23 / 67.98 ms | **99.8% / 0.14 dB** |
| **Phase 4** `--batch 256` (work-steal) | 60 s | **227.50 ms** | 22,708 fps | **2.62×** | 2.64× | 3 / 18 | 1/4 / 2/2 | **27.00** / 52.66 / 55.45 ms | **99.8% / 0.14 dB** |
| **Phase 4** `--batch 512` (work-steal) | 60 s | **222.61 ms** | **23,207 fps** | **2.71×** | 2.09× | 0 / 11 | 1/4 / 1/2 | 47.09 / 51.17 / 51.17 ms | **99.8% / 0.14 dB** |
| **Phase 4** `--auto-batch` (`64..512`, `12 ms`) | 60 s | **307.18 ms** | 16,818 fps | **1.95×** | 2.52× | 1 / 76 | 1/4 / 2/2 | **10.95 / 15.17** / 33.47 ms | **99.8% / 0.14 dB** |
| **Phase 4** `--auto-batch` (`64..1024`, `12 ms`) | 120 s | **618.21 ms** | 16,716 fps | **1.91×** | 2.77× | 8 / 150 | 1/4 / 2/2 | **11.12** / 30.30 / 35.60 ms | **99.7% / 0.14 dB** |

---

## Key Takeaways

1. **Bottleneck eliminated at small batches:** At `--batch 256`, Phase 4 cut wall-clock time from `418.67 ms` down to **`247.71 ms`** with pure multi-lane NPU (`1.69×` faster than Phase 3, `peak_lanes: NPU=3/4`, `4.17×` stage overlap) and **`227.50 ms`** with cross-core GPU work-stealing (`1.84×` faster than Phase 3, `peak_in_flight` cut from `12` to `5`, median pool latency halved from `52.81 ms` to `27.00 ms`).
2. **Peak throughput beat Phase 3 with zero copies:** At `--batch 512`, Phase 4 hit **`222.61 ms` (`23,207 fps`, `2.71×` vs CPU-only)**—beating Phase 3's `242.91 ms` (`2.41×`) at identical `99.8% / 0.14 dB` accuracy.
3. **Real-time `~11 ms` steady latency under `--auto-batch`:** Targeting `12.0 ms`, `--auto-batch` held **`10.95–11.12 ms` p50** per-pool turnaround (~67× faster than real time for each 64-frame / 0.74 s audio chunk, and faster than a single 60 Hz display frame), over **4× lower** per-pool latency than fixed batch 512.
4. **Adaptive heterogeneous dispatch:** On 1024-pt STFTs, Adreno's fused GPU FFT is fast enough that work-stealing naturally lets idle GPU lanes absorb most of `Q_FFT`, while `--no-spillover` proves the multi-lane NPU path independently scales to 3 concurrent lanes with `4.17×` overlap. The scheduler adapts automatically to whichever accelerator is faster or freer without changing a single memory layout.

---

## CLI Reference (Phase 4 Additions)

```bash
# Build
./build.sh

# Hardware probes
./build/zeropool_spec --calibrate
./build/zeropool_spec --probe-npu-lanes
./build/zeropool_spec --probe-gpu-lanes

# Throughput mode (work-stealing across NPU + GPU)
./build/zeropool_spec --synth 60 --pools 16 --batch 512 --benchmark

# NPU-only multi-lane mode (no GPU FFT spillover)
./build/zeropool_spec --synth 60 --pools 16 --batch 256 --no-spillover --benchmark

# Low-latency adaptive mode (~11 ms p50 pool latency)
./build/zeropool_spec --synth 60 --pools 16 --auto-batch --min-batch 64 --max-batch 512 --target-latency-ms 12.0 --benchmark
```

Additional scheduler flags: `--npu-lanes <1..4>` (default `4`), `--gpu-lanes <1..4>` (default `2`), `--no-spillover`, `--auto-batch`, `--min-batch <16..1024>`, `--max-batch <16..1024>`, `--target-latency-ms <float>`.
