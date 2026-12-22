# ZeroPool Phase 3: Multi-Pool Zero-Copy Spectrogram on Snapdragon X Elite

## Overview

ZeroPool Phase 3 (`/home/jrogers/github/ZeroPool/phase3`) implements a real-time-capable audio STFT spectrogram and transient detector across all three compute processors on a Qualcomm Snapdragon X Elite (`omarchy`, Dell Latitude 7455):

- **Oryon CPU** (`mmap` direct read/write + 4-thread spectral analysis)
- **Adreno X1-85 GPU** (Vulkan compute via `VK_KHR_external_memory_fd`)
- **Hexagon V73 cDSP NPU** (FastRPC `fastrpc_mmap` + VTCM HVX 2D FFT)

All three processors operate on the exact same persistent 16 MB `/dev/dma_heap/system` physical memory pools with **zero copies** between stages.

---

## How the Pipeline Evolved

### 1. Single-Pool, Per-Frame Baseline
We started by importing one 16 MB `dma_heap` arena into CPU (`mmap`), Adreno (`VK_KHR_external_memory_fd`), and Hexagon (`fastrpc_mmap`). Disassembling `/usr/lib/rfsa/adsp/cdsp/libbenchmark_skel.so` revealed the exact FastCV `fcvFFTu8` contract:
- `1024×1024` `uint8` input (1 MB) -> `1024×2048` planar complex `int32` output (8 MB)
- Exact Q3 fixed-point scaling (`CPU/NPU = 0.1250`, `scale_norm = 520208.0f`)
- Safe HVX thread counts of `1` or `2` (`thr=4` crashes the cDSP PD)

Calibration hit 3/3 exact tone matches (440 / 1,000 / 4,000 Hz) and `99.8%` peak-bin agreement (`0.14 dB` mean delta), but running 1 frame per FastRPC call took **8,912.61 ms** for 5 s of audio (429 frames, 48.1 fps) due to 429 serial FastRPC round-trips (`8,362.41 ms`).

### 2. Cross-Core Mathematical Composition
Instead of leaving 1,023 rows of FastCV's `1024×1024` 2D FFT empty:
- **NPU (`src/zp_npu.c`)**: Switched to Method 18 (`benchmark_fft1024_vtcm`, 2 HVX threads) and packed up to **1,024 audio frames** into the 1 MB Region B matrix per FastRPC call (~16 ms wall-clock for 1,024 frames).
- **GPU (`shaders/stft_postprocess.comp`, `src/zp_gpu.c`)**: Added a coalesced 4-bin-per-workgroup Adreno compute shader running an in-place 10-stage 1,024-point column inverse FFT to undo the vertical FFT axis of `fcvFFTu8` and emit dB power (Region D) and Magma RGB (Region E) in one dispatch.
- **Arena layout (`src/zp_arena.h`)**: Packed contiguous `int16` PCM in Region A (2 MB) so a full 1,024-frame batch fits in 15 MB of each 16 MB `dma_heap` pool.

That dropped 5 s wall-clock from **8,912.61 ms to 56.73 ms** (**157x faster overall**, **429x faster NPU FFT**), with GPU+NPU compute beating the Oryon CPU by ~1.8x.

### 3. Multi-Pool Assembly Line
We allocated up to 32 persistent 16 MB `dma_heap` pools (`--pools N`, default 8), pre-mapped once at startup into CPU, Vulkan (`buffers[]`/`desc_sets[]`), and FastRPC (`fastrpc_mmap`), and passed only integer pool indices through thread-safe FIFO queues:

```text
Q_FREE -> CPU Fill -> Q_GPU_PRE -> Adreno Pre -> Q_NPU -> Hexagon VTCM FFT -> Q_GPU_POST -> Adreno Col-IFFT -> Q_ANALYZE -> 4x Oryon Analyze -> Q_FREE
```

Both `--pools N` (1–32) and `--batch N` (1–1,024) are configurable at runtime so pool turnover can be balanced against stage latency.

---

## Unlearning the `memcpy` Habit

Even on a project explicitly named ZeroPool, standard discrete-GPU habits kept creeping back in during early iterations:

1. **Host bounce-buffer reflex**: When CPU `analyze` measured slower on the `dma_heap` mapping than on `malloc` RAM, the first instinct was to `memcpy` Region D out into a cached host buffer instead of reading Region D directly in-place.
2. **Staging-buffer reflex**: In `pack`, synthesized audio was still written into a separate heap array and `memcpy`'d as overlapping windows into Region A, rather than writing contiguous PCM straight into Region A (`zp_wav_synth_chunk`) and letting the GPU stride by hop size (`512` samples).
3. **Serial single-buffer thinking**: Stepping one buffer serially through CPU -> GPU -> NPU -> GPU -> CPU left two of the three processors idle at every moment.

The real architectural shift was flipping the mental model: **don't move bytes to the cores—move pool ownership down an assembly line.** Every processor reads and writes the shared `dma_heap` pools directly in-place, and concurrency comes from keeping many pools in flight simultaneously with clean state-ownership handoffs so no core reads a pool while another writes it.

---

## Verified Benchmarks on `omarchy` (Snapdragon X Elite)

- **Calibration (`--calibrate`)**: 3/3 exact tone matches (440 / 1,000 / 4,000 Hz), `CPU/NPU = 0.1250`, ~3.4–3.9 ms DSP time.

| Run | ZeroPool Wall-Clock | Throughput | CPU-Only Wall-Clock | Speedup | Stage Overlap | Peak Pools In-Flight | Peak-Bin Agreement | Mean \|dB Delta\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 s (`--pools 8 --batch 1024`) | 258.00 ms | 20,023 fps | 584.10 ms | **2.26x** | 2.23x | 4 | 99.8% (5,154/5,166) | 0.14 dB |
| 60 s (`--pools 16 --batch 512`) | 242.91 ms | 21,267 fps | 585.93 ms | **2.41x** | **2.88x** | 4 | 99.8% (5,154/5,166) | 0.14 dB |
| 60 s (`--pools 16 --batch 256`) | 418.67 ms | 12,339 fps | 588.95 ms | **1.41x** | 2.42x | 12 | 99.8% (5,154/5,166) | 0.14 dB |
| 120 s (`--pools 16 --batch 1024`) | 448.19 ms | **23,057 fps** | 1,170.01 ms | **2.61x** | 2.52x | 4 | 99.7% (10,307/10,334) | 0.14 dB |

### Key Takeaway on Pipeline Balance
On 60 s of audio, `--batch 512` beat `--batch 1024` (**242.91 ms vs 258.00 ms**) even though it ran twice as many NPU calls. Matching the fill stage (`193.1 ms`) to the NPU stage (`207.9 ms`) kept all three processors saturated at **2.88x overlap**, whereas `--batch 256` pushed the NPU (`393.6 ms`) past the crossover point and stacked **12 pools in flight** behind it.

---

## Next Step (Phase 4)
Phase 3 stands as a self-contained proof of concept. Phase 4 will explore self-balancing, work-stealing queues across concurrent multi-core CPU, GPU, and NPU workers to minimize end-to-end latency automatically.
