# ZeroPool Phase 3 Plan: Zero-Copy Audio Spectrogram & Acoustic Event Analyzer

## 1. Goal

Move ZeroPool from a single-buffer proof of concept (`proof_of_concept2`) to a **real, useful, end-to-end heterogeneous workload** running across all three Snapdragon X Elite (`x1e80100`) compute engines on a single `/dev/dma_heap/system` arena with **zero `memcpy`**:

- **Input**: Any real mono/stereo 16-bit PCM `.wav` file (voice, music, field recording, or hardware/fan noise), plus a built-in realistic multi-tone + chirp + transient generator for repeatable testing.
- **Output**:
  1. A rendered high-resolution spectrogram image (`.ppm`, viewable directly or convertible to PNG) with automatic dynamic-range scaling.
  2. An acoustic event report (`.csv` / stdout) listing dominant frequency bands, detected transients/onsets, and noise-floor estimates over time.
  3. A real performance comparison: **ZeroPool (CPU + Adreno GPU + Hexagon NPU)** vs. a **CPU-only reference path**, reporting wall-clock time, frames/sec, and numerical error (max/RMS delta vs. reference FFT).

---

## 2. Why This Workload (Grounded in Verified Signed Kernels)

Auditing `/usr/lib/rfsa/adsp/cdsp/libbenchmark_skel.so` with `readelf --dyn-syms` shows two important facts about what can run today in Signed PD on this retail Dell Latitude 7455:

1. **`benchmark_gemmOpen` / `benchmark_gemmRun` / `benchmark_gemmClose` are 8-byte stubs**, so they are not usable for HMX matrix multiplication.
2. **Real, full-size (650–1,100 byte) production-signed HVX/HMX kernels are present and callable**, including:
   - Signal processing: `benchmark_fft1024` (976 B, already verified in `proof_of_concept2`), `benchmark_fft1024_vtcm` (972 B, VTCM-accelerated).
   - Vision / tensor ops: `benchmark_bilateral9x9_vtcm`, `benchmark_sobel3x3`, `benchmark_harriscorner`, `benchmark_fast9`, `benchmark_histogram`, `benchmark_convdw_hmx`, `benchmark_mb_hmx_conv3x3`.

A **batched Short-Time Fourier Transform (STFT) spectrogram & acoustic event analyzer** is a genuinely useful workload where every processor does work it is naturally good at:

| Engine | Role in Pipeline | Why It Fits |
|---|---|---|
| **Oryon CPU** | WAV decoding, overlapping frame scheduling (hop size 512), acoustic event/peak detection, PPM/CSV output | Branchy I/O, file parsing, and sequential event logic |
| **Adreno X1-85 GPU (Vulkan)** | Parallel pre-processing (DC removal, pre-emphasis, Hann windowing across a batch of N frames) and post-processing (complex-to-dB power spectrum, noise-floor subtraction, Viridis/Magma colormap) | Embarrassingly parallel per-sample and per-pixel math |
| **Hexagon V73 NPU (HVX FastRPC)** | 1024-point HVX FFT (`benchmark_fft1024` / `benchmark_fft1024_vtcm`) over batched frames in the shared arena | Dedicated vector DSP math at low power, zero-copy via `fastrpc_mmap` |

---

## 3. End-to-End 5-Stage Zero-Copy Pipeline

All five stages operate on non-overlapping regions of **one persistent 16 MB `/dev/dma_heap/system` allocation** (`fd` mapped once at startup into CPU `mmap`, Vulkan `VkDeviceMemory`, and cDSP SMMU `fastrpc_mmap`):

```
[WAV File]
    │
    ▼
Stage 1 (Oryon CPU)
  - Reads PCM audio and packs a batch of B=128 overlapping 1024-sample frames
    (hop = 512 samples) into Region A (Raw PCM Batch).
  - Flushes CPU writes via DMA_BUF_IOCTL_SYNC (WRITE).
    │
    ▼  (same dma_buf fd, zero memcpy)
Stage 2 (Adreno X1-85 GPU — shaders/stft_preprocess.comp)
  - Reads Region A (B × 1024 int16/int32 samples).
  - Removes per-frame DC offset, applies pre-emphasis (y[n] = x[n] - 0.97*x[n-1]),
    multiplies by Hann window, and packs into the exact fixed-point input layout
    expected by benchmark_fft1024 in Region B (Windowed Batch).
    │
    ▼  (same dma_buf fd, zero memcpy)
Stage 3 (Hexagon V73 NPU — libbenchmark_skel.so, Signed PD)
  - Invokes benchmark_fft1024 (Method 17; later benchmark_fft1024_vtcm) over each
    frame slice in Region B, writing complex frequency bins directly into Region C
    (Complex Spectrum Batch).
    │
    ▼  (same dma_buf fd, zero memcpy)
Stage 4 (Adreno X1-85 GPU — shaders/stft_postprocess.comp)
  - Reads Region C (complex bins for all B frames).
  - Computes 512-bin log-magnitude power spectrum in dB into Region D (Power dB),
    plus RGB spectrogram columns into Region E (Heatmap Pixels).
    │
    ▼  (same dma_buf fd, zero memcpy)
Stage 5 (Oryon CPU)
  - Syncs DMA_BUF_IOCTL_SYNC (READ) on Regions D & E.
  - Streams RGB columns directly to the output .ppm spectrogram.
  - Scans Region D for spectral flux / transient onsets and top-K frequency peaks,
    appending detected events to the report.
  - Loops to the next batch of 128 frames until EOF (ring-buffer reuse, zero realloc).
```

---

## 4. Persistent Arena Layout (16 MB Single Allocation)

All regions are 4 KB page-aligned inside one `/dev/dma_heap/system` fd (`B = 128` frames per batch, `N = 1024` samples per frame):

| Region | Offset | Size | Format | Writer → Reader |
|---|---|---|---|---|
| **A: Raw PCM Batch** | `0x000000` | 512 KB | `int32[128][1024]` | CPU → GPU (pre) |
| **B: Windowed Frames** | `0x080000` | 512 KB | `int32[128][1024]` (NPU FFT input) | GPU (pre) → NPU |
| **C: Complex Spectrum** | `0x100000` | 512 KB | `int32[128][1024]` (NPU FFT output) | NPU → GPU (post) |
| **D: Power Spectrum (dB)** | `0x180000` | 256 KB | `float[128][512]` | GPU (post) → CPU |
| **E: Spectrogram RGB** | `0x1C0000` | 256 KB | `uint32[128][512]` (packed RGB) | GPU (post) → CPU |
| **F: Scratch / Control** | `0x200000` | 14 MB | Reserved for double-buffering & future vision/HMX stages | All engines |

---

## 5. Runtime Improvements Over `proof_of_concept2`

`proof_of_concept2` creates and destroys the entire Vulkan instance/device/pipeline on a single call and hardcodes one slice. Phase 3 upgrades this into a reusable mini-runtime:

1. **Persistent Engine Contexts (`zp_arena`, `zp_gpu`, `zp_npu`)**:
   - Allocate and map the `dma_heap` arena once at startup.
   - Initialize Vulkan device, descriptor sets, and both compute pipelines once; dispatch per batch with push-constant offsets and counts.
   - Open the FastRPC signed session and `fastrpc_mmap` the arena once; reuse across all batches.
2. **Explicit Stage Table & Fallback Chain**:
   - Each pipeline stage is represented as a descriptor `{engine, op, in_offset, out_offset, count}`.
   - A `--cpu-only` flag (and automatic fallback if `/dev/fastrpc-cdsp` or Vulkan is unavailable) runs the exact same arena offsets on the CPU so correctness and speedup are directly measurable.
3. **Exact FFT Format Verification**:
   - Before trusting NPU output for dB scaling, verify the exact Q-format / complex interleaving (`int16` re/im pairs vs `int32`) of `benchmark_fft1024` against a reference radix-2 FFT on known pure sine waves (e.g., 440 Hz, 1000 Hz, 4000 Hz at 44.1 kHz).
4. **VTCM Upgrade Path**:
   - Once `benchmark_fft1024` (Method 17) is verified end-to-end, decode the QAIC method index for `benchmark_fft1024_vtcm` from `benchmark_skel_handle_invoke` and benchmark DDR vs. VTCM throughput.

---

## 6. Planned Directory Structure (`phase3/`)

```
phase3/
├── PLAN.md                      # This design and implementation plan
├── build.sh                     # Compiles SPIR-V shaders + C binary natively on aarch64
├── include/                     # Symlink or copy of vendored FastRPC headers from proof_of_concept2/include
├── shaders/
│   ├── stft_preprocess.comp     # DC removal, pre-emphasis, Hann window -> NPU input format
│   └── stft_postprocess.comp    # Complex bins -> log-dB power spectrum + colormap RGB
└── src/
    ├── zp_arena.h / zp_arena.c  # dma_heap allocation, mmap, DMA_BUF_IOCTL_SYNC, region table
    ├── zp_gpu.h   / zp_gpu.c    # Persistent Vulkan dma_buf context + two compute pipelines
    ├── zp_npu.h   / zp_npu.c    # Persistent FastRPC SIGNEDPD session + batched fft1024 dispatch
    ├── zp_wav.h   / zp_wav.c    # Minimal 16-bit PCM WAV reader + synthetic test signal generator
    ├── zp_ref.h   / zp_ref.c    # Reference CPU STFT/FFT for numerical validation & baseline timing
    └── main.c                   # CLI driver, batch loop, acoustic event detector, PPM/CSV writer
```

---

## 7. Build Milestones

1. **Milestone 1 — Calibration & Persistent Arena**:
   - Build `zp_arena`, `zp_npu`, and `zp_ref`.
   - Feed known sine waves (440 Hz, 1 kHz, 4 kHz) into `benchmark_fft1024`, confirm exact binary layout (scaling + real/imag packing) and verify peak bin accuracy against `zp_ref`.
2. **Milestone 2 — Persistent Vulkan Pre/Post Shaders**:
   - Build `zp_gpu` with `stft_preprocess.comp` and `stft_postprocess.comp` operating on the same `dma_heap` fd.
   - Verify round-trip CPU → GPU → NPU → GPU → CPU with zero copies.
3. **Milestone 3 — Real WAV Input, Spectrogram Output, and Event Detection**:
   - Add `zp_wav`, streaming batch loop, PPM spectrogram writer, and spectral-flux / peak-frequency event detector.
   - Test on real `.wav` recordings and inspect the generated spectrogram image and event CSV.
4. **Milestone 4 — Benchmarks & VTCM Tuning**:
   - Compare ZeroPool (CPU+GPU+NPU) vs. `--cpu-only` on a 30–60 second audio file.
   - Test `benchmark_fft1024_vtcm` and `benchmark_setClocks` for higher NPU throughput.
5. **Milestone 5 (Optional Track B) — Zero-Copy Vision Pipeline**:
   - Reuse the exact same `zp_arena` + `zp_gpu` + `zp_npu` runtime for a real image/frame pipeline (CPU load PPM/PGM → GPU resize/luma → NPU `benchmark_bilateral9x9_vtcm` denoise + `benchmark_sobel3x3` / `benchmark_harriscorner` → GPU overlay → CPU save).
