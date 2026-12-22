# ZeroPool Phase 4: Elastic Side-by-Side GPU/NPU Lanes & Dynamic Low-Latency Pool Sizing

## 1. Motivation & Starting Baseline

Phase 3 (`/home/jrogers/github/ZeroPool/phase3`) proved that a multi-pool zero-copy `dma_heap` assembly line across Oryon CPU, Adreno X1-85 GPU, and Hexagon V73 cDSP NPU beats CPU-only execution by **2.61x** (23,057 fps on 120 s audio, 2.88x stage overlap at `--batch 512`, 99.7–99.8% accuracy).

Phase 3 also exposed the exact next frontier in our `--batch 256` sweep:
- With a **single fixed NPU worker** and **single GPU worker**, shrinking `--batch` from `512` to `256` caused NPU time (`393.6 ms`) to exceed fill time (`212.2 ms`), stacking **12 pools in flight** behind `Q_NPU` and driving per-pool latency up.
- In real-time and interactive workloads, we want the **lowest possible end-to-end latency on smaller buffers**—without letting queues build backlog or paying for idle silicon when load drops.

Phase 4 extends the exact same zero-copy `dma_heap` pool architecture (zero host bounce buffers, zero copies) with three core upgrades:
1. **Multiple side-by-side NPU and GPU worker lanes** spun up and parked dynamically on demand.
2. **Self-balancing, work-stealing queues** across CPU, GPU, and NPU so every pool takes the lowest-latency path available.
3. **Dynamic buffer / batch-size reduction** so pool fill size adapts continuously to keep queue depth near 1 and end-to-end latency at the hardware floor.

---

## 2. Core Architectural Changes from Phase 3

### A. Side-by-Side Multi-Lane NPU Workers (Hexagon V73 cDSP)
In Phase 3, one NPU worker thread owns one `benchmark_fft1024_vtcm` session (`thr=2`). In Phase 4:
- **Multi-handle FastRPC pool (`zp_npu_lane_t lanes[ZP_MAX_NPU_LANES]`)**: Open `K` independent FastRPC handles (e.g., 1 to 4 lanes, testing `thr=1` per lane vs `thr=2` across 2 lanes on Hexagon V73's HVX vector units), each sharing the same pre-registered `dma_heap` pool table (`fastrpc_mmap`).
- **Dynamic lane spin-up / parking**:
  - Start with 1 active NPU lane (minimum power and latency overhead at low load).
  - When `Q_NPU` depth exceeds a watermark (`depth >= 2` or EWMA wait time > target latency budget), wake the next NPU worker lane via condition variable—zero re-allocation or re-mapping because all `dma_heap` fds are pre-registered.
  - When `Q_NPU` stays empty for a cooldown window (e.g. 200 ms), park excess lanes back to sleep cleanly.
- **Hardware probe milestone**: First verify on `omarchy` how many concurrent `benchmark_fft1024_vtcm` handles Hexagon V73 cDSP sustains simultaneously without PD contention or HVX thrashing (comparing `2 × thr=1`, `4 × thr=1`, and `2 × thr=2`).

### B. Side-by-Side Multi-Lane GPU Workers (Adreno X1-85 Vulkan)
In Phase 3, one GPU worker thread serializes `OP_PRE` and `OP_POST` on a single `VkCommandBuffer` and `VkFence` (`vkWaitForFences` synchronously per dispatch). In Phase 4:
- **Per-lane command pools, fences, and async submission (`zp_gpu_lane_t`)**:
  - Allocate `M` independent `VkCommandPool` / `VkCommandBuffer` / `VkFence` slots (and use separate `VkQueue` handles where the driver exposes multiple compute queues, or lock-free submission ring + parallel fence waiters on a single queue).
  - Allow multiple pools to be **in flight on the Adreno GPU simultaneously** (e.g., Pool A running `stft_preprocess.comp` while Pool B finishes `stft_postprocess.comp`), eliminating CPU-side stall between dispatches.
- **GPU FFT spillover kernel (`shaders/stft_fft_gpu.comp`)**:
  - Add a pure-Vulkan 1,024-point radix-2 FFT compute shader operating directly in-place on `Region B -> Region C` (same `dma_heap` pool!).
  - When all active NPU lanes are saturated and `Q_NPU` backs up, an elastic GPU lane can **steal a pool straight off `Q_NPU`**, run the FFT on Adreno, and hand it straight to `OP_POST` with zero copies.

### C. Self-Balancing Work-Stealing Scheduler
Replace Phase 3's static stage-to-stage FIFO routing with a lightweight **latency-aware pool dispatcher** (`zp_sched.h` / `zp_sched.c`):
- **Shared Pool Ring**: All `N` pools (16–32+) remain zero-copy `dma_heap` arenas; only integer pool IDs + lightweight state headers move between queues.
- **EWMA Stage Telemetry**: Track per-lane exponential moving average of execution time (`t_exec`) and queue wait time (`t_wait`) for Fill, GPU Pre, NPU FFT, GPU Spillover FFT, GPU Post, and CPU Analyze.
- **Predicted Finish-Time Routing**:
  - For each pool entering the FFT stage, estimate `ETA(lane) = queued_pools(lane) * EWMA_exec(lane)`.
  - Route to the NPU lane first when `ETA(NPU) <= target_latency`, spin up another NPU lane when `ETA(NPU)` rises, and spill to an idle GPU FFT lane (or Oryon NEON worker) if NPU lanes are all busy—keeping tail latency flat.
- **Strict Ownership Contract**: Each pool carries an atomic owner state (`FREE`, `FILL`, `GPU_PRE`, `FFT_NPU`, `FFT_GPU`, `GPU_POST`, `ANALYZE`) enforced on every transition so no two cores ever read/write the same pool concurrently.

### D. Dynamic Buffer & Batch-Size Reduction for Minimum Latency
In Phase 3, `--batch` was a static CLI flag and every pool allocated a full 16 MB arena (`1024×1024` matrix). In Phase 4:
- **Adaptive batch sizing (`--auto-batch` / `--target-latency-ms`)**:
  - Start at a small low-latency batch size (e.g. `64`, `128`, or `256` frames per pool; `64` frames at 44.1 kHz / 512 hop = ~0.74 s, or `16`–`32` frames = ~185–370 ms for real-time audio).
  - Continuously compare `t_fill` against `t_process = max(t_gpu, t_fft_effective, t_analyze)`:
    - If `Q_FREE` is healthy and downstream lanes have headroom (`queue_depth <= 1`), **step batch size down** (e.g. `512 -> 256 -> 128 -> 64`) to cut per-pool turnaround latency.
    - If downstream queues grow (`queue_depth >= 3`) even after spinning up all side-by-side GPU/NPU lanes, **step batch size up** to amortize FastRPC/Vulkan dispatch overhead until queue depth stabilizes back near 1.
- **Smaller physical pool tiers (optional optimization)**:
  - For pure GPU/CPU spillover paths on small batches (e.g. `batch <= 128`), smaller 2 MB or 4 MB `dma_heap` pools shrink `DMA_BUF_IOCTL_SYNC` cache-invalidation overhead proportionally (cutting the ~15 ms/batch CPU sync cost by 4x–8x!).
  - Note: Hexagon `benchmark_fft1024_vtcm` still requires a 1 MB input + 8 MB output (`1024×1024`) backing region when using FastCV's 2D kernel; future custom Hexagon HVX 1D-batch kernels can drop NPU pool size to match the exact batch as well.

---

## 3. Planned File Changes in `phase4/`

| File | Planned Phase 4 Modification |
| --- | --- |
| `src/zp_arena.h`, `src/zp_arena.c` | Support configurable pool sizes (e.g. compact pools vs 16 MB NPU-capable pools), atomic pool ownership state tags, and per-pool timestamps (`t_created`, `t_done`) for p50/p95/p99 latency tracking. |
| `src/zp_npu.h`, `src/zp_npu.c` | Multi-lane FastRPC manager (`zp_npu_pool_t` with `1..4` concurrent handles), dynamic lane wake/park, and a `--probe-npu-lanes` mode to measure concurrent HVX scaling on `omarchy`. |
| `src/zp_gpu.h`, `src/zp_gpu.c` | Multi-lane async Vulkan command buffers/fences (`M` in-flight dispatches) + optional GPU spillover FFT dispatch (`shaders/stft_fft_gpu.comp`). |
| `shaders/stft_fft_gpu.comp` | New Vulkan compute shader for in-place 1,024-pt STFT spillover on Adreno when NPU lanes are saturated or on ultra-small low-latency pools. |
| `src/zp_sched.h`, `src/zp_sched.c` | New self-balancing work-stealing scheduler: EWMA stage timers, predicted-ETA routing, dynamic GPU/NPU lane scaling, and adaptive `--batch` controller. |
| `src/main.c` | Wire `--npu-lanes`, `--gpu-lanes`, `--auto-batch`, `--target-latency-ms`, and report per-pool latency percentiles (`p50`, `p95`, `p99`), lane utilization, spillover counts, and dynamic batch trajectory. |

---

## 4. Implementation Milestones & Verification Criteria

1. **Milestone 1 — Concurrent NPU Lane Probe**: Benchmark 1, 2, and 4 concurrent `benchmark_fft1024_vtcm` FastRPC handles on `omarchy` to measure true Hexagon V73 parallel throughput and confirm zero PD crashes.
2. **Milestone 2 — Async Multi-Lane GPU + Spillover Shader**: Overlap Vulkan `preprocess` and `postprocess` across multiple in-flight pools and validate `stft_fft_gpu.comp` accuracy (`>= 99.8%` peak-bin, `< 0.15 dB` mean delta).
3. **Milestone 3 — Self-Balancing Scheduler & Dynamic Batch Controller**: Run burst and real-time-paced sweeps (`batch` adapting dynamically between `64` and `1024` across 16–32 pools), verifying:
   - Zero host copies anywhere in the hot path.
   - Queue depth stays bounded near `1–2` under load as lanes spin up automatically.
   - Measurable reduction in p50/p99 per-pool latency on small buffers compared to Phase 3's fixed single-lane `--batch 256` run (`418.7 ms`, `peak_in_flight=12`).
   - Full accuracy parity (`>= 99.7%` peak-bin agreement, `<= 0.15 dB` mean delta vs CPU reference).
