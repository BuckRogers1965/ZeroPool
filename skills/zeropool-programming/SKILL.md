---
name: zeropool-programming
description: Build and modify heterogeneous CPU + GPU + NPU pipelines using the ZeroPool zero-copy DMA-BUF pool architecture. Load before writing, refactoring, or debugging any ZeroPool stage, shader, FastRPC call, or scheduler code.
---

# ZeroPool Programming Skill

ZeroPool turns a heterogeneous SoC (Oryon CPU, Adreno GPU, Hexagon NPU) into a single assembly line over shared physical memory (`/dev/dma_heap/system`). Every processor reads and writes the **same physical pages in-place** and passes only **atomic pool ownership** down the pipeline.

---

## ⚠️ CRITICAL WARNING: Break the Memory-Copy Habit First

Almost every developer—and almost every AI coding assistant—is deeply trained to treat CPU, GPU, and NPU as separate worlds connected by copies (`malloc`, `memcpy`, staging buffers, `vkCmdCopyBuffer`, host bounce arrays).

**In ZeroPool, that habit is a bug.** Even a single "temporary" bounce buffer or `memcpy` between stages destroys the memory-bandwidth advantage, breaks cache/DMA-BUF ownership assumptions, and reintroduces the exact serialization ZeroPool exists to eliminate.

### Catch Yourself Before You Write These Anti-Patterns

| Instinctive Habit (DO NOT DO) | Why It Breaks ZeroPool | ZeroPool Way (DO THIS INSTEAD) |
|---|---|---|
| `malloc()` / `calloc()` / `std::vector` per batch for input or output | Allocates non-DMA-BUF host memory that the GPU/NPU cannot import in-place, forcing a copy later. | Allocate **persistent 16 MB `/dev/dma_heap/system` pools once at startup** and partition each pool into fixed, aligned regions (`Region A..E`). |
| `memcpy(pool_ptr, src_buf, bytes)` to feed a stage | Doubles DRAM bandwidth and stalls the CPU fill thread. | **Produce directly into the pool**: synthesize, `read()`, decode, or DMA-capture straight into `pool->region_a`. |
| Vulkan `VK_BUFFER_USAGE_TRANSFER_SRC/DST` staging buffers + `vkCmdCopyBuffer` | Adds a full GPU-side copy pass and extra barriers per batch. | Import each `dma_heap` fd once via `VK_KHR_external_memory_fd` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`) and bind `VkBuffer` views directly at region offsets. |
| Copying GPU/NPU output back into a host array before CPU analysis | Wastes CPU memory bandwidth and cache lines on data already mapped in CPU address space. | Wait on the stage fence/handoff, then **read `Region D` / `Region E` directly in-place** via the pool's persistent `mmap` pointer. |
| Passing data buffers or pointers across worker queues | Encourages accidental sharing, double-buffering, or copies. | **Pass only `int pool_idx`** (an integer baton) between lock-free/mutex queues. |
| Calling `mmap`, `vkBindBufferMemory`, or `fastrpc_mmap` inside the hot loop | Kernel page-table churn kills latency (`p50`) and throughput. | Map every pool **once at startup** into CPU, GPU, and NPU, then recycle pools indefinitely. |
| Leaving stale trailing rows when batch size shrinks (`--auto-batch`) | Reusing an in-place pool with fewer frames leaves old data in untouched rows that a fixed-size 2D NPU transform will still read. | Track `pool_dirty_rows[pool_idx]` and **zero only the dirty tail rows in-place** before dispatch. |

**Rule of thumb:** If you are about to type `memcpy`, `memmove`, `malloc`, `vkCmdCopyBuffer`, or `staging`, **stop**. Ask: *"Which existing region of `pool[pool_idx]` should the producer write directly into instead?"*

---

## The Five Rules of ZeroPool Architecture

### 1. One Physical Allocation, Three Persistent Views
- Allocate `N` pools (typically 8–16 × 16 MB) from `/dev/dma_heap/system` at startup.
- Map each pool **once** into all three address spaces:
  - **CPU**: `mmap(NULL, pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)`
  - **GPU (Adreno Vulkan)**: `VK_KHR_external_memory_fd` import + `vkBindBufferMemory` with fixed region offsets (`Region A..E`).
  - **NPU (Hexagon FastRPC)**: `fastrpc_mmap(domain, fd, addr, 0, pool_size, FASTRPC_MAP_FD_DELAYED)` (or equivalent single domain mapping).
- Keep every region offset aligned to the strictest consumer's requirement (page / cache-line / Vulkan `minStorageBufferOffsetAlignment` / HVX vector alignment).

### 2. Ownership Is an Atomic State Machine, Never a Copy
Never let two cores touch the same pool simultaneously. Enforce exclusive ownership with C11 atomics (`atomic_compare_exchange_strong` with acquire-release ordering):

```text
Normal NPU path:
  FREE -> FILL (CPU) -> GPU_PRE (Adreno) -> FFT_NPU (Hexagon) -> GPU_POST (Adreno) -> ANALYZE (CPU) -> FREE

GPU work-stealing path (fused in-place compute shader):
  FREE -> FILL (CPU) -> GPU_PRE (Adreno) -> FFT_GPU (Adreno, Region B -> D/E) -> ANALYZE (CPU) -> FREE
```

- Assert/abort immediately if a `CAS` transition fails—an ownership violation is a fatal concurrency bug, never something to ignore.
- Never "peek" at a pool owned by another stage, even for logging or metrics.

### 3. Respect Hardware Coherency and In-Place Reuse
- Use fences/completion barriers (`vkWaitForFences` for GPU, synchronous FastRPC return for NPU) before transitioning pool ownership to the next core.
- When crossing CPU ↔ device boundaries on non-coherent heaps, bracket CPU accesses with `DMA_BUF_IOCTL_SYNC` (`DMA_BUF_SYNC_START` / `DMA_BUF_SYNC_END`) rather than copying to a coherent buffer.
- Because pools are reused in-place without reallocation, any stage that depends on zero-padded regions (e.g., fixed-size 1024×1024 NPU transforms when `num_frames < 1024`) must zero only the dirty tail rows (`pool_dirty_rows[pool_idx]`).

### 4. Scale Side-by-Side Lanes & Steal Work Across Silicon
- **Multi-lane GPU**: Give each GPU worker thread its own `VkCommandPool`, `VkCommandBuffer`, and `VkFence`. Hold `queue_mu` **only** around `vkQueueSubmit`, never around command recording or `vkWaitForFences`.
- **Multi-lane NPU**: Open independent FastRPC handles per NPU lane (`ZP_MAX_NPU_LANES`), starting with 1 active lane and waking more when `Q_FFT` depth reaches `>= 2`.
- **Heterogeneous work-stealing**: Place pools ready for transform on a shared `Q_FFT`. GPU lanes prioritize `Q_GPU_POST` → `Q_GPU_PRE` → stealing from `Q_FFT` using a fused in-place shader (`Region B -> Region D/E`) so an idle accelerator drains the other's backlog with zero data movement.

### 5. Adaptive Batching Without Copy Overhead
- Drive `--auto-batch` from live queue pressure (`Q_FFT` depth and active lane count), stepping in powers of 2 between `--min-batch` and `--max-batch` to balance throughput vs. tail latency (`p50`/`p95`/`p99`).
- Carry cross-batch state (like previous frame spectrum for spectral flux) by indexing exact job offsets (`job_f_base[]`) or storing a single small boundary frame—never by copying or overlapping entire audio chunks.

---

## Hardware Pitfalls Learned on Snapdragon X Elite

1. **Always verify every frame, not just frame 0 or a uniform tone.**
   - On Hexagon V73, calling `benchmark_fft1024_vtcm` with `hvx_threads=1` (`0x0100`) passed a uniform-row row-0 probe (`MATCH`) but silently diverged on ~50% of real frames (`49.8%` peak-bin accuracy). Using `hvx_threads=2` (`0x0200`) restored `99.8%` peak-bin agreement and `0.14 dB` mean delta across all modes.
2. **Measure real concurrency under ThreadSanitizer before hardware testing.**
   - Build with `-O2 -Wall -Wextra -Werror` and run mock multi-threaded stress tests under `-fsanitize=thread` to catch lock-order or atomic-memory-order bugs before running on DMA-BUF hardware.
3. **Keep hot-path verification built into the binary (`--benchmark` / `[VERIFY]`).**
   - Always compare the heterogeneous zero-copy output frame-by-frame against a simple single-threaded CPU reference (`peak-bin agreement` and `mean |dB delta|`). Fast garbage is useless.

---

## Pre-Commit Zero-Copy Checklist

Before finishing any ZeroPool change, verify every item:

- [ ] **Zero `memcpy` / staging buffers** added in the hot path (`FILL`, `GPU_PRE`, `FFT_NPU`, `FFT_GPU`, `GPU_POST`, `ANALYZE`).
- [ ] **Zero per-batch allocations or mappings** (`malloc`, `mmap`, `vkAllocateMemory`, `fastrpc_mmap` happen only at init).
- [ ] **Every pool transition** uses atomic `CAS` (`atomic_compare_exchange_strong`) with exclusive single-core ownership.
- [ ] **Variable batch reuse** cleanly zeros dirty trailing rows (`pool_dirty_rows[]`) and preserves cross-batch boundary math.
- [ ] **Clean build & race-free**: compiles with `-Wall -Wextra -Werror` and passes ThreadSanitizer (`-fsanitize=thread`).
- [ ] **Hardware accuracy verified**: `[VERIFY]` matches CPU reference across all frames (`~99.7%–99.8%` peak-bin, `~0.14 dB` mean delta) in both NPU-only (`--no-spillover`) and work-stealing modes.
