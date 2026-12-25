# ZeroPool Unified Cross-Core API Architecture

**Long-Term Architectural Goal:** One shared physical memory pool and one execution API across **CPU (Oryon)**, **GPU (Adreno X1-85)**, and **NPU (Hexagon V73 cDSP)**, where individual cores are treated purely as **capability profiles and compiler targets** rather than isolated devices with separate allocators and marshaling glue.

---

## 1. Motivation & Core Principle

Phases 1–4 of ZeroPool proved that a unified-memory SoC (Snapdragon X Elite) can run Oryon CPU, Adreno GPU, and Hexagon NPU concurrently against the exact same `/dev/dma_heap/system` physical pages with zero `memcpy` and zero host bounce buffers.

However, Phases 1–4 still require the programmer to manually speak three completely different low-level APIs (`mmap` + C on CPU, Vulkan descriptors/command buffers on GPU, FastRPC handles/skeletons on NPU) and hand-wire which stage runs where.

The **Unified Cross-Core API** eliminates that boundary:

1. **One Memory Space (`zp_pool` / `zp_buf`):** All buffers live in one persistent unified DMA-BUF memory pool. Every processor gets a native zero-copy view of the same physical pages; data is written directly into pool slots at capture/creation time and never copied between engines.
2. **Cores as Capability & Compiler Specs (`zp_core_caps` / `zp_bundle`):** Instead of writing separate subsystem plumbing per accelerator, a logical operation is compiled into a multi-target **kernel bundle** targeting each eligible core's ISA, vector width, and scratchpad model.
3. **Runtime Task Grading (`zp_grade` / `zp_sched`):** At dispatch time, the scheduler scores every eligible core using static workload traits + live queue depth, cache-coherency transition cost, dispatch latency, and power headroom—automatically placing each task on the best core available at that exact millisecond.

---

## 2. Unified Buffer & Memory Management API

### 2.1 Single Physical Allocation, Multi-Engine Views

A `zp_pool` allocates persistent `/dev/dma_heap/system` arenas once at startup and maps each arena into every active execution engine's address space/SMMU **once**:

| Engine | Native Zero-Copy View | Setup Mechanism |
|---|---|---|
| **Oryon CPU** | `void *cpu_ptr` | `mmap(dma_buf_fd)` |
| **Adreno X1-85 GPU** | `VkDeviceMemory` + `VkBuffer` + device address | `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` |
| **Hexagon V73 NPU** | `int fd` + remote IOVA (`fastrpc_mmap`) | `libcdsprpc` (`fastrpc_mmap`) |

Application code never calls `malloc`, `vkAllocateMemory`, or `rpcmem_alloc` for pipeline data. It acquires typed **buffer views** (`zp_buf_t`) out of the shared pool.

### 2.2 Producer-Side Direct Writes (The Zero-Staging Rule)

Zero-copy must begin at the producer:
- **Audio / Video I/O:** PipeWire, ALSA, or V4L2/DMA-BUF capture writes directly into an acquired `zp_buf_t` slot (or imports an external DMA-BUF fd directly as a `zp_buf_t`).
- **Disk / Network:** `pread()` / `io_uring` reads directly into `buf->cpu_ptr`.
- **Generators / Synthesis:** Writes directly into the target slice—never into a scratch array followed by `memcpy`.

### 2.3 Atomic Ownership State Machine & Implicit Cache Coherency

Every buffer slot carries an atomic ownership header (generalizing Phase 4's C11 `atomic_compare_exchange_strong` pool state machine):

```text
FREE ──► ACQUIRED(CPU_WRITE) ──► READY(owner=CPU, dirty=CPU)
                                      │
                                      ▼  [zp_submit -> grader picks core C]
                                 IN_FLIGHT(owner=C, lane=L)
                                      │
                                      ▼  [fence signals]
                                 READY(owner=C, dirty=C) ──► next stage OR FREE
```

**Automatic, Minimal Cache Sync (`DMA_BUF_IOCTL_SYNC`):**
- The runtime tracks the **last writer (`dirty_domain`)** of every buffer slot.
- **CPU → GPU or NPU:** Automatically issues `DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE` before submitting to the accelerator so dirty CPU cache lines are flushed to LPDDR5x.
- **GPU or NPU → CPU:** Automatically issues `DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ` before exposing `cpu_ptr` to a CPU reader so stale CPU cache lines are invalidated.
- **Same-Core or Coherent Peer Handoff (e.g., GPU → GPU, NPU → NPU):** **Zero sync ioctls**—ownership passes via a lightweight fence or atomic handoff only.

### 2.4 Unified Buffer & Execution C API Outline

```c
/* Buffer descriptor: layout + type metadata, no engine-specific types */
typedef struct {
    uint32_t pool_id;
    uint64_t offset;
    uint64_t size_bytes;
    zp_dtype_t dtype;          /* FP32, FP16, INT16, INT8, COMPLEX_FP32, ... */
    uint32_t dims[4];          /* Logical tensor/frame shape */
    uint32_t strides[4];       /* Byte strides (supports aligned/tiled views) */
    uint32_t align_bytes;      /* e.g., 128B for HVX, 256B for Vulkan SSBO */
} zp_buf_desc_t;

/* Core-agnostic buffer handle */
typedef struct zp_buf zp_buf_t;

/* Acquire a slot for direct producer writing (zero staging copies) */
zp_buf_t *zp_buf_acquire(zp_pool_t *pool, const zp_buf_desc_t *desc, zp_access_t mode);
void     *zp_buf_map_cpu(zp_buf_t *buf, zp_access_t mode);   /* Auto DMA_BUF_IOCTL_SYNC */
void      zp_buf_unmap_cpu(zp_buf_t *buf);                   /* Flush if written */

/* Task submission: caller specifies WHAT to run and on WHICH buffers, not WHICH core */
typedef struct {
    zp_kernel_id_t kernel;     /* Logical kernel in a compiled zp_bundle */
    zp_buf_t     **inputs;
    uint32_t       num_inputs;
    zp_buf_t     **outputs;
    uint32_t       num_outputs;
    const void    *params;     /* Small POD push-constants / scalar args */
    size_t         params_size;
    zp_sla_t       sla;        /* LATENCY, THROUGHPUT, or POWER_SAVE */
    zp_core_mask_t pin_mask;   /* Optional override (default: ZP_CORE_ANY) */
} zp_task_t;

/* Submit asynchronously; returns unified fence (wraps VkFence / FastRPC / CPU atomic) */
zp_fence_t *zp_submit(zp_ctx_t *ctx, const zp_task_t *task);
int         zp_wait(zp_ctx_t *ctx, zp_fence_t *fence, uint64_t timeout_ns);
void        zp_buf_release(zp_buf_t *buf);
```

---

## 3. Core Capability Profiles & Multi-Target Build System

### 3.1 Core Capability Manifest (`zp_core_caps_t`)

At startup, ZeroPool builds a hardware capability table for every available execution engine by combining static target descriptors with live hardware probes (extending Phase 4's `--calibrate`, `--probe-npu-lanes`, and `--probe-gpu-lanes`):

| Capability Field | Oryon CPU (`cpu_oryon`) | Adreno X1-85 GPU (`gpu_adreno`) | Hexagon V73 NPU (`npu_hexagon`) |
|---|---|---|---|
| **Execution Model** | Out-of-order superscalar + 128-bit NEON | Wide SIMT compute shaders (Turnip Vulkan 1.3) | 1024-bit HVX SIMD + HMX matrix + 8 MB VTCM |
| **Concurrency Lanes** | N worker threads (up to 12 cores) | 2–4 async Vulkan queues/command pools | Up to 4 FastRPC sessions (`hvx_threads=2`) |
| **Best Data Types** | `FP64`, `FP32`, `INT32`, irregular structs | `FP32`, `FP16`, `INT32`, dense 2D/3D grids | `INT8`, `INT16`, fixed-point DSP, tiled `FP16` |
| **Branch Tolerance** | High (native branch prediction) | Low (warp/subgroup divergence penalty) | Very Low (predicated vector execution) |
| **Local Scratchpad** | L1/L2/L3 hardware cache | Vulkan `shared` workgroup memory | Explicit VTCM scratchpad (fast DMA) |
| **Base Dispatch Overhead** | `< 1 µs` | `~50–150 µs` | `~100–300 µs` (FastRPC round-trip) |
| **Cache Domain** | CPU coherent | Non-coherent (`DMA_BUF_IOCTL_SYNC`) | Non-coherent (`DMA_BUF_IOCTL_SYNC`) |

### 3.2 Build Targets & Fat Kernel Bundles (`zp_bundle`)

A logical operation is defined **once** as a kernel specification (`zp_kernel_spec`) and compiled by the ZeroPool build system into a single **fat kernel bundle** containing machine code for every supported core target:

```text
                ┌──────────────────────────────────────┐
                │   Kernel Spec + Metadata Manifest    │
                │  (logical op, I/O dtypes, tolerances,│
                │   tile hints, workload profile)      │
                └──────────────────┬───────────────────┘
                                   │
           ┌───────────────────────┼───────────────────────┐
           ▼                       ▼                       ▼
  ┌─────────────────┐    ┌──────────────────┐    ┌───────────────────┐
  │ Target: CPU     │    │ Target: GPU      │    │ Target: NPU       │
  │ clang/gcc ARMv9 │    │ glslang / MLIR   │    │ Hexagon LLVM /    │
  │ NEON vectorized │    │ -> SPIR-V (.spv) │    │ HVX/HMX / QNN     │
  │ -> libk_cpu.so  │    │ -> VkPipeline    │    │ -> libk_skel.so   │
  └────────┬────────┘    └────────┬─────────┘    └─────────┬─────────┘
           │                      │                        │
           └──────────────────────┼────────────────────────┘
                                  ▼
               ┌────────────────────────────────────┐
               │   Unified Fat Bundle (.zpbundle)   │
               │  + Target Capability Table         │
               │  + Parity Verification Certs       │
               └────────────────────────────────────┘
```

#### Two Supported Authoring Levels
1. **Single-Source Portable IR (Long-Term Target):** Write kernels once in a restricted C/MLIR/DSL subset (`zp_ir`) with explicit memory-access and reduction annotations; backend lowering passes emit ARMv9 C/NEON, Vulkan SPIR-V, and Hexagon HVX/HMX automatically.
2. **Multi-Target Specialized Implementations (Pragmatic Bridge — Available Today):** Register hand-tuned per-core implementations under one logical `zp_kernel_id_t` (for example, Phase 4's `stft_fft1024` already has three interchangeable targets: CPU FFT, Adreno `stft_fft_gpu.comp`, and Hexagon `benchmark_fft1024_vtcm`). The runtime treats both authoring levels identically.

#### Mandatory Cross-Target Parity Gate
Because `fp32` (CPU), `fp16`/`fp32` (GPU), and fixed-point/`int16` (Hexagon HVX) have slightly different numeric behavior, the build/test pipeline automatically runs every compiled target against the CPU reference target on golden test vectors (e.g., Phase 3/4's `≥ 99.7%` peak-bin match and `≤ 0.14 dB` mean delta) and records the certified accuracy bounds in the bundle manifest. If a task requests stricter precision (`ZP_PREC_EXACT_FP64`), targets that cannot meet it are filtered out automatically.

---

### 3.3 Extensible Capability Registry (Defining New Capabilities Moving Forward)

Hardware evolves faster than fixed enums—future SoCs may add ARM SME/SME2 matrix tiles, `FP4`/`INT4` quantized units, dedicated audio DSPs, hardware video codecs (AV1/HEVC), ISPs, or crypto engines. ZeroPool therefore treats capabilities as an **open, data-driven registry** rather than a closed C struct:

- **Namespaced Capability Atoms:** Capabilities are defined as dotted namespaced keys interned to 64-bit IDs at startup (e.g., `compute.simd.hvx_1024`, `compute.matrix.hmx`, `dtype.int4`, `mem.scratchpad_bytes`, `media.codec.av1_dec`, `io.dmabuf_coherent`).
- **Typed Capability Values:** Each capability advertises one of four value types—`BOOL` (presence), `UINT64` (size/width/lanes), `FLOAT64` (measured throughput/latency), or `SET` (supported dtypes/layouts)—populated from a target spec file (`targets/<backend>.toml`) plus live runtime probes.
- **Declarative `requires` & `prefers` Predicates:** Kernels never hardcode core names (`GPU`, `NPU`). Instead, a kernel manifest declares:
  - `requires`: hard capability predicates evaluated generically by the scheduler's Filter step (e.g., `dtype.int8 == true && mem.scratchpad_bytes >= 1048576`).
  - `prefers`: weighted capability bonuses fed directly into the Grader's score (e.g., `compute.matrix.native: -120 us_equiv`).
- **Forward-Compatible Fallback:** If a kernel requires a new capability key that an older backend does not advertise, that backend is cleanly filtered out and the task falls back to any eligible target (such as CPU). Unknown `prefers` keys are safely ignored with zero error.
- **Pluggable Backend Registration (`zp_backend_ops_t`):** Adding a brand-new core or accelerator class requires only a backend plugin (`.so` implementing DMA-BUF map, kernel load, submit, and fence hooks) and a target capability/compiler spec—**zero changes** to the core `libzeropool` scheduler or existing application code.

```c
/* Dynamic capability registration (called by built-in or plugin backends at init) */
typedef enum { ZP_CAP_BOOL, ZP_CAP_U64, ZP_CAP_F64, ZP_CAP_STR } zp_cap_type_t;

typedef struct {
    const char   *name;        /* e.g. "compute.matrix.sme2", "media.codec.av1_dec" */
    zp_cap_type_t type;
    union { bool b; uint64_t u; double f; const char *s; } val;
} zp_cap_kv_t;

/* Backends register arbitrary new capabilities without changing scheduler ABI */
int zp_core_register_caps(zp_ctx_t *ctx, zp_core_id_t core,
                          const zp_cap_kv_t *caps, size_t count);

/* Generic predicate evaluated by Filter/Grader against any registered capability */
typedef enum { ZP_OP_EQ, ZP_OP_GE, ZP_OP_LE, ZP_OP_HAS } zp_pred_op_t;
typedef struct {
    const char   *cap_name;
    zp_pred_op_t  op;
    zp_cap_kv_t   rhs;
} zp_cap_pred_t;
```

---

## 4. Task Grading & Runtime Core Selection

To get the best real-world core utilization—without hardcoding "FFT always goes to NPU"—ZeroPool grades every task against every eligible core using a two-step **Filter → Score** pipeline.

### 4.1 Step 1 — Hard Eligibility Filter

Before scoring, eliminate any core `c` that cannot legally run task `T`:
1. **Target Present:** `zp_bundle` contains a compiled binary for core `c`.
2. **Capability Predicates (`requires`):** Every capability predicate declared by the kernel (including `dtype`, accuracy grade, and any custom/future capability atoms) evaluates true against core `c`'s registered capability table.
3. **Resource Fit:** Working set fits core `c`'s hard constraints (e.g., tile fits Hexagon VTCM, buffer alignment satisfies `align_bytes`).
4. **User Pin Mask:** Core `c` is allowed by `task->pin_mask` (if the caller pinned a core for debugging or deterministic benchmarking).

### 4.2 Step 2 — Static Workload Grading Attributes

Each kernel carries a compact static grade vector (inferred by the compiler or declared in the kernel manifest):

| Attribute | Range / Values | Core Affinity Signal |
|---|---|---|
| `op_class` | `SCALAR`, `VECTOR_DSP`, `DENSE_2D`, `TENSOR_GEMM`, `REDUCTION` | Maps naturally to CPU / HVX / Adreno / HMX |
| `work_units` | Total elements / frames / FLOPs | Small work favors CPU (avoids dispatch tax) |
| `arithmetic_intensity` | FLOPs per byte moved | Low intensity favors staying on current buffer owner |
| `branch_divergence` | `0.0` (branchless) → `1.0` (heavy branching) | High divergence strongly penalizes GPU & NPU |
| `working_set_bytes` | Input + output + scratchpad footprint | Determines L2/L3 vs. VTCM vs. DRAM streaming |
| `dtype` | `FP64`, `FP32`, `FP16`, `INT16`, `INT8` | `INT8`/`INT16` gets a strong NPU bonus; `FP16` boosts GPU |

### 4.3 Step 3 — Dynamic Runtime State & Composite Cost Score

For every eligible core `c`, the scheduler evaluates a lightweight lock-free cost estimate (in estimated microseconds to completion, adjusted for SLA):

$$\text{Score}(T, c) = \widehat{T}_{\text{exec}}(T, c) + T_{\text{queue}}(c) + C_{\text{dispatch}}(c) + C_{\text{sync}}(\text{owner}(B_{\text{in}}), c) + \lambda_{\text{power}}(\text{sla}) \cdot E(T, c)$$

Lower `Score(T, c)` wins. Each term has a concrete physical meaning:

1. **Predicted Execution Time `T_exec(T, c)`:**
   - Seeded at startup by `--calibrate` microbenchmarks and refined continuously via a per-`(kernel_id, core_id, size_bucket)` rolling **EWMA (Exponentially Weighted Moving Average)** of actual measured runtimes.
   - Automatically reflects real hardware speed—including thermal throttling—without brittle hand-tuned magic numbers.
2. **Live Queue Wait `T_queue(c)`:**
   - Sum of estimated remaining execution times for tasks currently queued or in-flight across core `c`'s active lanes divided by available lanes.
   - **Automatic Work-Stealing Spillover:** When the Hexagon NPU's 4 lanes saturate, `T_queue(npu)` rises above the Adreno GPU's `T_exec(gpu) + T_queue(gpu)`, and the grader naturally spills excess pools onto idle GPU (or CPU) lanes—generalizing Phase 4's `Q_FFT` work-stealing to *every* multi-target kernel.
3. **Dispatch Latency `C_dispatch(c)`:**
   - CPU: `~1 µs` | Adreno Vulkan: `~80 µs` | Hexagon FastRPC: `~180 µs`.
   - Automatically prevents offloading tiny tasks where IPC/submission overhead exceeds compute time.
4. **Cache-Coherency / Ownership Transition Penalty `C_sync(prev_owner, c)`:**
   - `0 µs` if `c == prev_owner` (or coherent peers).
   - Measured `DMA_BUF_IOCTL_SYNC` flush/invalidate cost scaled by `working_set_bytes` if crossing between CPU and GPU/NPU.
   - Encourages **stage fusion & locality**: keeping back-to-back stages on the same core when moving the buffer across cache domains costs more than the compute savings.
5. **Energy / SLA Weight `λ_power(sla) * E(T, c)`:**
   - `ZP_SLA_LATENCY`: `λ_power = 0` (pure minimum time-to-completion).
   - `ZP_SLA_THROUGHPUT`: maximizes aggregate multi-core overlap across all idle lanes; pairs with `--auto-batch` to size chunks for peak lane saturation.
   - `ZP_SLA_POWER_SAVE`: positive `λ_power` (scaled further when on battery / `power-saver` profile), preferring Hexagon HVX/HMX over high-wattage GPU or turbo CPU cores.

### 4.4 Concrete Routing Examples

| Workload | Primary Winner | Why the Grader Picks It | Spillover Behavior |
|---|---|---|---|
| **16 KB branchy metadata / peak-finder** | **Oryon CPU** | High `branch_divergence`, tiny `work_units`, `C_dispatch(gpu/npu)` > `T_exec(cpu)` | Stays on CPU |
| **1024-pt batched STFT (64–512 frames)** | **Hexagon V73 NPU** | Fits VTCM, branchless DSP, lowest energy, frees CPU & GPU | Spills to **Adreno GPU** (`stft_fft_gpu.comp`) when NPU lanes saturate |
| **4K dense `fp16` image filter / spectrogram preprocess** | **Adreno X1-85 GPU** | Massive 2D parallelism, native `fp16` ALU throughput, zero branch divergence | Spills to **Oryon CPU** only if GPU is fully booked |
| **Post-process immediately following GPU preprocess (same buffer)** | **Adreno X1-85 GPU** | `C_sync(gpu → gpu) = 0`, avoids flush/invalidate round-trip | Moves only if GPU queue backlog outweighs `C_sync` |
| **Live 10 ms audio chunk (`ZP_SLA_LATENCY`)** | **Fastest idle core** | `λ_power = 0`, minimizes `T_exec + T_queue + C_dispatch` directly | Adaptive batching keeps `p50 < target_latency_ms` |

### 4.5 Continuous Feedback & Self-Calibration

- **Cold Start:** `--calibrate` probes each core's baseline dispatch latency, `DMA_BUF_IOCTL_SYNC` bandwidth curve, and lane count, caching the profile per machine (`~/.cache/zeropool/caps_<soc>.json`).
- **Warm Runtime:** Every completed `zp_fence_t` records `(kernel, core, size_bucket, actual_us)` into a lock-free ring buffer; the scheduler updates its EWMA cost table every ~32 completions.
- **Dynamic Lane Wake/Park:** Carrying forward Phase 4's lane manager, idle GPU queues and NPU FastRPC sessions automatically park after an inactivity window so background power draw stays near zero.

---

## 5. Phased Implementation Roadmap (Building on Phase 4)

| Phase | Milestone | Concrete Deliverables |
|---|---|---|
| **Phase 5 — Unified Buffer & Handle Layer (`libzeropool`)** | Extract `phase4/src/zp_arena.c`, `zp_gpu.c`, `zp_npu.c` into a clean reusable library with `zp_buf_t`, automatic `DMA_BUF_IOCTL_SYNC` tracking, and unified `zp_fence_t`. | Zero engine-specific buffer code in `main.c`; PipeWire/ALSA direct-to-pool capture demo. |
| **Phase 6 — Kernel Bundle Registry & Grader (`zp_sched` v2)** | Wrap Phase 4's existing multi-target kernels (`stft_preprocess`, `stft_fft1024`, `stft_postprocess`) into `zp_bundle` manifests; replace hardwired stage queues with the Filter → Score grader + EWMA feedback table. | Single `zp_submit()` call handles CPU, GPU, and NPU routing + automatic spillover with parity verification. |
| **Phase 7 — Single-Source Multi-Target Compiler Front-End** | Add a portable kernel IR / compiler driver (C-subset or MLIR lowering to ARMv9 NEON, SPIR-V, and Hexagon HVX/HMX) that emits `.zpbundle` artifacts directly from one source file. | Write a kernel once; build system compiles, parity-checks, and packages CPU + GPU + NPU targets automatically. |
