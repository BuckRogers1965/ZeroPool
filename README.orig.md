SharedMemProc

Bare-metal, zero-copy, heterogeneous AI orchestration on unified-memory ARM Linux.
Built and tested on a Dell Latitude 7455 (Qualcomm Snapdragon X Elite) running Omarchy (Arch Linux + Hyprland), SharedMemProc eliminates CUDA dependencies, framework bloat, and redundant host-to-device memory copies by treating the SoC as a single spatial memory fabric.

Core Thesis: Data Sits in Place, Messages Flow

Traditional AI frameworks assume discrete GPUs with separate VRAM, constantly copying and serializing tensors across driver boundaries. On unified-memory SoCs, the Oryon CPU, Adreno X1-85 GPU, and Hexagon V73 NPU share one physical LPDDR5x memory controller.
• Zero-Copy dma_heap Arena: One physical memory slab allocated from /dev/dma_heap/system is mapped once at startup into CPU userspace (mmap), Adreno GPU (VK_EXT_external_memory_dma_buf), and Hexagon CDSP (FASTRPC_IOCTL_MEM_MAP).
• Weightless Message Passing: Following the DataObj / GrokThink dataflow paradigm, tensors remain stationary in physical memory while lightweight 64-byte TensorView offset handles and sync_file fences flow between subscribed processing tasks.
• Models as Edge Firmware: Specialized micro-agents (ModelHandle tables) remain permanently resident in the arena—sharing base weights where possible—while a dynamic zone handles live KV-caches and scratchpads with safe-point checkpoint compaction between processing chunks.
• Fragmented Memory Fallback: On systems with split memory domains (e.g., system RAM + a small discrete GPU), ComputeArena affinity binds layers to their local memory domain and overlaps multi-task pipelines asynchronously across engines.

Repository Structure

.
├── proof_of_concept/
│   ├── hello.c        # 3-way zero-copy handshake across Oryon CPU, Adreno GPU & Hexagon NPU
│   └── scale.comp     # Reference GLSL compute shader for in-place arena mutation
├── .gitignore
└── README.md

Proof of Concept: 3-Way Zero-Copy Hardware Handshake

proof_of_concept/hello.c proves end-to-end zero-copy execution across all three compute blocks on Linux without memcpy or high-level ML wrappers:
1. HAL Allocator: Allocates a 4 MB physical slab via /dev/dma_heap/system.
2. Stage 1 — Oryon CPU (ARM NEON): Populates an int32 vector in-place using vst1q_s32 intrinsics and flushes dirty cache lines via DMA_BUF_IOCTL_SYNC.
3. Stage 2 — Adreno X1-85 GPU (Mesa Turnip Vulkan): Binds the entire dmabuf arena once at startup and dispatches a SPIR-V compute shader via push-constant byte_offset indexing to multiply elements in-place.
4. Stage 3 — Hexagon V73 NPU (FastRPC): Attaches to /dev/fastrpc-cdsp (FASTRPC_IOCTL_INIT_ATTACH) and pins the exact same dmabuf_fd into the CDSP SMMU/IOMMU (FASTRPC_IOCTL_MEM_MAP).

Build & Run

Prerequisites (Arch / Omarchy):
sudo pacman -S base-devel linux-headers vulkan-headers vulkan-icd-loader vulkan-freedreno shaderc
Compile & Execute:
cd proof_of_concept
gcc -std=c23 -O2 -march=armv8.7-a+i8mm+bf16+dotprod hello.c -lvulkan -lshaderc_shared -o hello
sudo ./hello
Expected Output:
[HAL] Allocated 4 MB dma_heap slab (fd=4, cpu_vaddr=0xf7773de90000)
[GPU] Vulkan Physical Device: Adreno X1-85
[GPU] Imported dmabuf_fd=4 & bound full arena descriptor once at startup
[NPU] Mapped dmabuf_fd=4 zero-copy into Hexagon CDSP IOMMU (dsp_vaddr=0xe6c00000)
[STAGE 1 - CPU] Wrote [0, 1, 2, 3, ...] via ARM NEON & flushed cache.
[STAGE 2 - GPU] Dispatched push-constant offset shader on Adreno X1-85.
[STAGE 3 - NPU] Hexagon CDSP sees live tensor at dsp_vaddr=0xe6c00000 (zero copy).
[VERIFY] First 6 elements after CPU -> GPU -> NPU handoff: 0 2 4 6 8 10

Roadmap

• Milestone 0: Three-way zero-copy dma_heap mapping across Oryon CPU, Adreno GPU, and Hexagon NPU (proof_of_concept/hello.c).
• Phase 1 — Persistent Arena & Safe-Point Compaction: Two-zone slab allocator (static pinned models + dynamic compactable scratchpads), strict cache-line alignment, explicit reverse-order lease teardown, and arena_checkpoint_compact().
• Phase 2 — Coherency Tracker & Fence DAG Scheduler: Last-writer cache sync tracking (DMA_BUF_IOCTL_SYNC) and non-blocking sync_file / Vulkan timeline semaphore scheduling.
• Phase 3 — Zero-Dependency Compute Backends: Native ARMv8.7-A i8mm/dotprod matrix kernels (cpu), Vulkan subgroup compute pipelines (gpu), and FastRPC/QNN CDSP graph execution (npu).
• Phase 4 — DataObj Integration & Multi-Agent Dataflow: Package arenas, ModelHandle registries, and TaskObj dispatchers into loadable .object modules for dynamic, zero-copy micro-agent workflows.
Want me to also drop the short .gitignore lines right here in plain text so you can paste them in cleanly, or are you ready to move on to the next step?

