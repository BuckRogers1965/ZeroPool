ZeroPool

Unified Zero-Copy Heterogeneous Compute Architecture for Snapdragon X Elite (x1e80100) on Linux
"Zero Cool" — Named in honor of the 1995 film Hackers.

Overview

Modern heterogeneous SoCs—like the Qualcomm Snapdragon X Elite—physically share a single high-bandwidth LPDDR5x memory pool across the Oryon CPU, Adreno X1-85 GPU, and Hexagon V73 NPU (cDSP). Yet traditional software stacks treat each accelerator as an isolated island with its own private memory allocator, forcing developers to serialize, memcpy, and bounce buffers back and forth across subsystems.
ZeroPool eliminates memory fragmentation and cross-device copies by establishing a single contiguous /dev/dma_heap/system memory arena mapped simultaneously into all three execution engines:
1. Oryon CPU via mmap() + DMA_BUF_IOCTL_SYNC
2. Adreno X1-85 GPU via Vulkan VK_KHR_external_memory_fd / VK_EXT_EXTERNAL_MEMORY_DMA_BUF
3. Hexagon V73 NPU via Linux FastRPC (libcdsprpc) + fastrpc_mmap()

Why Stopping Memory Fragmentation Matters

When heterogeneous runtimes partition unified physical RAM into static, core-assigned pools (one heap for CPU tensors, a separate Vulkan/OpenCL allocation for the GPU, and isolated RPC buffers for the NPU), three structural bottlenecks emerge:
1. Artificial Capacity Starvation:
On a 16GB or 32GB unified-memory laptop, carving memory into rigid per-accelerator budgets prevents large models or working sets from utilizing free physical RAM sitting idle in another subsystem's pool.
2. Bandwidth & Power Tax from Redundant Copies:
Copying multi-megabyte or multi-gigabyte tensors between CPU, GPU, and NPU buffers burns LPDDR5x memory bandwidth, stalls compute pipelines on cache flushes, and drains battery life—defeating the primary hardware advantage of an integrated SoC.
3. IOMMU / SMMU Page-Table Churn:
Repeatedly allocating, mapping, and tearing down scatter-gather buffers per inference call adds driver latency. A persistent ZeroPool arena maps physical pages into each device's SMMU once and passes lightweight byte offsets across compute stages.

What Phase 1 Proves (proof_of_concept2)

Phase 1 validates end-to-end zero-copy execution across all three processors on a retail Dell Latitude 7455 (Snapdragon X Elite) running Omarchy Linux (aarch64):
• Single Physical Arena (fd): Allocates a contiguous shared buffer from /dev/dma_heap/system and exposes non-overlapping slices (Slice A, Slice B, Slice C) within the same physical memory allocation.
• Hardware-Verified NPU Dispatch in Signed PD: Demonstrates that production-fused retail X Elite hardware (which enforces cryptographic signature verification on cDSP binaries and blocks Unsigned PD / testsig) can execute production-signed Hexagon V73 HVX/HMX kernels (libbenchmark_skel.so) directly against SMMU-mapped dma_heap slices.
• True 3-Stage Heterogeneous Pipeline (Zero memcpy):
	• Stage 1 (Oryon CPU): Initializes Slice A ([100, 200, 300, 400, 500, 600...]) and flushes cache coherency via DMA_BUF_IOCTL_SYNC.
	• Stage 2 (Adreno X1-85 GPU): Imports the exact same dma_buf file descriptor into Vulkan VkDeviceMemory, executes a SPIR-V compute shader (A * 2 + 100), and writes results directly into Slice B ([300, 500, 700, 900, 1100, 1300...]).
	• Stage 3 (Hexagon V73 NPU): Maps the same dma_buf into the cDSP SMMU (fastrpc_mmap) and executes a 1024-point HVX Fast Fourier Transform (benchmark_fft1024) reading Slice B and writing the transformed spectrum directly into Slice C ([210240, 5294, 4883, 4230, 3408, 2472...]), verified immediately on the CPU.

Repository Structure

Show Code
Download diagram SVG

Building & Running (proof_of_concept2)


Prerequisites

• Snapdragon X Elite (x1e80100) running Linux with /dev/dma_heap/system and /dev/fastrpc-cdsp
• Matching cDSP firmware (qccdsp8380.mbn), fastrpc_shell_3, and production-signed libbenchmark_skel.so in /usr/lib/rfsa/adsp/cdsp/
• gcc, libcdsprpc, vulkan-headers, vulkan-icd-loader, mesa (Turnip), and glslang (glslangValidator)

Build & Execute

bash
cd proof_of_concept2
./build.sh --run
Use code with caution.

Expected Output

```
[STAGE 1 - CPU] Oryon CPU allocated 4 MB shared arena from /dev/dma_heap/system (fd=6) and mapped to CPU vaddr=0xf16c10fb0000
[STAGE 1 - CPU] Oryon CPU wrote Slice A (fd=6, offset 0x0000): [100, 200, 300, 400, 500, 600...]
[STAGE 2 - GPU] Adreno Device: Adreno X1-85
[STAGE 2 - GPU] Adreno X1-85 mapped shared dma_heap fd=6 into Vulkan VkDeviceMemory
[STAGE 2 - GPU] Adreno X1-85 operated on Slice A (offset 0x0000) and wrote Slice B (offset 0x1000) in shared memory
[STAGE 2 - GPU] Oryon CPU read Slice B computed by GPU (A*2+100, offset 0x1000): [300, 500, 700, 900, 1100, 1300...]
[STAGE 3 - NPU] Hexagon V73 NPU mapped shared dma_heap fd=6 into cDSP SMMU
[STAGE 3 - NPU] Hexagon V73 NPU operated on Slice B (offset 0x1000) and wrote HVX FFT1024 to Slice C (offset 0x2000, rc=0x8000040d)
[STAGE 3 - NPU] Oryon CPU read Slice C computed by NPU (offset 0x2000): [210240, 5294, 4883, 4230, 3408, 2472...]
[ZEROPOOL VERIFIED] Oryon CPU -> Adreno X1-85 GPU -> Hexagon V73 NPU -> Oryon CPU all operated zero-copy on fd=6!
```

Roadmap

 • Phase 1 (Complete): Prove unified dma_heap arena allocation and zero-copy execution across CPU, Adreno GPU, and production-signed Hexagon NPU kernels.
 • Phase 2 (Planned):
	• ZeroPool Arena & Ring-Buffer Scheduler: Sub-allocator and dependency graph manager for dynamic tensor lifetimes across CPU/GPU/NPU without fragmentation.
	• HMX Tensor Operations & Linux-Signed QNN/ONNX Runtime Integration: Expand NPU execution from HVX DSP kernels (fft1024, conv3x3) to full HMX matrix multiplication (gemm) and arbitrary compiled QNN/ONNX computation graphs via Linux-signed HTP skels.
	• Arbitrary Kernel Execution: Explore open/signed custom op packages and programmable compute dispatch as Linux X Elite NPU tooling matures.

