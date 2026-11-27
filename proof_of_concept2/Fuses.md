
Technical Write-Up: Navigating OEM Hardware Fuses and Hexagon cDSP Libraries on Snapdragon X Elite Linux


1. Executive Summary

While building ZeroPool—a unified, zero-copy /dev/dma_heap/system memory allocator shared across the Oryon CPU, Adreno X1-85 GPU, and Hexagon V73 NPU (cDSP) on a retail Dell Latitude 7455 (Snapdragon X Elite / x1e80100) running Linux—we hit a wall at the NPU dispatch layer.
Standard Qualcomm QAIRT SDK workflows assume either a development board with unlocked eFuses (allowing Unsigned Process Domains via testsig) or a Linux-signed QNN HTP runtime skeleton (libQnnHtpV73Skel.so). On a retail OEM laptop running Linux, neither works out of the box.
Through strace syscall tracing, ELF symbol analysis (readelf), and Hexagon V73 disassembly (llvm-objdump), we mapped out the exact security and ABI constraints enforced by the silicon and firmware, and bypassed them using a CRM-matched, production-signed Hexagon compute skeleton (libbenchmark_skel.so) invoked directly over FastRPC.

2. The Four Barriers & How Each Was Diagnosed


Barrier 1: FastRPC Search Path & Environment Traps (0x80000406 / AEE_ENOSUCH)

• Symptom: Initializing QNN (deviceCreate(SIGNEDPD)) failed immediately with DspTransport.openSession qnn_open failed, 0x80000406 (AEE_ENOSUCH — No such file or directory).
• Root Causes:
	1. Delimiter Mismatch: On Linux, Qualcomm's libcdsprpc.so parses ADSP_LIBRARY_PATH using colons (:), whereas sample code ported from Windows used semicolons (;), causing libcdsprpc to treat the entire search list as a single nonexistent path.
	2. sudo Environment Stripping: Running binaries under sudo stripped ADSP_LIBRARY_PATH and LD_LIBRARY_PATH (env_reset), forcing libcdsprpc back to its compiled-in default search order (/usr/lib/rfsa/adsp/cdsp/ ahead of /usr/lib/dsp/cdsp/).
• Resolution: Placed all matching cDSP binaries directly into /usr/lib/rfsa/adsp/cdsp/ and passed environment variables explicitly via sudo env ....

Barrier 2: Retail OEM Hardware eFuses Block Unsigned PD (0x8000054f)

• Hypothesis: Because QAIRT 2.43.0 only distributes libQnnHtpV73Skel.so in its lib/hexagon-v73/unsigned/ directory, we tested whether the Dell Latitude 7455's cDSP would accept a developer test signature (testsig) inside an Unsigned Process Domain (useSignedProcessDomain = false).
• Diagnostic:
	• Using strace -f -e trace=openat, we observed libcdsprpc probing for a device-specific signature filename containing the SoC's exact 32-bit serial number:text
openat(AT_FDCWD, "/usr/lib/rfsa/adsp/cdsp/testsig-0xd2bbc295.so", O_RDONLY)
Use code with caution.
	• Using Qualcomm's elfsigner.py -t 0xd2bbc295, we generated testsig-0xd2bbc295.so and placed it alongside fastrpc_shell_unsigned_3 in /usr/lib/rfsa/adsp/cdsp/.
	• When npu_add_one opened /dev/fastrpc-cdsp (Unsigned PD), libcdsprpc found testsig-0xd2bbc295.so and passed it to the cDSP firmware (qccdsp8380.mbn). The FASTRPC_IOCTL_INVOKE call immediately returned 0x8000054f (0x0000014f).
• Finding: On retail Dell Latitude 7455 hardware, the SoC's one-time programmable hardware eFuses are blown for production. The cDSP root-of-trust enforces cryptographic signature verification on every loaded ELF and unconditionally rejects testsig / Unsigned PD sessions. Any code executed on the NPU must run inside a Signed Process Domain (SIGNEDPD / fastrpc_shell_3) and carry a valid Qualcomm/OEM production signature.

Barrier 3: Windows MCDM ABI Incompatibility in Extracted HTP Skels (u2g_client_open)

• Hypothesis: Since Dell's Windows 11 ARM64 chipset driver package (Y9XHN_A00-00) ships production-signed Hexagon binaries matched to the laptop's qccdsp8380.mbn firmware, we extracted libQnnHtpV73SkelDrv.so (and libSnpeHtpV73Skel.so) from the Dell driver archive.
• Diagnostic:
	• readelf -d confirmed that libQnnHtpV73SkelDrv.so had the expected SONAME: [libQnnHtpV73Skel.so] and linked against libc++.so.1 and libc++abi.so.1 (both also present in Dell's qcnspmcdm_ext_cdsp8380/CDSP/ folder).
	• However, even with Dell's signed libc++.so.1 and libc++abi.so.1 installed in /usr/lib/rfsa/adsp/cdsp/, loading libQnnHtpV73SkelDrv.so on Linux still failed with 0x80000406.
	• Inspecting the dynamic symbol table (readelf --dyn-syms) exposed the exact culprit:text
5234: 00000000 0 NOTYPE GLOBAL DEFAULT UND u2g_client_open
Use code with caution.
• Finding: Qualcomm's Windows NPU driver skeletons (*SkelDrv.so and Windows libSnpeHtpV73Skel.so) are compiled against Windows' MCDM (Microsoft Compute Driver Model) user-to-GPU/DSP bridge (u2g_client_open / u2g_client_close). Those symbols do not exist in Linux's fastrpc_shell_3, causing the Hexagon dynamic linker to abort with AEE_ENOSUCH (0x80000406) even though the binary's cryptographic signature is valid.

Barrier 4: Discovering & Reverse-Engineering libbenchmark_skel.so

• Discovery: Auditing the remaining .so binaries inside Dell's qcnspmcdm_ext_cdsp8380/CDSP/ firmware directory revealed a set of pure-FastRPC, production-signed CDSP skeletons compiled in the exact same CRM build (CDSP.HT.2.9.c1-00078-HAMOA-1_20251101_183151) as the running qccdsp8380.mbn firmware and fastrpc_shell_3—with zero u2g_client_* dependencies.
• Most notably, libbenchmark_skel.so exported 24 production-signed HVX vector and HMX tensor compute kernels:
	• HMX Tensor Cores: benchmark_gemmOpen, benchmark_gemmRun, benchmark_convdw_hmx, benchmark_mb_hmx_conv3x3
	• HVX Vector Units: benchmark_fft1024, benchmark_conv3x3, benchmark_gaussian7x7, benchmark_bilateral9x9, benchmark_sobel3x3, benchmark_histogram, benchmark_ncc8x8
• Reconstructing the FastRPC Interface Without IDL Headers:
	1. Extracting embedded strings gave the exact multi-domain FastRPC URI:text
file:///libbenchmark_skel.so?benchmark_skel_handle_invoke&_modver=1.0&_dom=cdsp
Use code with caution.
	2. Calling remote_handle64_open() succeeded (handle != 0), and fastrpc_mmap(3, dmabuf_fd, arena, 0, ARENA_SIZE, FASTRPC_MAP_FD) returned 0x0—proving the cDSP accepted the signature and mapped our ZeroPool /dev/dma_heap/system buffer directly into its SMMU.
	3. Because the QAIC .idl header for benchmark was not bundled in Hexagon SDK 6.7.0, initial remote_handle64_invoke() calls returned 0x8000040e (AEE_EBADPARM).
	4. Using native llvm-objdump -d (elf32-hexagon) on benchmark_skel_handle_invoke (0x131dc) and decoding its 32-entry PC-relative jump table (0x1c240), we recovered the exact QAIC method indices and buffer scalar layouts:
		• Method 0: Multi-domain open (REMOTE_SCALARS_MAKEX(0, 0, 2, 0, 0, 1), handled automatically by remote_handle64_open, shifting user method indices by +1)
		• Method 22 (0x15948): benchmark_query (REMOTE_SCALARS_MAKE(22, 1, 1)) — returned 0x0 and enumerated all 24 active CDSP kernels.
		• Method 17 (0x15118): benchmark_fft1024 (REMOTE_SCALARS_MAKE(17, 2, 2)) — accepted two 4096-byte slices (Slice B input, Slice C output) pointing directly into our ZeroPool dma_heap virtual address range and executed a 1024-point HVX FFT in-place on the NPU.

3. Summary Architecture (Phase 1 Verified)

By combining /dev/dma_heap/system with Mesa Turnip (Adreno X1-85) and Dell's CRM-matched libbenchmark_skel.so (Hexagon V73), ZeroPool achieves true three-way zero-copy compute on retail X Elite hardware:

Stage	Processor	Mechanism	Shared Buffer Slice
1. Init	Oryon CPU	mmap() + DMA_BUF_IOCTL_SYNC	Writes Slice A (offset 0x0000)
2. Transform	Adreno X1-85 GPU	Vulkan VK_EXT_external_memory_dma_buf	Reads Slice A → Writes Slice B (offset 0x1000)
3. DSP/Tensor	Hexagon V73 NPU	FastRPC fastrpc_mmap + SIGNEDPD	Reads Slice B → Writes Slice C (offset 0x2000)
4. Verify	Oryon CPU	DMA_BUF_IOCTL_SYNC + direct pointer read	Reads Slice B & Slice C (0 copies)


4. Implications for Phase 2

1. Immediate Tensor & DSP Acceleration: We can invoke benchmark_gemmOpen / benchmark_gemmRun (Method 6 / 7) and benchmark_convdw_hmx (Method 25) in libbenchmark_skel.so to run hardware HMX matrix multiplications directly on ZeroPool tensors today.
2. Arbitrary Neural Graphs (QNN / ONNX): Full custom QNN/ONNX graph execution on retail fused X Elite laptops under Linux requires a Linux-compiled, Qualcomm-signed libQnnHtpV73Skel.so (built without Windows MCDM's u2g_client_open dependency, such as the binaries distributed in Ubuntu/Linaro qcom-x1e userspace packages). Once dropped into /usr/lib/rfsa/adsp/cdsp/, ZeroPool's dma_heap + QNN_HTP_MEM_SHARED_BUFFER layer will attach to it with zero architectural changes.

