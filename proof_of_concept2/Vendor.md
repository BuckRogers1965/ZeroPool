
Technical Write-Up: Extracting, Matching, and Staging Vendor Firmware & SDK Packages for Snapdragon X Elite Linux


1. Executive Summary

Running heterogeneous compute across the CPU, GPU, and Hexagon V73 NPU (cDSP) on a retail Dell Latitude 7455 (Snapdragon X Elite / x1e80100) under Linux requires reconciling three separate vendor software ecosystems that were never packaged to work together out of the box:
1. Linux Kernel & Userspace FastRPC (libcdsprpc): Expects ELF binaries in /usr/lib/rfsa/adsp/cdsp/ matching the active cDSP firmware build.
2. OEM Windows 11 ARM64 Driver Drops (Dell Y9XHN_A00-00): Contains the laptop's production-signed Hexagon firmware (qccdsp8380.mbn), FastRPC shells (fastrpc_shell_3), and CDSP runtime libraries—bundled inside Windows driver .cab/folder hierarchies alongside Windows-only MCDM binaries.
3. Qualcomm Linux SDKs (Hexagon SDK 6.7.0 & QAIRT 2.43.0): Provides host-side C headers (remote.h), ARM64 userspace stubs (libQnnHtpV73Stub.so), and ELF signing tools (elfsigner.py), but ships x86_64 host binaries and unsigned Hexagon skeletons.
This document details how each vendor package was audited, filtered, and staged to construct a clean, reproducible Linux build and runtime environment for ZeroPool.

2. Vendor Package Inventory & Roles


Source Package	Platform Target	Artifacts Used	Purpose in ZeroPool
Dell Latitude 7455 Chipset Package (Y9XHN_A00-00/qcnspmcdm_ext_cdsp8380/CDSP/)	Windows 11 ARM64 (Hexagon V73 ELF)	fastrpc_shell_3, libc++.so.1, libc++abi.so.1, libbenchmark_skel.so	Production-signed cDSP shell, Hexagon C++ runtime, and CRM-matched HVX/HMX compute skeleton
Dell Latitude 7455 HTP Package (Y9XHN_A00-00/qcnspmcdm8380/HTP/)	Windows 11 ARM64 (MCDM)	libQnnHtpV73SkelDrv.so (Rejected)	Audited via readelf; excluded due to Windows MCDM u2g_client_open dependency
Qualcomm Hexagon SDK 6.7.0 (Hexagon_SDK_Linux_6.7.0)	Linux (x86_64 host / Hexagon target)	remote.h, remote_work.h, AEEStdDef.h (incs/stddef/)	FastRPC C API headers (remote_handle64_open, fastrpc_mmap, REMOTE_SCALARS_MAKE)
Qualcomm QAIRT SDK 2.43.0 (v2.43.0.260128)	Linux (aarch64-oe-linux-gcc11.2)	libQnnHtp.so, libQnnHtpV73Stub.so	Host-side QNN provider & V73 stub libraries (staged for Phase 2 Linux-signed HTP skel integration)
System Linux Packages (Arch / Omarchy)	Linux aarch64	libcdsprpc.so, mesa (Turnip), vulkan-headers, glslang, llvm	Kernel FastRPC transport, Vulkan dma_buf GPU driver, SPIR-V shader compiler, and elf32-hexagon disassembler


3. Step-by-Step Package Resolution


Step 1: Isolating Pure-FastRPC Binaries from Windows MCDM Drivers

Dell's Windows driver extraction (Latitude7455firmware/Win11/arm64/) mixes thousands of .dll, .cat, .inf, and Hexagon .so files across multiple subsystems (ADSP, CDSP, HTP, Camera).
• Filtering: Recursive find queries isolated only .so files (-iname "*.so"), separating the CDSP subsystem package (qcnspmcdm_ext_cdsp8380/CDSP/) from the Windows HTP package (qcnspmcdm8380/HTP/).
• ABI & Build Verification:
	• Running strings against the .so files confirmed their exact Qualcomm CRM firmware build stamp:text
CDSP.HT.2.9.c1-00078-HAMOA-1_20251101_183151
Use code with caution.
Matching fastrpc_shell_3 and libbenchmark_skel.so to the exact same CRM build as the booted qccdsp8380.mbn firmware prevented FastRPC protocol/struct version skew.
	• Running readelf -d and readelf --dyn-syms verified two critical requirements before staging any binary onto Linux:
		1. Every DT_NEEDED dependency (libc++.so.1, libc++abi.so.1) was present from the same signed CDSP drop (mixing unsigned Hexagon SDK libc++.so.1 files caused SIGNEDPD signature rejection).
		2. No Windows MCDM bridge symbols (u2g_client_open, u2g_client_close) appeared in UND dynamic symbol entries.

Step 2: Staging the cDSP Runtime Directory (/usr/lib/rfsa/adsp/cdsp/)

Tracing libcdsprpc.so with strace -f -e trace=openat revealed that the Linux FastRPC daemon/library searches /usr/lib/rfsa/adsp/cdsp/ first before falling back to /usr/lib/dsp/cdsp/.
• Staged Runtime Set (/usr/lib/rfsa/adsp/cdsp/):
	• fastrpc_shell_3 — Production-signed cDSP user protection domain shell
	• libc++.so.1 & libc++abi.so.1 — Production-signed Hexagon C++ standard runtime
	• libbenchmark_skel.so — Production-signed HVX/HMX compute skeleton
• Cleanup: Any leftover unsigned .so files or testsig-*.so artifacts were removed from /usr/lib/rfsa/adsp/cdsp/ so libcdsprpc would not attempt test-signature loading during SIGNEDPD initialization.

Step 3: Decoupling Host Headers from x86_64 SDK Trees

Qualcomm's Hexagon_SDK_Linux_6.7.0 bundles x86_64 host tools (which require qemu-x86_64-static + /lib64/ld-linux-x86-64.so.2 on an aarch64 host), whereas the C interface headers required to compile against /usr/lib/libcdsprpc.so are architecture-independent:
• Header Extraction: Located remote.h (and sibling headers such as remote_work.h) along with incs/stddef/*.h (AEEStdDef.h, AEEStdErr.h) inside the Hexagon SDK tree.
• Self-Contained Repo Vendoring: Copied only the required FastRPC C headers into proof_of_concept2/include/ (with 0644 permissions) so build.sh compiles natively on aarch64 with -Iinclude -lcdsprpc -lvulkan and zero external SDK path dependencies.
• Native Tooling Replacement: Replaced x86_64 hexagon-llvm-objdump with native Arch aarch64 llvm-objdump (which natively supports elf32-hexagon) and native glslangValidator for compiling Vulkan compute shaders (shaders/gpu_transform.comp → build/gpu_transform.spv).

Step 4: Device Node Permissions & Build Hygiene

• Device Access: Unified memory allocation (/dev/dma_heap/system) and cDSP RPC dispatch (/dev/fastrpc-cdsp) default to root-only permissions (0600), requiring either sudo execution or a udev rule granting 0666 mode on dma_heap/system and fastrpc-cdsp*.
• Repository Isolation: Separated the clean three-stage build (proof_of_concept2/) from earlier QAIRT experiments (proof_of_concept/), tracking only source (src/), shaders (shaders/), vendored headers (include/), and build.sh while ignoring compiled artifacts (proof_of_concept2/build/) in .gitignore.

