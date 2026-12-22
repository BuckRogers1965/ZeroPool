# AGENTS.md — ZeroPool

## Required Skill

Before writing, refactoring, or debugging any code in this repository, **read and follow**:

- [`skills/zeropool-programming/SKILL.md`](skills/zeropool-programming/SKILL.md)

## Non-Negotiable Core Rule

**ZeroPool is strictly zero-copy across CPU, GPU, and NPU.**

- Never introduce `memcpy`, host bounce buffers, per-batch `malloc`/`calloc`, Vulkan staging buffers (`vkCmdCopyBuffer`), or per-batch `mmap`/`fastrpc_mmap` in the hot path.
- Every core (Oryon CPU, Adreno GPU, Hexagon NPU) must read and write persistent `/dev/dma_heap/system` pools **directly in-place** and pass only atomic pool ownership (`pool_idx`) down the pipeline.
- Verify every change with `-O2 -Wall -Wextra -Werror`, ThreadSanitizer (`-fsanitize=thread`), and frame-by-frame `[VERIFY]` parity against the CPU reference.
