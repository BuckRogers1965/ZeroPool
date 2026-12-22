#ifndef ZP_NPU_H
#define ZP_NPU_H

#include "zp_arena.h"
#include "remote.h"
#include <stdint.h>

#define ZP_MAX_NPU_LANES 4u

typedef struct {
    remote_handle64 handle;
    int             mapped;
    uint32_t        mapped_pools;
    int             initialized;
    uint32_t        last_stats[4];
} zp_npu_t;

int  zp_npu_init_pools(zp_npu_t *npu, const zp_arena_t *pools, uint32_t num_pools);
void zp_npu_destroy_pools(zp_npu_t *npu, const zp_arena_t *pools, uint32_t num_pools);

int  zp_npu_init(zp_npu_t *npu, const zp_arena_t *arena);
void zp_npu_destroy(zp_npu_t *npu, const zp_arena_t *arena);

/* Phase 4: additional side-by-side NPU lanes. Each lane opens its own FastRPC
 * handle to libbenchmark_skel.so and shares the dma_heap pools already mapped
 * once into the cDSP by zp_npu_init_pools() (no per-lane fastrpc_mmap).
 * Returns 0 on success, or the exact remote_handle64_open rc on failure. */
int  zp_npu_lane_open(zp_npu_t *lane);
void zp_npu_lane_close(zp_npu_t *lane);

int  zp_npu_fft1024_batch(zp_npu_t *npu, const zp_arena_t *arena,
                          uint32_t num_frames,
                          uint32_t in_off_bytes, uint32_t out_off_bytes);

/* Same as zp_npu_fft1024_batch but with a configurable HVX thread count (1 or 2). */
int  zp_npu_fft1024_batch_thr(zp_npu_t *npu, const zp_arena_t *arena, uint32_t batch,
                              size_t src_off, size_t dst_off, uint32_t hvx_threads);

#endif /* ZP_NPU_H */
