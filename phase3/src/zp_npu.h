#ifndef ZP_NPU_H
#define ZP_NPU_H

#include "zp_arena.h"
#include "remote.h"
#include <stdint.h>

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

int  zp_npu_fft1024_batch(zp_npu_t *npu, const zp_arena_t *arena,
                          uint32_t num_frames,
                          uint32_t in_off_bytes, uint32_t out_off_bytes);

#endif /* ZP_NPU_H */
