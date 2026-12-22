#define _GNU_SOURCE
#include "zp_npu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ZP_BENCHMARK_URI   "file:///libbenchmark_skel.so?benchmark_skel_handle_invoke&_modver=1.0&_dom=cdsp"
#define ZP_CDSP_DOMAIN     3
#define ZP_METHOD_FFT_VTCM 18

int zp_npu_init_pools(zp_npu_t *npu, const zp_arena_t *pools, uint32_t num_pools) {
    memset(npu, 0, sizeof(*npu));
    if (!pools || num_pools == 0 || num_pools > ZP_MAX_POOLS) {
        fprintf(stderr, "[NPU] Invalid pool count: %u (max %u)\n", num_pools, ZP_MAX_POOLS);
        return -1;
    }
    for (uint32_t p = 0; p < num_pools; p++) {
        if (!pools[p].is_dma_heap || pools[p].fd < 0) {
            fprintf(stderr, "[NPU] Pool %u requires a dma_heap-backed arena\n", p);
            return -1;
        }
    }

    setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp/cdsp:/usr/lib/rfsa/adsp", 0);

    int rc = remote_handle64_open(ZP_BENCHMARK_URI, &npu->handle);
    if (rc != 0) {
        fprintf(stderr, "[NPU] remote_handle64_open failed: 0x%x\n", (unsigned)rc);
        return rc;
    }

    for (uint32_t p = 0; p < num_pools; p++) {
        rc = fastrpc_mmap(ZP_CDSP_DOMAIN, pools[p].fd, pools[p].base, 0,
                          pools[p].size, FASTRPC_MAP_FD);
        if (rc != 0) {
            fprintf(stderr, "[NPU] fastrpc_mmap failed on pool %u: 0x%x\n", p, (unsigned)rc);
            for (uint32_t k = 0; k < p; k++) {
                fastrpc_munmap(ZP_CDSP_DOMAIN, pools[k].fd, pools[k].base, pools[k].size);
            }
            remote_handle64_close(npu->handle);
            npu->handle = 0;
            return rc;
        }
    }

    npu->mapped = 1;
    npu->mapped_pools = num_pools;
    npu->initialized = 1;
    return 0;
}

int zp_npu_init(zp_npu_t *npu, const zp_arena_t *arena) {
    return zp_npu_init_pools(npu, arena, 1u);
}

int zp_npu_lane_open(zp_npu_t *lane) {
    if (!lane) return -1;
    memset(lane, 0, sizeof(*lane));

    setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp/cdsp:/usr/lib/rfsa/adsp", 0);

    int rc = remote_handle64_open(ZP_BENCHMARK_URI, &lane->handle);
    if (rc != 0) {
        fprintf(stderr, "[NPU] lane remote_handle64_open failed: 0x%x\n", (unsigned)rc);
        lane->handle = 0;
        return rc;
    }

    /* Pools are already fastrpc_mmap'd once by zp_npu_init_pools(); do not remap. */
    lane->mapped = 0;
    lane->mapped_pools = 0;
    lane->initialized = 1;
    return 0;
}

void zp_npu_lane_close(zp_npu_t *lane) {
    if (!lane || !lane->initialized) return;
    if (lane->handle) {
        remote_handle64_close(lane->handle);
    }
    memset(lane, 0, sizeof(*lane));
}

int zp_npu_fft1024_batch_thr(zp_npu_t *npu, const zp_arena_t *arena, uint32_t batch,
                             size_t src_off, size_t dst_off, uint32_t hvx_threads) {
    if (!npu || !npu->initialized || !arena) return -1;
    (void)batch; /* All frames in the batch (up to 1024) are packed as rows of one 1024x1024 2D FFT */
    if (hvx_threads < 1u) hvx_threads = 1u;
    if (hvx_threads > 2u) hvx_threads = 2u; /* thr=4 is known to crash the cDSP PD */

    uint32_t fft_params[4] = {
        ZP_NPU_SRC_BYTES,
        ZP_NPU_DST_BYTES / 4u,
        1u,
        (hvx_threads & 0xFFu) << 8 /* 0x0100 = 1 HVX thread, 0x0200 = 2 HVX threads on VTCM */
    };
    uint32_t stats[4] = { 0, 0, 0, 0 };

    void *in_ptr  = arena->base + src_off;
    void *out_ptr = arena->base + dst_off;

    remote_arg fft_args[4] = {
        { .buf = { .pv = fft_params, .nLen = sizeof(fft_params) } },
        { .buf = { .pv = in_ptr,     .nLen = ZP_NPU_SRC_BYTES } },
        { .buf = { .pv = stats,      .nLen = sizeof(stats) } },
        { .buf = { .pv = out_ptr,    .nLen = ZP_NPU_DST_BYTES } },
    };

    int rc = remote_handle64_invoke(npu->handle, REMOTE_SCALARS_MAKE(ZP_METHOD_FFT_VTCM, 2, 2), fft_args);
    if (rc != 0) {
        fprintf(stderr, "[NPU] benchmark_fft1024_vtcm failed: 0x%x\n", (unsigned)rc);
        return rc;
    }

    memcpy(npu->last_stats, stats, sizeof(stats));
    return 0;
}

int zp_npu_fft1024_batch(zp_npu_t *npu, const zp_arena_t *arena,
                         uint32_t num_frames,
                         uint32_t in_off_bytes, uint32_t out_off_bytes) {
    return zp_npu_fft1024_batch_thr(npu, arena, num_frames,
                                    (size_t)in_off_bytes, (size_t)out_off_bytes, 2u);
}

void zp_npu_destroy_pools(zp_npu_t *npu, const zp_arena_t *pools, uint32_t num_pools) {
    if (!npu || !npu->initialized) return;
    if (npu->mapped && pools) {
        uint32_t n = (num_pools < npu->mapped_pools) ? num_pools : npu->mapped_pools;
        for (uint32_t p = 0; p < n; p++) {
            if (pools[p].base && pools[p].fd >= 0) {
                fastrpc_munmap(ZP_CDSP_DOMAIN, pools[p].fd, pools[p].base, pools[p].size);
            }
        }
    }
    if (npu->handle) {
        remote_handle64_close(npu->handle);
    }
    memset(npu, 0, sizeof(*npu));
}

void zp_npu_destroy(zp_npu_t *npu, const zp_arena_t *arena) {
    zp_npu_destroy_pools(npu, arena, 1u);
}
