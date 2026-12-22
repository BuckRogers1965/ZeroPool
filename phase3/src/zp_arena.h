#ifndef ZP_ARENA_H
#define ZP_ARENA_H

#include <stddef.h>
#include <stdint.h>

#define ZP_ARENA_SIZE       (16u * 1024u * 1024u)
#define ZP_MAX_POOLS        32u
#define ZP_DEFAULT_POOLS    8u
#define ZP_BATCH_MAX        1024u
#define ZP_FFT_SIZE         1024u
#define ZP_HOP_SIZE         512u
#define ZP_NUM_BINS         512u

/* FastCV fcvFFTu8 (benchmark_fft1024 / benchmark_fft1024_vtcm) exact 2D 1024x1024 sizes */
#define ZP_NPU_SRC_BYTES    (1024u * 1024u)        /* 1 MB: uint8[1024][1024] */
#define ZP_NPU_DST_BYTES    (1024u * 8192u)        /* 8 MB: int32[1024][2048] planar complex */

/* Page-aligned byte offsets inside each 16 MB arena (15 MB used) */
#define ZP_OFF_REGION_A     0x000000u  /* 2 MB: int16[1024][1024]  Raw PCM Batch */
#define ZP_OFF_REGION_B     0x200000u  /* 1 MB: uint8[1024][1024]  NPU 2D FFT Input (rows 0..batch-1) */
#define ZP_OFF_REGION_C     0x300000u  /* 8 MB: int32[1024][2048]  NPU 2D FFT Output (planar re/im) */
#define ZP_OFF_REGION_D     0xB00000u  /* 2 MB: float[1024][512]   Power Spectrum (dB) */
#define ZP_OFF_REGION_E     0xD00000u  /* 2 MB: uint32[1024][512]  Packed RGB Spectrogram */

/* Word (uint32) offsets for Vulkan SSBO push constants */
#define ZP_WORD_OFF_A       (ZP_OFF_REGION_A / 4u)
#define ZP_WORD_OFF_B       (ZP_OFF_REGION_B / 4u)
#define ZP_WORD_OFF_C       (ZP_OFF_REGION_C / 4u)
#define ZP_WORD_OFF_D       (ZP_OFF_REGION_D / 4u)
#define ZP_WORD_OFF_E       (ZP_OFF_REGION_E / 4u)

typedef struct {
    int      fd;            /* dma_buf fd, or -1 in malloc fallback mode */
    uint8_t *base;          /* CPU virtual address */
    size_t   size;          /* ZP_ARENA_SIZE */
    int      is_dma_heap;   /* 1 if backed by /dev/dma_heap/system */
} zp_arena_t;

int  zp_arena_init(zp_arena_t *arena, int use_dma_heap);
void zp_arena_destroy(zp_arena_t *arena);

void zp_arena_sync_start(const zp_arena_t *arena, int is_write);
void zp_arena_sync_end(const zp_arena_t *arena, int is_write);

static inline int16_t  *zp_arena_region_a(const zp_arena_t *a) { return (int16_t  *)(a->base + ZP_OFF_REGION_A); }
static inline uint8_t  *zp_arena_region_b_u8(const zp_arena_t *a) { return (uint8_t *)(a->base + ZP_OFF_REGION_B); }
static inline int32_t  *zp_arena_region_b(const zp_arena_t *a) { return (int32_t  *)(a->base + ZP_OFF_REGION_B); }
static inline int32_t  *zp_arena_region_c(const zp_arena_t *a) { return (int32_t  *)(a->base + ZP_OFF_REGION_C); }
static inline float    *zp_arena_region_d(const zp_arena_t *a) { return (float    *)(a->base + ZP_OFF_REGION_D); }
static inline uint32_t *zp_arena_region_e(const zp_arena_t *a) { return (uint32_t *)(a->base + ZP_OFF_REGION_E); }

#endif /* ZP_ARENA_H */
