#ifndef ZP_REF_H
#define ZP_REF_H

#include "zp_arena.h"
#include <stdint.h>

/* In-place radix-2 Cooley-Tukey 1024-point complex FFT */
void zp_ref_fft1024(float *re, float *im);

/* Reference CPU implementations matching GPU/NPU stages on the same arena */
void zp_ref_preprocess_batch(const zp_arena_t *arena, uint32_t num_frames);
void zp_ref_fft_batch(const zp_arena_t *arena, uint32_t num_frames, float npu_div);
void zp_ref_postprocess_batch(const zp_arena_t *arena, uint32_t num_frames,
                              float db_min, float db_max, float scale_norm);

#endif /* ZP_REF_H */
