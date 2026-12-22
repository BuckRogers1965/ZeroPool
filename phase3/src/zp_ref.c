#include "zp_ref.h"

#include <math.h>
#include <stddef.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

void zp_ref_fft1024(float *re, float *im) {
    const uint32_t N = ZP_FFT_SIZE;

    /* Bit-reversal permutation */
    for (uint32_t i = 1, j = 0; i < N; i++) {
        uint32_t bit = N >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    /* Iterative Cooley-Tukey butterflies */
    for (uint32_t len = 2; len <= N; len <<= 1) {
        double ang = -2.0 * M_PI / (double)len;
        float wlen_r = (float)cos(ang);
        float wlen_i = (float)sin(ang);
        uint32_t half = len >> 1;

        for (uint32_t i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t j = 0; j < half; j++) {
                uint32_t u = i + j;
                uint32_t v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;

                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static int16_t g_ref_b[ZP_BATCH_MAX * ZP_FFT_SIZE];

void zp_ref_preprocess_batch(const zp_arena_t *arena, uint32_t num_frames) {
    const int16_t *in_a = zp_arena_region_a(arena);
    const double two_pi_over_nm1 = (2.0 * M_PI) / 1023.0;

    for (uint32_t f = 0; f < num_frames; f++) {
        const int16_t *src = in_a    + (size_t)f * ZP_HOP_SIZE;
        int16_t       *dst = g_ref_b + (size_t)f * ZP_FFT_SIZE;

        double sum = 0.0;
        for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
            sum += (double)src[i];
        }
        float dc_mean = (float)(sum / 1024.0);

        for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
            float x_cur  = (float)src[i] - dc_mean;
            float x_prev = (i > 0) ? ((float)src[i - 1] - dc_mean) : 0.0f;
            float pre    = x_cur - 0.97f * x_prev;
            float hann   = 0.5f * (1.0f - (float)cos(two_pi_over_nm1 * (double)i));
            float val    = clampf(pre * hann, -32767.0f, 32767.0f);
            dst[i] = (int16_t)lrintf(val);
        }
    }
}

void zp_ref_fft_batch(const zp_arena_t *arena, uint32_t num_frames, float npu_div) {
    int32_t *out_c = zp_arena_region_c(arena);
    float re[ZP_FFT_SIZE], im[ZP_FFT_SIZE];
    float inv = 1.0f / (npu_div > 1e-6f ? npu_div : 1024.0f);

    for (uint32_t f = 0; f < num_frames; f++) {
        const int16_t *src = g_ref_b + (size_t)f * ZP_FFT_SIZE;
        int32_t       *dst = out_c   + (size_t)f * ZP_FFT_SIZE;

        for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
            re[i] = (float)src[i];
            im[i] = 0.0f;
        }

        zp_ref_fft1024(re, im);

        for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
            int32_t rq = (int32_t)lrintf(clampf(re[i] * inv, -32767.0f, 32767.0f));
            int32_t iq = (int32_t)lrintf(clampf(im[i] * inv, -32767.0f, 32767.0f));
            uint32_t packed = ((uint32_t)rq & 0xFFFFu) | (((uint32_t)iq & 0xFFFFu) << 16);
            dst[i] = (int32_t)packed;
        }
    }
}

static uint32_t magma_rgb(float t) {
    static const float stops[5][3] = {
        { 0.001f, 0.000f, 0.014f },
        { 0.316f, 0.071f, 0.485f },
        { 0.716f, 0.215f, 0.475f },
        { 0.986f, 0.535f, 0.382f },
        { 0.987f, 0.991f, 0.749f },
    };
    t = clampf(t, 0.0f, 1.0f);
    float pos = t * 4.0f;
    int idx = (int)pos;
    if (idx >= 4) idx = 3;
    float frac = pos - (float)idx;

    float rf = stops[idx][0] + frac * (stops[idx + 1][0] - stops[idx][0]);
    float gf = stops[idx][1] + frac * (stops[idx + 1][1] - stops[idx][1]);
    float bf = stops[idx][2] + frac * (stops[idx + 1][2] - stops[idx][2]);

    uint32_t r = (uint32_t)clampf(roundf(rf * 255.0f), 0.0f, 255.0f);
    uint32_t g = (uint32_t)clampf(roundf(gf * 255.0f), 0.0f, 255.0f);
    uint32_t b = (uint32_t)clampf(roundf(bf * 255.0f), 0.0f, 255.0f);
    return (r << 16) | (g << 8) | b;
}

void zp_ref_postprocess_batch(const zp_arena_t *arena, uint32_t num_frames,
                              float db_min, float db_max, float scale_norm) {
    const int32_t *in_c  = zp_arena_region_c(arena);
    float         *out_d = zp_arena_region_d(arena);
    uint32_t      *out_e = zp_arena_region_e(arena);
    float inv_scale = 1.0f / (scale_norm > 1e-6f ? scale_norm : 1.0f);
    float inv_span  = 1.0f / ((db_max - db_min) > 1e-3f ? (db_max - db_min) : 1.0f);

    for (uint32_t f = 0; f < num_frames; f++) {
        const int32_t *src = in_c  + (size_t)f * ZP_FFT_SIZE;
        float         *dst_d = out_d + (size_t)f * ZP_NUM_BINS;
        uint32_t      *dst_e = out_e + (size_t)f * ZP_NUM_BINS;

        for (uint32_t bin = 0; bin < ZP_NUM_BINS; bin++) {
            uint32_t w = (uint32_t)src[bin];
            float re = (float)(int16_t)(w & 0xFFFFu);
            float im = (float)(int16_t)(w >> 16);
            float mag = sqrtf(re * re + im * im) * inv_scale;
            float db  = 20.0f * log10f(mag > 1e-6f ? mag : 1e-6f);
            dst_d[bin] = db;
            float norm = clampf((db - db_min) * inv_span, 0.0f, 1.0f);
            dst_e[bin] = magma_rgb(norm);
        }
    }
}
