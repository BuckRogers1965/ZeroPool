#define _GNU_SOURCE
#include "zp_arena.h"
#include "zp_gpu.h"
#include "zp_npu.h"
#include "zp_ref.h"
#include "zp_wav.h"

#include <libgen.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Calibration constants for benchmark_fft1024 (1/1024 Q15 scaling) */
#define ZP_NPU_FFT_DIV      1024.0f
#define ZP_DB_SCALE         16384.0f
#define ZP_DB_MIN           (-80.0f)
#define ZP_DB_MAX           (-18.0f)
#define ZP_ANALYZE_THREADS  4u

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void resolve_shader_dir(char *out_dir, size_t out_sz) {
    char exe_path[512];
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len > 0) {
        exe_path[len] = '\0';
        char *dir = dirname(exe_path);
        char probe[600];
        snprintf(probe, sizeof(probe), "%s/stft_preprocess.spv", dir);
        if (access(probe, R_OK) == 0) {
            snprintf(out_dir, out_sz, "%s", dir);
            return;
        }
    }
    snprintf(out_dir, out_sz, "build");
}

typedef struct {
    const int16_t *wav_samples; /* non-NULL for WAV file input; NULL for zero-copy direct synth */
    size_t         num_samples;
    uint32_t       sample_rate;
    double         duration_sec;
} zp_source_t;

typedef struct {
    uint32_t peak_bin;
    float    peak_db;
    float    flux;
    float    noise_floor;
} frame_summary_t;

typedef struct {
    double   total_ms;
    double   cpu_pack_ms;
    double   gpu_pre_ms;
    double   npu_fft_ms;
    double   gpu_post_ms;
    double   cpu_analyze_ms;
    uint32_t total_frames;
    uint32_t num_transients;
    uint32_t num_pools;
    uint32_t batch_size;
    uint32_t peak_in_flight;
    uint32_t total_handoffs;
    float    *all_power_db; /* [total_frames][512], owned by caller if requested */
    uint32_t *all_rgb;      /* [total_frames][512], owned by caller if requested */
} run_result_t;

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static void fill_region_a(int16_t *reg_a, const zp_source_t *src,
                          size_t start_sample, size_t num_samples) {
    if (src->wav_samples) {
        memcpy(reg_a, src->wav_samples + start_sample, num_samples * sizeof(int16_t));
    } else {
        zp_wav_synth_chunk(reg_a, start_sample, num_samples,
                           src->duration_sec, src->sample_rate);
    }
}

static int write_ppm(const char *path, const uint32_t *rgb, uint32_t num_frames) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "[OUT] Cannot write PPM: %s\n", path);
        return -1;
    }
    fprintf(f, "P6\n%u %u\n255\n", num_frames, ZP_NUM_BINS);

    uint8_t *row = (uint8_t *)malloc((size_t)num_frames * 3u);
    if (!row) { fclose(f); return -1; }

    /* Flip vertically so low frequencies (bin 0) are at bottom, Nyquist (bin 511) at top */
    for (uint32_t y = 0; y < ZP_NUM_BINS; y++) {
        uint32_t bin = (ZP_NUM_BINS - 1u) - y;
        for (uint32_t x = 0; x < num_frames; x++) {
            uint32_t px = rgb[(size_t)x * ZP_NUM_BINS + bin];
            row[3 * x + 0] = (uint8_t)((px >> 16) & 0xFFu);
            row[3 * x + 1] = (uint8_t)((px >> 8) & 0xFFu);
            row[3 * x + 2] = (uint8_t)(px & 0xFFu);
        }
        fwrite(row, 1, (size_t)num_frames * 3u, f);
    }

    free(row);
    fclose(f);
    return 0;
}

/* =========================================================================
 * Thread-safe integer pool-index queues for the multi-pool assembly line
 * ========================================================================= */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    uint32_t        ring[ZP_MAX_POOLS];
    uint32_t        head;
    uint32_t        tail;
    uint32_t        count;
    int             closed;
    int             aborted;
} pool_queue_t;

static void pq_init(pool_queue_t *q) {
    memset(q, 0, sizeof(*q));
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
}

static void pq_destroy(pool_queue_t *q) {
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
}

static void pq_push(pool_queue_t *q, uint32_t pool_idx) {
    pthread_mutex_lock(&q->mu);
    q->ring[q->tail] = pool_idx;
    q->tail = (q->tail + 1u) % ZP_MAX_POOLS;
    q->count++;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

/* Returns 1 if popped, 0 if closed & empty or aborted */
static int pq_pop(pool_queue_t *q, uint32_t *out_pool) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0 && !q->closed && !q->aborted) {
        pthread_cond_wait(&q->cv, &q->mu);
    }
    if (q->aborted || (q->count == 0 && q->closed)) {
        pthread_mutex_unlock(&q->mu);
        return 0;
    }
    *out_pool = q->ring[q->head];
    q->head = (q->head + 1u) % ZP_MAX_POOLS;
    q->count--;
    pthread_mutex_unlock(&q->mu);
    return 1;
}

static void pq_close(pool_queue_t *q) {
    pthread_mutex_lock(&q->mu);
    q->closed = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void pq_abort(pool_queue_t *q) {
    pthread_mutex_lock(&q->mu);
    q->aborted = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

/* Priority dual-queue for the single GPU worker (always prioritizes POST over PRE) */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    uint32_t        pre_ring[ZP_MAX_POOLS];
    uint32_t        pre_head, pre_tail, pre_count;
    uint32_t        post_ring[ZP_MAX_POOLS];
    uint32_t        post_head, post_tail, post_count;
    int             pre_done;
    int             post_done;
    int             aborted;
} gpu_queue_t;

typedef enum {
    GPU_OP_NONE = 0,
    GPU_OP_PRE  = 1,
    GPU_OP_POST = 2
} gpu_op_t;

static void gq_init(gpu_queue_t *q) {
    memset(q, 0, sizeof(*q));
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
}

static void gq_destroy(gpu_queue_t *q) {
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
}

static void gq_push_pre(gpu_queue_t *q, uint32_t pool_idx) {
    pthread_mutex_lock(&q->mu);
    q->pre_ring[q->pre_tail] = pool_idx;
    q->pre_tail = (q->pre_tail + 1u) % ZP_MAX_POOLS;
    q->pre_count++;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void gq_push_post(gpu_queue_t *q, uint32_t pool_idx) {
    pthread_mutex_lock(&q->mu);
    q->post_ring[q->post_tail] = pool_idx;
    q->post_tail = (q->post_tail + 1u) % ZP_MAX_POOLS;
    q->post_count++;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void gq_mark_pre_done(gpu_queue_t *q) {
    pthread_mutex_lock(&q->mu);
    q->pre_done = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void gq_mark_post_done(gpu_queue_t *q) {
    pthread_mutex_lock(&q->mu);
    q->post_done = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void gq_abort(gpu_queue_t *q) {
    pthread_mutex_lock(&q->mu);
    q->aborted = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static gpu_op_t gq_pop(gpu_queue_t *q, uint32_t *out_pool) {
    pthread_mutex_lock(&q->mu);
    while (q->post_count == 0 && q->pre_count == 0 &&
           !(q->pre_done && q->post_done) && !q->aborted) {
        pthread_cond_wait(&q->cv, &q->mu);
    }
    if (q->aborted) {
        pthread_mutex_unlock(&q->mu);
        return GPU_OP_NONE;
    }
    if (q->post_count > 0) {
        *out_pool = q->post_ring[q->post_head];
        q->post_head = (q->post_head + 1u) % ZP_MAX_POOLS;
        q->post_count--;
        pthread_mutex_unlock(&q->mu);
        return GPU_OP_POST;
    }
    if (q->pre_count > 0) {
        *out_pool = q->pre_ring[q->pre_head];
        q->pre_head = (q->pre_head + 1u) % ZP_MAX_POOLS;
        q->pre_count--;
        pthread_mutex_unlock(&q->mu);
        return GPU_OP_PRE;
    }
    pthread_mutex_unlock(&q->mu);
    return GPU_OP_NONE;
}

/* =========================================================================
 * Assembly-line shared context and worker threads
 * ========================================================================= */

typedef struct {
    uint32_t batch_idx;
    uint32_t f_base;
    uint32_t batch_frames;
} pool_meta_t;

typedef struct {
    const zp_source_t *src;
    zp_arena_t        *pools;
    uint32_t           num_pools;
    uint32_t           batch_size;
    uint32_t           total_frames;
    uint32_t           total_batches;

    zp_gpu_t          *gpu;
    zp_npu_t          *npu;

    pool_meta_t        meta[ZP_MAX_POOLS];
    uint32_t           pool_dirty_rows[ZP_MAX_POOLS];

    pool_queue_t       q_free;
    gpu_queue_t        q_gpu;
    pool_queue_t       q_npu;
    pool_queue_t       q_analyze;

    frame_summary_t   *summaries;      /* [total_frames] */
    float             *batch_first_db; /* [total_batches][512] */
    float             *batch_last_db;  /* [total_batches][512] */
    float             *all_db;         /* optional [total_frames][512] */
    uint32_t          *all_rgb;        /* optional [total_frames][512] */

    pthread_mutex_t    stat_mu;
    double             fill_ms;
    double             gpu_pre_ms;
    double             npu_fft_ms;
    double             gpu_post_ms;
    double             analyze_ms;
    uint32_t           in_flight;
    uint32_t           peak_in_flight;
    uint32_t           total_handoffs;
    int                error;
} pipe_ctx_t;

static void pipe_abort(pipe_ctx_t *ctx, int err) {
    pthread_mutex_lock(&ctx->stat_mu);
    if (ctx->error == 0) ctx->error = err;
    pthread_mutex_unlock(&ctx->stat_mu);

    pq_abort(&ctx->q_free);
    gq_abort(&ctx->q_gpu);
    pq_abort(&ctx->q_npu);
    pq_abort(&ctx->q_analyze);
}

static void *fill_worker(void *arg) {
    pipe_ctx_t *ctx = (pipe_ctx_t *)arg;

    for (uint32_t b = 0; b < ctx->total_batches; b++) {
        uint32_t p = 0;
        if (!pq_pop(&ctx->q_free, &p)) {
            return NULL;
        }

        pthread_mutex_lock(&ctx->stat_mu);
        ctx->in_flight++;
        if (ctx->in_flight > ctx->peak_in_flight) {
            ctx->peak_in_flight = ctx->in_flight;
        }
        pthread_mutex_unlock(&ctx->stat_mu);

        uint32_t f_base = b * ctx->batch_size;
        uint32_t batch = ctx->total_frames - f_base;
        if (batch > ctx->batch_size) batch = ctx->batch_size;

        ctx->meta[p].batch_idx    = b;
        ctx->meta[p].f_base       = f_base;
        ctx->meta[p].batch_frames = batch;

        double t0 = now_ms();
        zp_arena_sync_start(&ctx->pools[p], 1);

        int16_t *reg_a = zp_arena_region_a(&ctx->pools[p]);
        size_t start_sample = (size_t)f_base * ZP_HOP_SIZE;
        size_t num_samples  = (size_t)(batch - 1u) * ZP_HOP_SIZE + ZP_FFT_SIZE;
        fill_region_a(reg_a, ctx->src, start_sample, num_samples);

        /* Ensure unused Region B rows are zeroed if this pool previously held more rows */
        if (batch < ctx->pool_dirty_rows[p]) {
            uint8_t *reg_b = zp_arena_region_b_u8(&ctx->pools[p]);
            memset(reg_b + (size_t)batch * ZP_FFT_SIZE, 0,
                   (size_t)(ctx->pool_dirty_rows[p] - batch) * ZP_FFT_SIZE);
        }
        ctx->pool_dirty_rows[p] = batch;

        zp_arena_sync_end(&ctx->pools[p], 1);
        double t1 = now_ms();

        pthread_mutex_lock(&ctx->stat_mu);
        ctx->fill_ms += (t1 - t0);
        ctx->total_handoffs++;
        pthread_mutex_unlock(&ctx->stat_mu);

        gq_push_pre(&ctx->q_gpu, p);
    }

    gq_mark_pre_done(&ctx->q_gpu);
    return NULL;
}

static void *gpu_worker(void *arg) {
    pipe_ctx_t *ctx = (pipe_ctx_t *)arg;
    uint32_t pre_dispatched = 0;

    for (;;) {
        uint32_t p = 0;
        gpu_op_t op = gq_pop(&ctx->q_gpu, &p);
        if (op == GPU_OP_NONE) {
            break;
        }

        uint32_t batch = ctx->meta[p].batch_frames;
        if (op == GPU_OP_PRE) {
            double t0 = now_ms();
            int rc = zp_gpu_preprocess_pool(ctx->gpu, p, batch,
                                            ZP_WORD_OFF_A, ZP_WORD_OFF_B);
            double t1 = now_ms();
            if (rc != 0) {
                fprintf(stderr, "[PIPE] GPU preprocess failed on pool %u\n", p);
                pipe_abort(ctx, -10);
                return NULL;
            }
            pthread_mutex_lock(&ctx->stat_mu);
            ctx->gpu_pre_ms += (t1 - t0);
            ctx->total_handoffs++;
            pthread_mutex_unlock(&ctx->stat_mu);

            pq_push(&ctx->q_npu, p);
            pre_dispatched++;
            if (pre_dispatched == ctx->total_batches) {
                pq_close(&ctx->q_npu);
            }
        } else if (op == GPU_OP_POST) {
            double t0 = now_ms();
            int rc = zp_gpu_postprocess_pool(ctx->gpu, p, batch,
                                             ZP_WORD_OFF_C, ZP_WORD_OFF_D, ZP_WORD_OFF_E,
                                             ZP_DB_MIN, ZP_DB_MAX, 520208.0f);
            double t1 = now_ms();
            if (rc != 0) {
                fprintf(stderr, "[PIPE] GPU postprocess failed on pool %u\n", p);
                pipe_abort(ctx, -11);
                return NULL;
            }
            pthread_mutex_lock(&ctx->stat_mu);
            ctx->gpu_post_ms += (t1 - t0);
            ctx->total_handoffs++;
            pthread_mutex_unlock(&ctx->stat_mu);

            pq_push(&ctx->q_analyze, p);
        }
    }

    pq_close(&ctx->q_npu);
    pq_close(&ctx->q_analyze);
    return NULL;
}

static void *npu_worker(void *arg) {
    pipe_ctx_t *ctx = (pipe_ctx_t *)arg;

    for (;;) {
        uint32_t p = 0;
        if (!pq_pop(&ctx->q_npu, &p)) {
            break;
        }

        uint32_t batch = ctx->meta[p].batch_frames;
        double t0 = now_ms();
        int rc = zp_npu_fft1024_batch(ctx->npu, &ctx->pools[p], batch,
                                      ZP_OFF_REGION_B, ZP_OFF_REGION_C);
        double t1 = now_ms();
        if (rc != 0) {
            fprintf(stderr, "[PIPE] NPU fft1024_vtcm failed on pool %u\n", p);
            pipe_abort(ctx, -12);
            return NULL;
        }

        pthread_mutex_lock(&ctx->stat_mu);
        ctx->npu_fft_ms += (t1 - t0);
        ctx->total_handoffs++;
        pthread_mutex_unlock(&ctx->stat_mu);

        gq_push_post(&ctx->q_gpu, p);
    }

    gq_mark_post_done(&ctx->q_gpu);
    return NULL;
}

static void analyze_batch_inplace(const float *reg_d, uint32_t batch_idx,
                                  uint32_t f_base, uint32_t batch_frames,
                                  uint32_t total_batches,
                                  frame_summary_t *summaries,
                                  float *batch_first_db, float *batch_last_db) {
    float sorted_db[ZP_NUM_BINS];

    for (uint32_t i = 0; i < batch_frames; i++) {
        const float *frame_db = reg_d + (size_t)i * ZP_NUM_BINS;
        const float *prev_db  = (i > 0) ? (reg_d + (size_t)(i - 1u) * ZP_NUM_BINS) : NULL;

        uint32_t peak_bin = 2;
        float peak_db = -200.0f;
        float flux = 0.0f;

        for (uint32_t b = 0; b < ZP_NUM_BINS; b++) {
            float v = frame_db[b];
            sorted_db[b] = v;
            if (b >= 2 && v > peak_db) {
                peak_db = v;
                peak_bin = b;
            }
            if (b >= 4) {
                float p = prev_db ? prev_db[b] : ZP_DB_MIN;
                float diff = v - p;
                if (diff > 0.0f) flux += diff;
            }
        }

        qsort(sorted_db, ZP_NUM_BINS, sizeof(float), cmp_float);
        float noise_floor = sorted_db[ZP_NUM_BINS / 4]; /* 25th percentile */

        frame_summary_t *fs = &summaries[f_base + i];
        fs->peak_bin    = peak_bin;
        fs->peak_db     = peak_db;
        fs->flux        = flux;
        fs->noise_floor = noise_floor;
    }

    /* Save only the 2 KB boundary frames so cross-batch flux is 100% exact out-of-order */
    if (batch_idx > 0 && batch_first_db) {
        memcpy(batch_first_db + (size_t)batch_idx * ZP_NUM_BINS,
               reg_d, ZP_NUM_BINS * sizeof(float));
    }
    if (batch_idx + 1u < total_batches && batch_last_db) {
        memcpy(batch_last_db + (size_t)batch_idx * ZP_NUM_BINS,
               reg_d + (size_t)(batch_frames - 1u) * ZP_NUM_BINS,
               ZP_NUM_BINS * sizeof(float));
    }
}

static void *analyze_worker(void *arg) {
    pipe_ctx_t *ctx = (pipe_ctx_t *)arg;

    for (;;) {
        uint32_t p = 0;
        if (!pq_pop(&ctx->q_analyze, &p)) {
            break;
        }

        uint32_t batch_idx    = ctx->meta[p].batch_idx;
        uint32_t f_base       = ctx->meta[p].f_base;
        uint32_t batch_frames = ctx->meta[p].batch_frames;

        double t0 = now_ms();
        zp_arena_sync_start(&ctx->pools[p], 0);
        const float    *reg_d = zp_arena_region_d(&ctx->pools[p]);
        const uint32_t *reg_e = zp_arena_region_e(&ctx->pools[p]);

        /* Zero-copy in-place CPU spectral analysis directly on shared Region D */
        analyze_batch_inplace(reg_d, batch_idx, f_base, batch_frames,
                              ctx->total_batches, ctx->summaries,
                              ctx->batch_first_db, ctx->batch_last_db);
        double t1 = now_ms();

        /* Optional offline snapshots for --benchmark verification or PPM export */
        if (ctx->all_db) {
            memcpy(ctx->all_db + (size_t)f_base * ZP_NUM_BINS, reg_d,
                   (size_t)batch_frames * ZP_NUM_BINS * sizeof(float));
        }
        if (ctx->all_rgb) {
            memcpy(ctx->all_rgb + (size_t)f_base * ZP_NUM_BINS, reg_e,
                   (size_t)batch_frames * ZP_NUM_BINS * sizeof(uint32_t));
        }
        zp_arena_sync_end(&ctx->pools[p], 0);

        pthread_mutex_lock(&ctx->stat_mu);
        ctx->analyze_ms += (t1 - t0);
        if (ctx->in_flight > 0) ctx->in_flight--;
        ctx->total_handoffs++;
        pthread_mutex_unlock(&ctx->stat_mu);

        pq_push(&ctx->q_free, p);
    }

    return NULL;
}

static void finalize_onsets_and_csv(frame_summary_t *summaries,
                                    const float *batch_first_db,
                                    const float *batch_last_db,
                                    uint32_t total_frames, uint32_t total_batches,
                                    uint32_t batch_size, uint32_t sample_rate,
                                    FILE *csv, uint32_t *out_transients) {
    /* Fix exact cross-batch boundary flux at the first frame of every batch b > 0 */
    if (batch_first_db && batch_last_db) {
        for (uint32_t b = 1; b < total_batches; b++) {
            uint32_t f_base = b * batch_size;
            if (f_base >= total_frames) break;
            const float *cur  = batch_first_db + (size_t)b * ZP_NUM_BINS;
            const float *prev = batch_last_db  + (size_t)(b - 1u) * ZP_NUM_BINS;
            float flux = 0.0f;
            for (uint32_t k = 4; k < ZP_NUM_BINS; k++) {
                float diff = cur[k] - prev[k];
                if (diff > 0.0f) flux += diff;
            }
            summaries[f_base].flux = flux;
        }
    }

    double flux_sum = 0.0, flux_sq_sum = 0.0;
    uint32_t flux_count = 0;
    double last_onset_sec = -1.0;
    const double hz_per_bin = (double)sample_rate / (double)ZP_FFT_SIZE;
    uint32_t num_transients = 0;

    for (uint32_t frame_idx = 0; frame_idx < total_frames; frame_idx++) {
        const frame_summary_t *fs = &summaries[frame_idx];
        double time_sec = ((double)frame_idx * (double)ZP_HOP_SIZE) / (double)sample_rate;
        double peak_hz  = (double)fs->peak_bin * hz_per_bin;

        int is_transient = 0;
        if (flux_count >= 12) {
            double mean = flux_sum / (double)flux_count;
            double var  = (flux_sq_sum / (double)flux_count) - mean * mean;
            double sd   = sqrt(var > 1.0 ? var : 1.0);
            if (fs->flux > mean + 2.5 * sd && (time_sec - last_onset_sec) > 0.18) {
                is_transient = 1;
                last_onset_sec = time_sec;
                num_transients++;
            }
        }
        if (frame_idx > 0) {
            flux_sum += (double)fs->flux;
            flux_sq_sum += (double)fs->flux * (double)fs->flux;
            flux_count++;
        }

        if (csv && (is_transient || (frame_idx % 20 == 0))) {
            fprintf(csv, "%u,%.3f,%s,%.1f,%.2f,%.1f,%.2f\n",
                    frame_idx, time_sec,
                    is_transient ? "TRANSIENT" : "PEAK_SUMMARY",
                    peak_hz, fs->peak_db, fs->flux, fs->noise_floor);
        }
    }

    *out_transients = num_transients;
}

static int run_pipeline_cpu(const zp_source_t *src, uint32_t batch_size,
                            const char *out_prefix, int save_buffers,
                            run_result_t *res) {
    uint32_t total_frames = (uint32_t)((src->num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1);
    uint32_t total_batches = (total_frames + batch_size - 1u) / batch_size;
    res->total_frames = total_frames;
    res->num_pools = 1u;
    res->batch_size = batch_size;
    res->peak_in_flight = 1u;

    zp_arena_t arena;
    if (zp_arena_init(&arena, 0) != 0) return -1;

    uint32_t *all_rgb = NULL;
    float    *all_db  = NULL;
    frame_summary_t *summaries = (frame_summary_t *)calloc(total_frames, sizeof(frame_summary_t));
    float *batch_first_db = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    float *batch_last_db  = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    if (!summaries || !batch_first_db || !batch_last_db) goto fail;

    if (out_prefix || save_buffers) {
        all_rgb = (uint32_t *)malloc((size_t)total_frames * ZP_NUM_BINS * sizeof(uint32_t));
        if (!all_rgb) goto fail;
    }
    if (save_buffers) {
        all_db = (float *)malloc((size_t)total_frames * ZP_NUM_BINS * sizeof(float));
        if (!all_db) goto fail;
    }

    FILE *csv = NULL;
    char csv_path[512] = {0};
    char ppm_path[512] = {0};
    if (out_prefix) {
        snprintf(csv_path, sizeof(csv_path), "%s_events.csv", out_prefix);
        snprintf(ppm_path, sizeof(ppm_path), "%s.ppm", out_prefix);
        csv = fopen(csv_path, "w");
        if (csv) {
            fprintf(csv, "frame,time_sec,event_type,peak_freq_hz,peak_db,flux,noise_floor_db\n");
        }
    }

    for (uint32_t b = 0; b < total_batches; b++) {
        uint32_t f_base = b * batch_size;
        uint32_t batch = total_frames - f_base;
        if (batch > batch_size) batch = batch_size;

        double t0 = now_ms();
        int16_t *reg_a = zp_arena_region_a(&arena);
        size_t start_sample = (size_t)f_base * ZP_HOP_SIZE;
        size_t num_samples  = (size_t)(batch - 1u) * ZP_HOP_SIZE + ZP_FFT_SIZE;
        fill_region_a(reg_a, src, start_sample, num_samples);
        double t1 = now_ms();
        res->cpu_pack_ms += (t1 - t0);

        zp_ref_preprocess_batch(&arena, batch);
        double t2 = now_ms();
        res->gpu_pre_ms += (t2 - t1);

        zp_ref_fft_batch(&arena, batch, ZP_NPU_FFT_DIV);
        double t3 = now_ms();
        res->npu_fft_ms += (t3 - t2);

        zp_ref_postprocess_batch(&arena, batch, ZP_DB_MIN, ZP_DB_MAX, ZP_DB_SCALE);
        double t4 = now_ms();
        res->gpu_post_ms += (t4 - t3);

        const float    *reg_d = zp_arena_region_d(&arena);
        const uint32_t *reg_e = zp_arena_region_e(&arena);
        analyze_batch_inplace(reg_d, b, f_base, batch, total_batches,
                              summaries, batch_first_db, batch_last_db);
        double t5 = now_ms();
        res->cpu_analyze_ms += (t5 - t4);

        if (all_db) {
            memcpy(all_db + (size_t)f_base * ZP_NUM_BINS, reg_d,
                   (size_t)batch * ZP_NUM_BINS * sizeof(float));
        }
        if (all_rgb) {
            memcpy(all_rgb + (size_t)f_base * ZP_NUM_BINS, reg_e,
                   (size_t)batch * ZP_NUM_BINS * sizeof(uint32_t));
        }
    }

    res->total_ms = res->cpu_pack_ms + res->gpu_pre_ms + res->npu_fft_ms +
                    res->gpu_post_ms + res->cpu_analyze_ms;

    finalize_onsets_and_csv(summaries, batch_first_db, batch_last_db,
                            total_frames, total_batches, batch_size,
                            src->sample_rate, csv, &res->num_transients);

    if (csv) { fclose(csv); csv = NULL; }
    if (out_prefix && all_rgb) {
        if (write_ppm(ppm_path, all_rgb, total_frames) == 0) {
            printf("[OUT] Wrote spectrogram: %s (%ux%u P6 PPM)\n", ppm_path, total_frames, ZP_NUM_BINS);
            printf("[OUT] Wrote events CSV : %s (%u transients detected)\n", csv_path, res->num_transients);
        }
    }

    if (save_buffers) {
        res->all_power_db = all_db;
        res->all_rgb = all_rgb;
    } else {
        free(all_rgb);
        free(all_db);
    }

    free(summaries);
    free(batch_first_db);
    free(batch_last_db);
    zp_arena_destroy(&arena);
    return 0;

fail:
    free(all_rgb);
    free(all_db);
    free(summaries);
    free(batch_first_db);
    free(batch_last_db);
    zp_arena_destroy(&arena);
    return -1;
}

static int run_pipeline(const zp_source_t *src, int cpu_only,
                        uint32_t num_pools, uint32_t batch_size,
                        const char *out_prefix, int save_buffers,
                        run_result_t *res) {
    memset(res, 0, sizeof(*res));
    if (!src || src->num_samples < ZP_FFT_SIZE) {
        fprintf(stderr, "[PIPE] Audio too short (need at least %u samples)\n", ZP_FFT_SIZE);
        return -1;
    }
    if (batch_size == 0) batch_size = ZP_BATCH_MAX;
    if (batch_size > ZP_BATCH_MAX) batch_size = ZP_BATCH_MAX;
    if (num_pools == 0) num_pools = ZP_DEFAULT_POOLS;
    if (num_pools > ZP_MAX_POOLS) num_pools = ZP_MAX_POOLS;

    if (cpu_only) {
        return run_pipeline_cpu(src, batch_size, out_prefix, save_buffers, res);
    }

    uint32_t total_frames  = (uint32_t)((src->num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1);
    uint32_t total_batches = (total_frames + batch_size - 1u) / batch_size;
    res->total_frames = total_frames;
    res->num_pools    = num_pools;
    res->batch_size   = batch_size;

    zp_arena_t pools[ZP_MAX_POOLS];
    memset(pools, 0, sizeof(pools));
    uint32_t pools_inited = 0;

    zp_gpu_t gpu;
    zp_npu_t npu;
    memset(&gpu, 0, sizeof(gpu));
    memset(&npu, 0, sizeof(npu));

    uint32_t *all_rgb = NULL;
    float    *all_db  = NULL;
    frame_summary_t *summaries = NULL;
    float *batch_first_db = NULL;
    float *batch_last_db  = NULL;
    FILE *csv = NULL;
    char csv_path[512] = {0};
    char ppm_path[512] = {0};

    for (uint32_t p = 0; p < num_pools; p++) {
        if (zp_arena_init(&pools[p], 1) != 0) {
            fprintf(stderr, "[PIPE] Failed to allocate dma_heap pool %u/%u\n", p, num_pools);
            goto fail;
        }
        pools_inited++;
        /* Pre-zero Region B once per pool at startup */
        zp_arena_sync_start(&pools[p], 1);
        memset(zp_arena_region_b_u8(&pools[p]), 0, ZP_NPU_SRC_BYTES);
        zp_arena_sync_end(&pools[p], 1);
    }

    {
        char shader_dir[512];
        resolve_shader_dir(shader_dir, sizeof(shader_dir));
        if (zp_gpu_init_pools(&gpu, pools, num_pools, shader_dir) != 0) {
            goto fail;
        }
        if (zp_npu_init_pools(&npu, pools, num_pools) != 0) {
            goto fail;
        }
    }

    printf("[ZEROPOOL] %u x 16 MB dma_heap pools (batch=%u) | GPU: %s | NPU: Hexagon V73 cDSP (Signed PD)\n",
           num_pools, batch_size, gpu.device_name);

    summaries      = (frame_summary_t *)calloc(total_frames, sizeof(frame_summary_t));
    batch_first_db = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    batch_last_db  = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    if (!summaries || !batch_first_db || !batch_last_db) goto fail;

    if (out_prefix || save_buffers) {
        all_rgb = (uint32_t *)malloc((size_t)total_frames * ZP_NUM_BINS * sizeof(uint32_t));
        if (!all_rgb) goto fail;
    }
    if (save_buffers) {
        all_db = (float *)malloc((size_t)total_frames * ZP_NUM_BINS * sizeof(float));
        if (!all_db) goto fail;
    }

    if (out_prefix) {
        snprintf(csv_path, sizeof(csv_path), "%s_events.csv", out_prefix);
        snprintf(ppm_path, sizeof(ppm_path), "%s.ppm", out_prefix);
        csv = fopen(csv_path, "w");
        if (csv) {
            fprintf(csv, "frame,time_sec,event_type,peak_freq_hz,peak_db,flux,noise_floor_db\n");
        }
    }

    pipe_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src            = src;
    ctx.pools          = pools;
    ctx.num_pools      = num_pools;
    ctx.batch_size     = batch_size;
    ctx.total_frames   = total_frames;
    ctx.total_batches  = total_batches;
    ctx.gpu            = &gpu;
    ctx.npu            = &npu;
    ctx.summaries      = summaries;
    ctx.batch_first_db = batch_first_db;
    ctx.batch_last_db  = batch_last_db;
    ctx.all_db         = all_db;
    ctx.all_rgb        = all_rgb;

    pq_init(&ctx.q_free);
    gq_init(&ctx.q_gpu);
    pq_init(&ctx.q_npu);
    pq_init(&ctx.q_analyze);
    pthread_mutex_init(&ctx.stat_mu, NULL);

    for (uint32_t p = 0; p < num_pools; p++) {
        pq_push(&ctx.q_free, p);
    }

    double t_wall_start = now_ms();

    pthread_t th_fill, th_gpu, th_npu;
    pthread_t th_analyze[ZP_ANALYZE_THREADS];

    pthread_create(&th_fill, NULL, fill_worker, &ctx);
    pthread_create(&th_gpu,  NULL, gpu_worker,  &ctx);
    pthread_create(&th_npu,  NULL, npu_worker,  &ctx);
    for (uint32_t w = 0; w < ZP_ANALYZE_THREADS; w++) {
        pthread_create(&th_analyze[w], NULL, analyze_worker, &ctx);
    }

    pthread_join(th_fill, NULL);
    pthread_join(th_gpu,  NULL);
    pthread_join(th_npu,  NULL);
    for (uint32_t w = 0; w < ZP_ANALYZE_THREADS; w++) {
        pthread_join(th_analyze[w], NULL);
    }

    double t_wall_end = now_ms();
    int pipe_err = ctx.error;

    res->total_ms       = t_wall_end - t_wall_start;
    res->cpu_pack_ms    = ctx.fill_ms;
    res->gpu_pre_ms     = ctx.gpu_pre_ms;
    res->npu_fft_ms     = ctx.npu_fft_ms;
    res->gpu_post_ms    = ctx.gpu_post_ms;
    res->cpu_analyze_ms = ctx.analyze_ms;
    res->peak_in_flight = ctx.peak_in_flight;
    res->total_handoffs = ctx.total_handoffs;

    pthread_mutex_destroy(&ctx.stat_mu);
    pq_destroy(&ctx.q_free);
    gq_destroy(&ctx.q_gpu);
    pq_destroy(&ctx.q_npu);
    pq_destroy(&ctx.q_analyze);

    if (pipe_err != 0) {
        goto fail;
    }

    finalize_onsets_and_csv(summaries, batch_first_db, batch_last_db,
                            total_frames, total_batches, batch_size,
                            src->sample_rate, csv, &res->num_transients);

    if (csv) { fclose(csv); csv = NULL; }
    if (out_prefix && all_rgb) {
        if (write_ppm(ppm_path, all_rgb, total_frames) == 0) {
            printf("[OUT] Wrote spectrogram: %s (%ux%u P6 PPM)\n", ppm_path, total_frames, ZP_NUM_BINS);
            printf("[OUT] Wrote events CSV : %s (%u transients detected)\n", csv_path, res->num_transients);
        }
    }

    if (save_buffers) {
        res->all_power_db = all_db;
        res->all_rgb = all_rgb;
    } else {
        free(all_rgb);
        free(all_db);
    }

    free(summaries);
    free(batch_first_db);
    free(batch_last_db);
    zp_npu_destroy_pools(&npu, pools, num_pools);
    zp_gpu_destroy(&gpu);
    for (uint32_t p = 0; p < pools_inited; p++) {
        zp_arena_destroy(&pools[p]);
    }
    return 0;

fail:
    if (csv) fclose(csv);
    free(all_rgb);
    free(all_db);
    free(summaries);
    free(batch_first_db);
    free(batch_last_db);
    zp_npu_destroy_pools(&npu, pools, pools_inited);
    zp_gpu_destroy(&gpu);
    for (uint32_t p = 0; p < pools_inited; p++) {
        zp_arena_destroy(&pools[p]);
    }
    return -1;
}

static int run_calibrate(void) {
    printf("=== ZeroPool Phase 3: NPU benchmark_fft1024 Calibration ===\n");
    zp_arena_t arena;
    zp_npu_t npu;
    if (zp_arena_init(&arena, 1) != 0) return 1;
    if (zp_npu_init(&npu, &arena) != 0) {
        zp_arena_destroy(&arena);
        return 1;
    }

    const double freqs[3] = { 440.0, 1000.0, 4000.0 };
    const double sr = 44100.0;
    const double amp = 120.0;

    zp_arena_sync_start(&arena, 1);
    memset(zp_arena_region_b_u8(&arena), 0, ZP_NPU_SRC_BYTES);
    zp_arena_sync_end(&arena, 1);

    int all_ok = 1;
    for (int t = 0; t < 3; t++) {
        double f_hz = freqs[t];
        uint32_t expected_bin = (uint32_t)lrint(f_hz * (double)ZP_FFT_SIZE / sr);

        /* Prepare Hann-windowed offset-binary uint8 sine wave in Row 0 of Region B */
        zp_arena_sync_start(&arena, 1);
        uint8_t *reg_b = zp_arena_region_b_u8(&arena);
        int32_t *reg_c = zp_arena_region_c(&arena);
        float ref_re[ZP_FFT_SIZE], ref_im[ZP_FFT_SIZE];

        for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
            double hann = 0.5 * (1.0 - cos(2.0 * M_PI * (double)i / 1023.0));
            double val  = 128.0 + amp * hann * sin(2.0 * M_PI * f_hz * (double)i / sr);
            if (val < 0.0) val = 0.0;
            if (val > 255.0) val = 255.0;
            uint8_t q = (uint8_t)lrint(val);
            reg_b[i]  = q;
            ref_re[i] = (float)q;
            ref_im[i] = 0.0f;
        }
        zp_arena_sync_end(&arena, 1);

        int rc = zp_npu_fft1024_batch(&npu, &arena, 1, ZP_OFF_REGION_B, ZP_OFF_REGION_C);
        if (rc != 0) {
            fprintf(stderr, "[CAL] NPU invoke failed: 0x%x\n", (unsigned)rc);
            all_ok = 0;
            break;
        }

        zp_ref_fft1024(ref_re, ref_im);

        zp_arena_sync_start(&arena, 0);
        uint32_t npu_peak_bin = 0, cpu_peak_bin = 0;
        double npu_peak_mag = -1.0, cpu_peak_mag = -1.0;
        int32_t peak_re = 0, peak_im = 0;

        /* Row 0 of Region C holds 1024 complex (int32 re, int32 im) pairs */
        for (uint32_t b = 1; b < ZP_NUM_BINS; b++) {
            int32_t nr = reg_c[b];
            int32_t ni = reg_c[ZP_FFT_SIZE + b];
            double nmag = hypot((double)nr, (double)ni);
            if (nmag > npu_peak_mag) {
                npu_peak_mag = nmag;
                npu_peak_bin = b;
                peak_re = nr;
                peak_im = ni;
            }
            double cmag = hypot((double)ref_re[b], (double)ref_im[b]);
            if (cmag > cpu_peak_mag) {
                cpu_peak_mag = cmag;
                cpu_peak_bin = b;
            }
        }
        zp_arena_sync_end(&arena, 0);

        double ratio = (npu_peak_mag > 0.0) ? (cpu_peak_mag / npu_peak_mag) : 0.0;
        printf("  Tone %6.1f Hz | expected bin=%3u | CPU peak=%3u (mag=%9.1f) | NPU peak=%3u (mag=%9.1f, re=%d, im=%d) | CPU/NPU ratio=%.4f | %s\n",
               f_hz, expected_bin,
               cpu_peak_bin, cpu_peak_mag,
               npu_peak_bin, npu_peak_mag, (int)peak_re, (int)peak_im,
               ratio,
               (npu_peak_bin == cpu_peak_bin) ? "MATCH" : "MISMATCH");
        if (npu_peak_bin != cpu_peak_bin) all_ok = 0;
    }

    printf("  NPU last_stats = [%u, %u, %u, %u]\n",
           npu.last_stats[0], npu.last_stats[1], npu.last_stats[2], npu.last_stats[3]);

    zp_npu_destroy(&npu, &arena);
    zp_arena_destroy(&arena);
    return all_ok ? 0 : 1;
}

static void print_timing(const char *label, const run_result_t *r) {
    double fps = (r->total_ms > 0.0) ? ((double)r->total_frames * 1000.0 / r->total_ms) : 0.0;
    double sum_stages = r->cpu_pack_ms + r->gpu_pre_ms + r->npu_fft_ms +
                        r->gpu_post_ms + r->cpu_analyze_ms;
    double overlap = (r->total_ms > 0.0) ? (sum_stages / r->total_ms) : 1.0;

    printf("[%s] %u frames in %.2f ms (%.1f frames/sec) | pools=%u batch=%u peak_in_flight=%u handoffs=%u overlap=%.2fx\n",
           label, r->total_frames, r->total_ms, fps,
           r->num_pools, r->batch_size, r->peak_in_flight, r->total_handoffs, overlap);
    printf("           stages (sum=%.2f ms): fill=%.2f pre=%.2f fft=%.2f post=%.2f analyze=%.2f ms\n",
           sum_stages, r->cpu_pack_ms, r->gpu_pre_ms, r->npu_fft_ms,
           r->gpu_post_ms, r->cpu_analyze_ms);
}

static void usage(const char *prog) {
    printf("Usage: %s [input.wav | --synth [seconds]] [options]\n"
           "  --synth [sec]   Synthesize audio directly into pools (default 5.0 s at 44.1 kHz)\n"
           "  --pools N       Number of persistent 16 MB dma_heap pools (default %u, 1..%u)\n"
           "  --batch N       Frames per pool batch (default %u, 1..%u)\n"
           "  -o <prefix>     Output prefix for <prefix>.ppm and <prefix>_events.csv\n"
           "  --cpu-only      Run full STFT pipeline on CPU (no dma_heap/GPU/NPU)\n"
           "  --benchmark     Run both ZeroPool (GPU+NPU) and CPU-only and compare\n"
           "  --calibrate     Calibrate NPU benchmark_fft1024 on 440/1000/4000 Hz tones\n",
           prog, ZP_DEFAULT_POOLS, ZP_MAX_POOLS, ZP_BATCH_MAX, ZP_BATCH_MAX);
}

int main(int argc, char **argv) {
    const char *wav_path = NULL;
    const char *out_prefix = "zeropool_out";
    double synth_sec = 5.0;
    uint32_t num_pools = ZP_DEFAULT_POOLS;
    uint32_t batch_size = ZP_BATCH_MAX;
    int cpu_only = 0;
    int benchmark = 0;
    int calibrate = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = 1;
        } else if (strcmp(argv[i], "--benchmark") == 0) {
            benchmark = 1;
        } else if (strcmp(argv[i], "--calibrate") == 0) {
            calibrate = 1;
        } else if (strcmp(argv[i], "--pools") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_MAX_POOLS) v = (int)ZP_MAX_POOLS;
            num_pools = (uint32_t)v;
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_BATCH_MAX) v = (int)ZP_BATCH_MAX;
            batch_size = (uint32_t)v;
        } else if (strcmp(argv[i], "--synth") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                synth_sec = atof(argv[++i]);
                if (synth_sec <= 0.1) synth_sec = 5.0;
            }
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_prefix = argv[++i];
        } else if (argv[i][0] != '-') {
            wav_path = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (calibrate) {
        return run_calibrate();
    }

    zp_audio_t wav_audio;
    memset(&wav_audio, 0, sizeof(wav_audio));
    zp_source_t src;
    memset(&src, 0, sizeof(src));

    if (wav_path) {
        if (zp_wav_load(wav_path, &wav_audio) != 0) return 1;
        src.wav_samples  = wav_audio.samples;
        src.num_samples  = wav_audio.num_samples;
        src.sample_rate  = wav_audio.sample_rate;
        src.duration_sec = (double)wav_audio.num_samples / (double)wav_audio.sample_rate;
        printf("[INPUT] Loaded WAV %s: %zu samples @ %u Hz (%.2f s)\n",
               wav_path, src.num_samples, src.sample_rate, src.duration_sec);
    } else {
        src.wav_samples  = NULL;
        src.sample_rate  = 44100u;
        src.duration_sec = synth_sec;
        src.num_samples  = (size_t)(synth_sec * (double)src.sample_rate);
        printf("[INPUT] Zero-copy direct synth %.2f s @ %u Hz (%zu samples: 440/880/1000 Hz + 0.5-8 kHz chirp + transients)\n",
               src.duration_sec, src.sample_rate, src.num_samples);
    }

    if (benchmark) {
        run_result_t r_zp, r_cpu;
        printf("\n=== Benchmark: ZeroPool (%u pools, batch=%u: CPU + Adreno GPU + Hexagon NPU) vs CPU-only ===\n",
               num_pools, batch_size);
        if (run_pipeline(&src, 0, num_pools, batch_size, out_prefix, 1, &r_zp) != 0) {
            fprintf(stderr, "[BENCH] ZeroPool hardware run failed\n");
            zp_wav_free(&wav_audio);
            return 1;
        }
        if (run_pipeline(&src, 1, 1u, batch_size, NULL, 1, &r_cpu) != 0) {
            fprintf(stderr, "[BENCH] CPU-only run failed\n");
            free(r_zp.all_power_db);
            free(r_zp.all_rgb);
            zp_wav_free(&wav_audio);
            return 1;
        }

        print_timing("ZEROPOOL", &r_zp);
        print_timing("CPU-ONLY", &r_cpu);
        double speedup = (r_zp.total_ms > 0.0) ? (r_cpu.total_ms / r_zp.total_ms) : 0.0;
        printf("[COMPARE] End-to-end wall-clock speedup (CPU / ZeroPool): %.2fx\n", speedup);

        /* Compare peak-bin agreement and spectral dB error */
        uint32_t peak_matches = 0;
        double sum_abs_db = 0.0;
        double max_abs_db = 0.0;
        uint64_t active_bins = 0;

        for (uint32_t f = 0; f < r_zp.total_frames; f++) {
            const float *zp_f  = r_zp.all_power_db  + (size_t)f * ZP_NUM_BINS;
            const float *cpu_f = r_cpu.all_power_db + (size_t)f * ZP_NUM_BINS;

            uint32_t zp_pk = 2, cpu_pk = 2;
            float zp_mx = -200.0f, cpu_mx = -200.0f;
            for (uint32_t b = 2; b < ZP_NUM_BINS; b++) {
                if (zp_f[b]  > zp_mx)  { zp_mx  = zp_f[b];  zp_pk  = b; }
                if (cpu_f[b] > cpu_mx) { cpu_mx = cpu_f[b]; cpu_pk = b; }
                if (cpu_f[b] > -50.0f) {
                    double d = fabs((double)zp_f[b] - (double)cpu_f[b]);
                    sum_abs_db += d;
                    if (d > max_abs_db) max_abs_db = d;
                    active_bins++;
                }
            }
            if (abs((int)zp_pk - (int)cpu_pk) <= 1) peak_matches++;
        }

        printf("[VERIFY] Peak-bin agreement (+/-1 bin): %u/%u (%.1f%%) | Active-bin mean |dB delta|=%.2f dB, max=%.2f dB\n",
               peak_matches, r_zp.total_frames,
               100.0 * (double)peak_matches / (double)r_zp.total_frames,
               active_bins ? (sum_abs_db / (double)active_bins) : 0.0,
               max_abs_db);

        free(r_zp.all_power_db);
        free(r_zp.all_rgb);
        free(r_cpu.all_power_db);
        free(r_cpu.all_rgb);
    } else {
        run_result_t r;
        if (run_pipeline(&src, cpu_only, num_pools, batch_size, out_prefix, 0, &r) != 0) {
            zp_wav_free(&wav_audio);
            return 1;
        }
        print_timing(cpu_only ? "CPU-ONLY" : "ZEROPOOL", &r);
    }

    zp_wav_free(&wav_audio);
    return 0;
}
