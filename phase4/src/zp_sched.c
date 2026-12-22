#define _GNU_SOURCE
#include "zp_sched.h"
#include "zp_wav.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double sched_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile_sorted(const double *sorted, uint32_t n, double pct) {
    if (!sorted || n == 0) return 0.0;
    if (n == 1) return sorted[0];
    double rank = ceil((pct / 100.0) * (double)n);
    uint32_t idx = (rank >= 1.0) ? (uint32_t)(rank - 1.0) : 0u;
    if (idx >= n) idx = n - 1u;
    return sorted[idx];
}

uint32_t zp_sched_clamp_pow2(uint32_t val, uint32_t lo, uint32_t hi) {
    if (val <= lo) return lo;
    if (val >= hi) return hi;
    uint32_t p = lo;
    while ((p << 1u) <= hi && (p << 1u) <= val) {
        p <<= 1u;
    }
    return p;
}

void zp_sched_config_defaults(zp_sched_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_pools         = ZP_DEFAULT_POOLS;
    cfg->batch_size        = ZP_BATCH_MAX;
    cfg->batch_explicit    = 0;
    cfg->max_npu_lanes     = ZP_MAX_NPU_LANES; /* 4 */
    cfg->max_gpu_lanes     = 2u;               /* 2 */
    cfg->analyze_threads   = ZP_ANALYZE_THREADS;
    cfg->no_spillover      = 0;
    cfg->auto_batch        = 0;
    cfg->min_batch         = 64u;
    cfg->max_batch         = ZP_BATCH_MAX;
    cfg->target_latency_ms = 12.0;
}

void zp_fill_region_a(int16_t *reg_a, const zp_source_t *src,
                      size_t start_sample, size_t num_samples) {
    if (src->wav_samples) {
        memcpy(reg_a, src->wav_samples + start_sample, num_samples * sizeof(int16_t));
    } else {
        zp_wav_synth_chunk(reg_a, start_sample, num_samples,
                           src->duration_sec, src->sample_rate);
    }
}

void zp_analyze_batch_inplace(const float *reg_d, uint32_t job_idx,
                              uint32_t f_base, uint32_t batch_frames,
                              zp_frame_summary_t *summaries,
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

        qsort(sorted_db, ZP_NUM_BINS, sizeof(float), cmp_float_asc);
        float noise_floor = sorted_db[ZP_NUM_BINS / 4];

        zp_frame_summary_t *fs = &summaries[f_base + i];
        fs->peak_bin    = peak_bin;
        fs->peak_db     = peak_db;
        fs->flux        = flux;
        fs->noise_floor = noise_floor;
    }

    /* Save 2 KB boundary frames indexed by job_idx for exact out-of-order cross-batch flux */
    if (job_idx > 0 && batch_first_db) {
        memcpy(batch_first_db + (size_t)job_idx * ZP_NUM_BINS,
               reg_d, ZP_NUM_BINS * sizeof(float));
    }
    if (batch_last_db && batch_frames > 0) {
        memcpy(batch_last_db + (size_t)job_idx * ZP_NUM_BINS,
               reg_d + (size_t)(batch_frames - 1u) * ZP_NUM_BINS,
               ZP_NUM_BINS * sizeof(float));
    }
}

void zp_finalize_onsets_and_csv(zp_frame_summary_t *summaries,
                                const float *batch_first_db,
                                const float *batch_last_db,
                                const uint32_t *job_f_base,
                                uint32_t total_frames, uint32_t total_jobs,
                                uint32_t sample_rate,
                                FILE *csv, uint32_t *out_transients) {
    /* Exact cross-batch boundary flux using per-job f_base (works for variable --auto-batch) */
    if (batch_first_db && batch_last_db && job_f_base) {
        for (uint32_t j = 1; j < total_jobs; j++) {
            uint32_t f_base = job_f_base[j];
            if (f_base >= total_frames) break;
            const float *cur  = batch_first_db + (size_t)j * ZP_NUM_BINS;
            const float *prev = batch_last_db  + (size_t)(j - 1u) * ZP_NUM_BINS;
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
        const zp_frame_summary_t *fs = &summaries[frame_idx];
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

    if (out_transients) {
        *out_transients = num_transients;
    }
}

/* =========================================================================
 * Self-balancing work-stealing scheduler internals
 * ========================================================================= */

typedef struct {
    uint32_t ring[ZP_MAX_POOLS];
    uint32_t head;
    uint32_t tail;
    uint32_t count;
} zp_ring_t;

static inline void ring_push(zp_ring_t *r, uint32_t val) {
    r->ring[r->tail] = val;
    r->tail = (r->tail + 1u) % ZP_MAX_POOLS;
    r->count++;
}

static inline uint32_t ring_pop(zp_ring_t *r) {
    uint32_t val = r->ring[r->head];
    r->head = (r->head + 1u) % ZP_MAX_POOLS;
    r->count--;
    return val;
}

typedef struct {
    uint32_t job_idx;
    uint32_t f_base;
    uint32_t batch_frames;
    double   t_fill_start;
} zp_pool_job_t;

typedef enum {
    GPU_TASK_NONE      = 0,
    GPU_TASK_POST      = 1,
    GPU_TASK_PRE       = 2,
    GPU_TASK_SPILL_FFT = 3
} gpu_task_t;

typedef struct {
    const zp_source_t  *src;
    zp_arena_t         *pools;
    zp_gpu_t           *gpu;
    zp_npu_t           *npu_lanes;
    zp_sched_config_t   cfg;
    uint32_t            total_frames;
    uint32_t            max_jobs;

    _Atomic uint32_t    pool_state[ZP_MAX_POOLS];
    zp_pool_job_t       pool_job[ZP_MAX_POOLS];
    uint32_t            pool_dirty_rows[ZP_MAX_POOLS];

    zp_frame_summary_t *summaries;
    float              *batch_first_db;
    float              *batch_last_db;
    uint32_t           *job_f_base;
    double             *job_lat_ms;
    float              *all_db;
    uint32_t           *all_rgb;

    /* Central scheduler lock + per-role condition variables (zero lock-order deadlocks) */
    pthread_mutex_t     mu;
    pthread_cond_t      cv_free;
    pthread_cond_t      cv_gpu;
    pthread_cond_t      cv_npu;
    pthread_cond_t      cv_analyze;

    zp_ring_t           q_free;
    zp_ring_t           q_gpu_pre;
    zp_ring_t           q_fft;
    zp_ring_t           q_gpu_post;
    zp_ring_t           q_analyze;

    /* Dynamic lane scaling & lifecycle counters */
    uint32_t            active_npu_lanes;
    uint32_t            peak_npu_lanes;
    uint32_t            active_gpu_lanes;
    uint32_t            peak_gpu_lanes;

    int                 fill_done;
    uint32_t            jobs_dispatched;
    uint32_t            jobs_pre_done;
    uint32_t            jobs_to_analyze;
    uint32_t            jobs_analyzed;

    int                 aborted;
    int                 error;

    /* Telemetry */
    double              fill_ms;
    double              gpu_pre_ms;
    double              npu_fft_ms;
    double              gpu_fft_ms;
    double              gpu_post_ms;
    double              analyze_ms;
    uint32_t            npu_batches;
    uint32_t            gpu_steals;
    uint32_t            in_flight;
    uint32_t            peak_in_flight;
    uint32_t            total_handoffs;
    uint32_t            batch_min_used;
    uint32_t            batch_max_used;
} zp_sched_t;

typedef struct {
    zp_sched_t *sched;
    uint32_t    lane_idx;
} zp_lane_arg_t;

static void sched_abort_locked(zp_sched_t *s, int err) {
    if (s->error == 0) s->error = err;
    s->aborted = 1;
    pthread_cond_broadcast(&s->cv_free);
    pthread_cond_broadcast(&s->cv_gpu);
    pthread_cond_broadcast(&s->cv_npu);
    pthread_cond_broadcast(&s->cv_analyze);
}

static void sched_abort(zp_sched_t *s, int err) {
    pthread_mutex_lock(&s->mu);
    sched_abort_locked(s, err);
    pthread_mutex_unlock(&s->mu);
}

/* Strict atomic ownership transition: aborts pipeline immediately if violated */
static int pool_transition(zp_sched_t *s, uint32_t p,
                           zp_pool_state_t expected, zp_pool_state_t next) {
    uint32_t exp = (uint32_t)expected;
    if (!atomic_compare_exchange_strong_explicit(
            &s->pool_state[p], &exp, (uint32_t)next,
            memory_order_acq_rel, memory_order_acquire)) {
        fprintf(stderr, "[SCHED] Ownership violation on pool %u: expected=%u actual=%u next=%u\n",
                p, (unsigned)expected, (unsigned)exp, (unsigned)next);
        sched_abort(s, -99);
        return -1;
    }
    return 0;
}

static int pool_transition_analyze(zp_sched_t *s, uint32_t p) {
    uint32_t exp = (uint32_t)ZP_POOL_GPU_POST;
    if (atomic_compare_exchange_strong_explicit(
            &s->pool_state[p], &exp, (uint32_t)ZP_POOL_ANALYZE,
            memory_order_acq_rel, memory_order_acquire)) {
        return 0;
    }
    exp = (uint32_t)ZP_POOL_FFT_GPU;
    if (atomic_compare_exchange_strong_explicit(
            &s->pool_state[p], &exp, (uint32_t)ZP_POOL_ANALYZE,
            memory_order_acq_rel, memory_order_acquire)) {
        return 0;
    }
    fprintf(stderr, "[SCHED] Ownership violation entering ANALYZE on pool %u: actual=%u\n",
            p, (unsigned)exp);
    sched_abort(s, -98);
    return -1;
}

/* Must be called with s->mu held */
static void maybe_wake_npu_locked(zp_sched_t *s) {
    if (s->q_fft.count >= 2u && s->active_npu_lanes < s->cfg.max_npu_lanes) {
        s->active_npu_lanes++;
        if (s->active_npu_lanes > s->peak_npu_lanes) {
            s->peak_npu_lanes = s->active_npu_lanes;
        }
        pthread_cond_broadcast(&s->cv_npu);
    }
}

/* Must be called with s->mu held */
static void maybe_wake_gpu_locked(zp_sched_t *s) {
    uint32_t gpu_depth = s->q_gpu_pre.count + s->q_gpu_post.count +
                         (s->cfg.no_spillover ? 0u : s->q_fft.count);
    if (gpu_depth >= 2u && s->active_gpu_lanes < s->cfg.max_gpu_lanes) {
        s->active_gpu_lanes++;
        if (s->active_gpu_lanes > s->peak_gpu_lanes) {
            s->peak_gpu_lanes = s->active_gpu_lanes;
        }
        pthread_cond_broadcast(&s->cv_gpu);
    }
}

static void *sched_fill_worker(void *arg) {
    zp_sched_t *s = (zp_sched_t *)arg;

    uint32_t cur_batch = s->cfg.batch_size;
    if (s->cfg.auto_batch) {
        uint32_t start_b = s->cfg.batch_explicit ? s->cfg.batch_size : 256u;
        cur_batch = zp_sched_clamp_pow2(start_b, s->cfg.min_batch, s->cfg.max_batch);
    }

    uint32_t f_base  = 0;
    uint32_t job_idx = 0;

    while (f_base < s->total_frames) {
        uint32_t p = 0;
        uint32_t chosen_batch = cur_batch;

        pthread_mutex_lock(&s->mu);
        while (s->q_free.count == 0 && !s->aborted) {
            pthread_cond_wait(&s->cv_free, &s->mu);
        }
        if (s->aborted) {
            pthread_mutex_unlock(&s->mu);
            return NULL;
        }

        /* Adaptive --auto-batch controller evaluated on each pool dispatch */
        if (s->cfg.auto_batch && job_idx > 0) {
            if (s->q_fft.count <= 1u && cur_batch > s->cfg.min_batch) {
                cur_batch >>= 1u;
                if (cur_batch < s->cfg.min_batch) cur_batch = s->cfg.min_batch;
            } else if (s->q_fft.count >= 3u &&
                       s->active_npu_lanes >= s->cfg.max_npu_lanes &&
                       s->active_gpu_lanes >= s->cfg.max_gpu_lanes &&
                       cur_batch < s->cfg.max_batch) {
                cur_batch <<= 1u;
                if (cur_batch > s->cfg.max_batch) cur_batch = s->cfg.max_batch;
            }
            chosen_batch = cur_batch;
        }

        p = ring_pop(&s->q_free);
        s->in_flight++;
        if (s->in_flight > s->peak_in_flight) {
            s->peak_in_flight = s->in_flight;
        }
        pthread_mutex_unlock(&s->mu);

        if (pool_transition(s, p, ZP_POOL_FREE, ZP_POOL_FILL) != 0) {
            return NULL;
        }

        uint32_t remaining = s->total_frames - f_base;
        uint32_t batch = (remaining < chosen_batch) ? remaining : chosen_batch;

        double t0 = sched_now_ms();
        s->pool_job[p].job_idx      = job_idx;
        s->pool_job[p].f_base       = f_base;
        s->pool_job[p].batch_frames = batch;
        s->pool_job[p].t_fill_start = t0;
        s->job_f_base[job_idx]      = f_base;

        zp_arena_sync_start(&s->pools[p], 1);
        int16_t *reg_a = zp_arena_region_a(&s->pools[p]);
        size_t start_sample = (size_t)f_base * ZP_HOP_SIZE;
        size_t num_samples  = (size_t)(batch - 1u) * ZP_HOP_SIZE + ZP_FFT_SIZE;
        zp_fill_region_a(reg_a, s->src, start_sample, num_samples);

        /* Keep trailing Region B rows zeroed whenever batch shrinks below previous use */
        if (batch < s->pool_dirty_rows[p]) {
            uint8_t *reg_b = zp_arena_region_b_u8(&s->pools[p]);
            memset(reg_b + (size_t)batch * ZP_FFT_SIZE, 0,
                   (size_t)(s->pool_dirty_rows[p] - batch) * ZP_FFT_SIZE);
        }
        s->pool_dirty_rows[p] = batch;
        zp_arena_sync_end(&s->pools[p], 1);
        double t1 = sched_now_ms();

        /* Track scheduled batch range (excluding partial final tail unless only 1 job) */
        uint32_t tracked = (remaining >= chosen_batch || job_idx == 0) ? batch : chosen_batch;

        pthread_mutex_lock(&s->mu);
        s->fill_ms += (t1 - t0);
        s->total_handoffs++;
        s->jobs_dispatched++;
        if (s->batch_min_used == 0 || tracked < s->batch_min_used) s->batch_min_used = tracked;
        if (tracked > s->batch_max_used) s->batch_max_used = tracked;

        ring_push(&s->q_gpu_pre, p);
        maybe_wake_gpu_locked(s);
        pthread_cond_broadcast(&s->cv_gpu);
        pthread_mutex_unlock(&s->mu);

        f_base += batch;
        job_idx++;
    }

    pthread_mutex_lock(&s->mu);
    s->fill_done = 1;
    pthread_cond_broadcast(&s->cv_gpu);
    pthread_cond_broadcast(&s->cv_npu);
    pthread_cond_broadcast(&s->cv_analyze);
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

static void *sched_npu_worker(void *arg) {
    zp_lane_arg_t *la = (zp_lane_arg_t *)arg;
    zp_sched_t *s = la->sched;
    uint32_t lane_idx = la->lane_idx;

    for (;;) {
        uint32_t p = 0;
        pthread_mutex_lock(&s->mu);
        for (;;) {
            if (s->aborted) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            if (lane_idx < s->active_npu_lanes && s->q_fft.count > 0) {
                p = ring_pop(&s->q_fft);
                if (s->fill_done && s->jobs_pre_done == s->jobs_dispatched && s->q_fft.count == 0) {
                    pthread_cond_broadcast(&s->cv_npu);
                }
                break;
            }
            if (s->fill_done && s->jobs_pre_done == s->jobs_dispatched && s->q_fft.count == 0) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            pthread_cond_wait(&s->cv_npu, &s->mu);
        }
        pthread_mutex_unlock(&s->mu);

        if (pool_transition(s, p, ZP_POOL_GPU_PRE, ZP_POOL_FFT_NPU) != 0) {
            return NULL;
        }

        uint32_t batch = s->pool_job[p].batch_frames;
        double t0 = sched_now_ms();
        /* benchmark_fft1024_vtcm must run with 2 HVX threads (0x0200), the Phase 3
         * setting verified at 99.8%. With 1 HVX thread (0x0100) the kernel returns
         * success but leaves part of the 1024x1024 Region C result unwritten/wrong;
         * --probe-npu-lanes only checked row 0 with identical rows, which hid this. */
        int rc = zp_npu_fft1024_batch_thr(&s->npu_lanes[lane_idx], &s->pools[p], batch,
                                          ZP_OFF_REGION_B, ZP_OFF_REGION_C, 2u);
        double t1 = sched_now_ms();
        if (rc != 0) {
            fprintf(stderr, "[SCHED] NPU lane %u fft1024_vtcm failed on pool %u (rc=0x%x)\n",
                    lane_idx, p, (unsigned)rc);
            sched_abort(s, -12);
            return NULL;
        }

        pthread_mutex_lock(&s->mu);
        s->npu_fft_ms += (t1 - t0);
        s->npu_batches++;
        s->total_handoffs++;
        ring_push(&s->q_gpu_post, p);
        maybe_wake_gpu_locked(s);
        pthread_cond_broadcast(&s->cv_gpu);
        pthread_mutex_unlock(&s->mu);
    }
}

static void *sched_gpu_worker(void *arg) {
    zp_lane_arg_t *la = (zp_lane_arg_t *)arg;
    zp_sched_t *s = la->sched;
    uint32_t lane_idx = la->lane_idx;

    for (;;) {
        uint32_t p = 0;
        gpu_task_t task = GPU_TASK_NONE;

        pthread_mutex_lock(&s->mu);
        for (;;) {
            if (s->aborted) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            if (lane_idx < s->active_gpu_lanes) {
                /* Strict priority: (1) Q_GPU_POST, (2) Q_GPU_PRE, (3) steal from Q_FFT */
                if (s->q_gpu_post.count > 0) {
                    p = ring_pop(&s->q_gpu_post);
                    task = GPU_TASK_POST;
                    break;
                }
                if (s->q_gpu_pre.count > 0) {
                    p = ring_pop(&s->q_gpu_pre);
                    task = GPU_TASK_PRE;
                    break;
                }
                if (!s->cfg.no_spillover && s->q_fft.count > 0) {
                    p = ring_pop(&s->q_fft);
                    task = GPU_TASK_SPILL_FFT;
                    if (s->fill_done && s->jobs_pre_done == s->jobs_dispatched && s->q_fft.count == 0) {
                        pthread_cond_broadcast(&s->cv_npu);
                    }
                    break;
                }
            }
            if (s->fill_done &&
                s->jobs_to_analyze == s->jobs_dispatched &&
                s->q_gpu_pre.count == 0 &&
                s->q_gpu_post.count == 0 &&
                s->q_fft.count == 0) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            pthread_cond_wait(&s->cv_gpu, &s->mu);
        }
        pthread_mutex_unlock(&s->mu);

        uint32_t batch = s->pool_job[p].batch_frames;

        if (task == GPU_TASK_PRE) {
            if (pool_transition(s, p, ZP_POOL_FILL, ZP_POOL_GPU_PRE) != 0) {
                return NULL;
            }
            double t0 = sched_now_ms();
            int rc = zp_gpu_preprocess_lane(s->gpu, lane_idx, p, batch,
                                            ZP_WORD_OFF_A, ZP_WORD_OFF_B);
            double t1 = sched_now_ms();
            if (rc != 0) {
                fprintf(stderr, "[SCHED] GPU lane %u preprocess failed on pool %u\n", lane_idx, p);
                sched_abort(s, -10);
                return NULL;
            }

            pthread_mutex_lock(&s->mu);
            s->gpu_pre_ms += (t1 - t0);
            s->total_handoffs++;
            s->jobs_pre_done++;
            ring_push(&s->q_fft, p);
            maybe_wake_npu_locked(s);
            maybe_wake_gpu_locked(s);
            pthread_cond_broadcast(&s->cv_npu);
            if (!s->cfg.no_spillover) {
                pthread_cond_broadcast(&s->cv_gpu);
            }
            if (s->fill_done && s->jobs_pre_done == s->jobs_dispatched) {
                pthread_cond_broadcast(&s->cv_npu);
            }
            pthread_mutex_unlock(&s->mu);
        } else if (task == GPU_TASK_POST) {
            if (pool_transition(s, p, ZP_POOL_FFT_NPU, ZP_POOL_GPU_POST) != 0) {
                return NULL;
            }
            double t0 = sched_now_ms();
            int rc = zp_gpu_postprocess_lane(s->gpu, lane_idx, p, batch,
                                             ZP_WORD_OFF_C, ZP_WORD_OFF_D, ZP_WORD_OFF_E,
                                             ZP_DB_MIN, ZP_DB_MAX, ZP_NPU_POST_SCALE);
            double t1 = sched_now_ms();
            if (rc != 0) {
                fprintf(stderr, "[SCHED] GPU lane %u postprocess failed on pool %u\n", lane_idx, p);
                sched_abort(s, -11);
                return NULL;
            }

            pthread_mutex_lock(&s->mu);
            s->gpu_post_ms += (t1 - t0);
            s->total_handoffs++;
            s->jobs_to_analyze++;
            ring_push(&s->q_analyze, p);
            pthread_cond_signal(&s->cv_analyze);
            if (s->fill_done && s->jobs_to_analyze == s->jobs_dispatched) {
                pthread_cond_broadcast(&s->cv_gpu);
                pthread_cond_broadcast(&s->cv_analyze);
            }
            pthread_mutex_unlock(&s->mu);
        } else if (task == GPU_TASK_SPILL_FFT) {
            if (pool_transition(s, p, ZP_POOL_GPU_PRE, ZP_POOL_FFT_GPU) != 0) {
                return NULL;
            }
            double t0 = sched_now_ms();
            int rc = zp_gpu_spillover_fft_lane(s->gpu, lane_idx, p, batch,
                                               ZP_WORD_OFF_B, ZP_WORD_OFF_D, ZP_WORD_OFF_E,
                                               ZP_DB_MIN, ZP_DB_MAX, ZP_GPU_SPILL_SCALE);
            double t1 = sched_now_ms();
            if (rc != 0) {
                fprintf(stderr, "[SCHED] GPU lane %u spillover FFT failed on pool %u\n", lane_idx, p);
                sched_abort(s, -13);
                return NULL;
            }

            pthread_mutex_lock(&s->mu);
            s->gpu_fft_ms += (t1 - t0);
            s->gpu_steals++;
            s->total_handoffs++;
            s->jobs_to_analyze++;
            ring_push(&s->q_analyze, p);
            pthread_cond_signal(&s->cv_analyze);
            if (s->fill_done && s->jobs_to_analyze == s->jobs_dispatched) {
                pthread_cond_broadcast(&s->cv_gpu);
                pthread_cond_broadcast(&s->cv_analyze);
            }
            pthread_mutex_unlock(&s->mu);
        }
    }
}

static void *sched_analyze_worker(void *arg) {
    zp_sched_t *s = (zp_sched_t *)arg;

    for (;;) {
        uint32_t p = 0;
        pthread_mutex_lock(&s->mu);
        for (;;) {
            if (s->aborted) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            if (s->q_analyze.count > 0) {
                p = ring_pop(&s->q_analyze);
                if (s->fill_done && s->jobs_to_analyze == s->jobs_dispatched && s->q_analyze.count == 0) {
                    pthread_cond_broadcast(&s->cv_analyze);
                }
                break;
            }
            if (s->fill_done &&
                s->jobs_to_analyze == s->jobs_dispatched &&
                s->q_analyze.count == 0) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            pthread_cond_wait(&s->cv_analyze, &s->mu);
        }
        pthread_mutex_unlock(&s->mu);

        if (pool_transition_analyze(s, p) != 0) {
            return NULL;
        }

        uint32_t job_idx      = s->pool_job[p].job_idx;
        uint32_t f_base       = s->pool_job[p].f_base;
        uint32_t batch_frames = s->pool_job[p].batch_frames;
        double   t_fill_start = s->pool_job[p].t_fill_start;

        double t0 = sched_now_ms();
        zp_arena_sync_start(&s->pools[p], 0);
        const float    *reg_d = zp_arena_region_d(&s->pools[p]);
        const uint32_t *reg_e = zp_arena_region_e(&s->pools[p]);

        /* Zero-copy in-place CPU spectral analysis directly on shared Region D */
        zp_analyze_batch_inplace(reg_d, job_idx, f_base, batch_frames,
                                 s->summaries, s->batch_first_db, s->batch_last_db);
        double t1 = sched_now_ms();

        /* Optional offline snapshots for --benchmark verification or PPM export */
        if (s->all_db) {
            memcpy(s->all_db + (size_t)f_base * ZP_NUM_BINS, reg_d,
                   (size_t)batch_frames * ZP_NUM_BINS * sizeof(float));
        }
        if (s->all_rgb) {
            memcpy(s->all_rgb + (size_t)f_base * ZP_NUM_BINS, reg_e,
                   (size_t)batch_frames * ZP_NUM_BINS * sizeof(uint32_t));
        }
        zp_arena_sync_end(&s->pools[p], 0);

        double t_done = sched_now_ms();
        s->job_lat_ms[job_idx] = t_done - t_fill_start;

        if (pool_transition(s, p, ZP_POOL_ANALYZE, ZP_POOL_FREE) != 0) {
            return NULL;
        }

        pthread_mutex_lock(&s->mu);
        s->analyze_ms += (t1 - t0);
        if (s->in_flight > 0) s->in_flight--;
        s->total_handoffs++;
        s->jobs_analyzed++;
        ring_push(&s->q_free, p);
        pthread_cond_signal(&s->cv_free);
        pthread_mutex_unlock(&s->mu);
    }
}

int zp_sched_run(const zp_source_t *src,
                 zp_arena_t *pools,
                 zp_gpu_t *gpu,
                 zp_npu_t *npu_lanes,
                 const zp_sched_config_t *cfg_in,
                 zp_frame_summary_t *summaries,
                 float *all_db,
                 uint32_t *all_rgb,
                 uint32_t *out_num_transients,
                 FILE *csv,
                 zp_sched_stats_t *stats) {
    if (!src || !pools || !gpu || !npu_lanes || !cfg_in || !summaries || !stats) {
        return -1;
    }
    if (src->num_samples < ZP_FFT_SIZE) {
        return -1;
    }

    memset(stats, 0, sizeof(*stats));

    zp_sched_config_t cfg = *cfg_in;
    if (cfg.num_pools < 1u) cfg.num_pools = 1u;
    if (cfg.num_pools > ZP_MAX_POOLS) cfg.num_pools = ZP_MAX_POOLS;
    if (cfg.batch_size < 1u) cfg.batch_size = ZP_BATCH_MAX;
    if (cfg.batch_size > ZP_BATCH_MAX) cfg.batch_size = ZP_BATCH_MAX;
    if (cfg.max_npu_lanes < 1u) cfg.max_npu_lanes = 1u;
    if (cfg.max_npu_lanes > ZP_MAX_NPU_LANES) cfg.max_npu_lanes = ZP_MAX_NPU_LANES;
    if (cfg.max_gpu_lanes < 1u) cfg.max_gpu_lanes = 1u;
    if (cfg.max_gpu_lanes > ZP_MAX_GPU_LANES) cfg.max_gpu_lanes = ZP_MAX_GPU_LANES;
    if (cfg.analyze_threads < 1u) cfg.analyze_threads = ZP_ANALYZE_THREADS;
    if (cfg.analyze_threads > 8u) cfg.analyze_threads = 8u;
    cfg.min_batch = zp_sched_clamp_pow2(cfg.min_batch, 16u, ZP_BATCH_MAX);
    cfg.max_batch = zp_sched_clamp_pow2(cfg.max_batch, cfg.min_batch, ZP_BATCH_MAX);

    uint32_t total_frames = (uint32_t)((src->num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1u);
    uint32_t min_possible_batch = cfg.auto_batch ? cfg.min_batch : cfg.batch_size;
    if (min_possible_batch < 1u) min_possible_batch = 1u;
    uint32_t max_jobs = (total_frames + min_possible_batch - 1u) / min_possible_batch + 1u;

    float    *batch_first_db = (float *)calloc((size_t)max_jobs * ZP_NUM_BINS, sizeof(float));
    float    *batch_last_db  = (float *)calloc((size_t)max_jobs * ZP_NUM_BINS, sizeof(float));
    uint32_t *job_f_base     = (uint32_t *)calloc(max_jobs, sizeof(uint32_t));
    double   *job_lat_ms     = (double *)calloc(max_jobs, sizeof(double));
    if (!batch_first_db || !batch_last_db || !job_f_base || !job_lat_ms) {
        free(batch_first_db);
        free(batch_last_db);
        free(job_f_base);
        free(job_lat_ms);
        return -1;
    }

    zp_sched_t s;
    memset(&s, 0, sizeof(s));
    s.src            = src;
    s.pools          = pools;
    s.gpu            = gpu;
    s.npu_lanes      = npu_lanes;
    s.cfg            = cfg;
    s.total_frames   = total_frames;
    s.max_jobs       = max_jobs;
    s.summaries      = summaries;
    s.batch_first_db = batch_first_db;
    s.batch_last_db  = batch_last_db;
    s.job_f_base     = job_f_base;
    s.job_lat_ms     = job_lat_ms;
    s.all_db         = all_db;
    s.all_rgb        = all_rgb;

    /* Start with 1 active NPU lane and 1 active GPU lane; wake additional lanes dynamically */
    s.active_npu_lanes = 1u;
    s.peak_npu_lanes   = 1u;
    s.active_gpu_lanes = 1u;
    s.peak_gpu_lanes   = 1u;

    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv_free, NULL);
    pthread_cond_init(&s.cv_gpu, NULL);
    pthread_cond_init(&s.cv_npu, NULL);
    pthread_cond_init(&s.cv_analyze, NULL);

    for (uint32_t p = 0; p < cfg.num_pools; p++) {
        atomic_init(&s.pool_state[p], (uint32_t)ZP_POOL_FREE);
        ring_push(&s.q_free, p);
    }

    pthread_t th_fill;
    pthread_t th_npu[ZP_MAX_NPU_LANES];
    pthread_t th_gpu[ZP_MAX_GPU_LANES];
    pthread_t th_analyze[8];
    zp_lane_arg_t npu_args[ZP_MAX_NPU_LANES];
    zp_lane_arg_t gpu_args[ZP_MAX_GPU_LANES];

    double t_wall_start = sched_now_ms();

    pthread_create(&th_fill, NULL, sched_fill_worker, &s);
    for (uint32_t l = 0; l < cfg.max_npu_lanes; l++) {
        npu_args[l].sched    = &s;
        npu_args[l].lane_idx = l;
        pthread_create(&th_npu[l], NULL, sched_npu_worker, &npu_args[l]);
    }
    for (uint32_t l = 0; l < cfg.max_gpu_lanes; l++) {
        gpu_args[l].sched    = &s;
        gpu_args[l].lane_idx = l;
        pthread_create(&th_gpu[l], NULL, sched_gpu_worker, &gpu_args[l]);
    }
    for (uint32_t w = 0; w < cfg.analyze_threads; w++) {
        pthread_create(&th_analyze[w], NULL, sched_analyze_worker, &s);
    }

    pthread_join(th_fill, NULL);
    for (uint32_t l = 0; l < cfg.max_npu_lanes; l++) {
        pthread_join(th_npu[l], NULL);
    }
    for (uint32_t l = 0; l < cfg.max_gpu_lanes; l++) {
        pthread_join(th_gpu[l], NULL);
    }
    for (uint32_t w = 0; w < cfg.analyze_threads; w++) {
        pthread_join(th_analyze[w], NULL);
    }

    double t_wall_end = sched_now_ms();
    int err = s.error;

    pthread_cond_destroy(&s.cv_free);
    pthread_cond_destroy(&s.cv_gpu);
    pthread_cond_destroy(&s.cv_npu);
    pthread_cond_destroy(&s.cv_analyze);
    pthread_mutex_destroy(&s.mu);

    if (err == 0) {
        zp_finalize_onsets_and_csv(summaries, batch_first_db, batch_last_db,
                                   job_f_base, total_frames, s.jobs_dispatched,
                                   src->sample_rate, csv, out_num_transients);

        if (s.jobs_dispatched > 0) {
            qsort(job_lat_ms, s.jobs_dispatched, sizeof(double), cmp_double_asc);
            stats->lat_p50_ms = percentile_sorted(job_lat_ms, s.jobs_dispatched, 50.0);
            stats->lat_p95_ms = percentile_sorted(job_lat_ms, s.jobs_dispatched, 95.0);
            stats->lat_p99_ms = percentile_sorted(job_lat_ms, s.jobs_dispatched, 99.0);
        }

        stats->total_ms       = t_wall_end - t_wall_start;
        stats->fill_ms        = s.fill_ms;
        stats->gpu_pre_ms     = s.gpu_pre_ms;
        stats->npu_fft_ms     = s.npu_fft_ms;
        stats->gpu_fft_ms     = s.gpu_fft_ms;
        stats->gpu_post_ms    = s.gpu_post_ms;
        stats->analyze_ms     = s.analyze_ms;
        stats->total_frames   = total_frames;
        stats->total_jobs     = s.jobs_dispatched;
        stats->npu_batches    = s.npu_batches;
        stats->gpu_steals     = s.gpu_steals;
        stats->peak_npu_lanes = s.peak_npu_lanes;
        stats->max_npu_lanes  = cfg.max_npu_lanes;
        stats->peak_gpu_lanes = s.peak_gpu_lanes;
        stats->max_gpu_lanes  = cfg.max_gpu_lanes;
        stats->peak_in_flight = s.peak_in_flight;
        stats->total_handoffs = s.total_handoffs;
        stats->batch_min_used = s.batch_min_used;
        stats->batch_max_used = s.batch_max_used;
    }

    free(batch_first_db);
    free(batch_last_db);
    free(job_f_base);
    free(job_lat_ms);
    return err;
}
