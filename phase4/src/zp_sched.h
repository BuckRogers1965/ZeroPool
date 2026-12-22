#ifndef ZP_SCHED_H
#define ZP_SCHED_H

#include "zp_arena.h"
#include "zp_gpu.h"
#include "zp_npu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Calibration & spectrogram constants shared across pipeline stages */
#define ZP_NPU_FFT_DIV       1024.0f
#define ZP_DB_SCALE          16384.0f
#define ZP_NPU_POST_SCALE    520208.0f
#define ZP_GPU_SPILL_SCALE   65026.0f
#define ZP_DB_MIN            (-80.0f)
#define ZP_DB_MAX            (-18.0f)
#define ZP_ANALYZE_THREADS   4u

/* Strict atomic pool ownership states */
typedef enum {
    ZP_POOL_FREE     = 0,
    ZP_POOL_FILL     = 1,
    ZP_POOL_GPU_PRE  = 2,
    ZP_POOL_FFT_NPU  = 3,
    ZP_POOL_FFT_GPU  = 4,
    ZP_POOL_GPU_POST = 5,
    ZP_POOL_ANALYZE  = 6
} zp_pool_state_t;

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
} zp_frame_summary_t;

typedef struct {
    uint32_t num_pools;
    uint32_t batch_size;        /* fixed batch size, or initial batch when auto_batch=1 */
    int      batch_explicit;    /* 1 if user passed --batch explicitly */
    uint32_t max_npu_lanes;     /* 1..ZP_MAX_NPU_LANES, default 4 */
    uint32_t max_gpu_lanes;     /* 1..ZP_MAX_GPU_LANES, default 2 */
    uint32_t analyze_threads;   /* default ZP_ANALYZE_THREADS (4) */
    int      no_spillover;      /* 1 to disable GPU FFT work-stealing */
    int      auto_batch;        /* 1 to enable dynamic batch adaptation */
    uint32_t min_batch;         /* power of 2 in 16..1024, default 64 */
    uint32_t max_batch;         /* power of 2 in 16..1024, default 1024 */
    double   target_latency_ms; /* default 12.0 */
} zp_sched_config_t;

typedef struct {
    double   total_ms;
    double   fill_ms;
    double   gpu_pre_ms;
    double   npu_fft_ms;
    double   gpu_fft_ms;
    double   gpu_post_ms;
    double   analyze_ms;
    uint32_t total_frames;
    uint32_t total_jobs;
    uint32_t npu_batches;
    uint32_t gpu_steals;
    uint32_t peak_npu_lanes;
    uint32_t max_npu_lanes;
    uint32_t peak_gpu_lanes;
    uint32_t max_gpu_lanes;
    uint32_t peak_in_flight;
    uint32_t total_handoffs;
    uint32_t batch_min_used;
    uint32_t batch_max_used;
    double   lat_p50_ms;
    double   lat_p95_ms;
    double   lat_p99_ms;
} zp_sched_stats_t;

void zp_sched_config_defaults(zp_sched_config_t *cfg);
uint32_t zp_sched_clamp_pow2(uint32_t val, uint32_t lo, uint32_t hi);

/* Shared zero-copy Region A fill & Region D in-place spectral analysis helpers */
void zp_fill_region_a(int16_t *reg_a, const zp_source_t *src,
                      size_t start_sample, size_t num_samples);

void zp_analyze_batch_inplace(const float *reg_d, uint32_t job_idx,
                              uint32_t f_base, uint32_t batch_frames,
                              zp_frame_summary_t *summaries,
                              float *batch_first_db, float *batch_last_db);

void zp_finalize_onsets_and_csv(zp_frame_summary_t *summaries,
                                const float *batch_first_db,
                                const float *batch_last_db,
                                const uint32_t *job_f_base,
                                uint32_t total_frames, uint32_t total_jobs,
                                uint32_t sample_rate,
                                FILE *csv, uint32_t *out_transients);

/* Run the Phase 4 self-balancing work-stealing multi-lane scheduler */
int zp_sched_run(const zp_source_t *src,
                 zp_arena_t *pools,
                 zp_gpu_t *gpu,
                 zp_npu_t *npu_lanes,
                 const zp_sched_config_t *cfg,
                 zp_frame_summary_t *summaries,
                 float *all_db,
                 uint32_t *all_rgb,
                 uint32_t *out_num_transients,
                 FILE *csv,
                 zp_sched_stats_t *stats);

#endif /* ZP_SCHED_H */
