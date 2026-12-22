#define _GNU_SOURCE
#include "zp_arena.h"
#include "zp_gpu.h"
#include "zp_npu.h"
#include "zp_ref.h"
#include "zp_sched.h"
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
    double   total_ms;
    double   cpu_pack_ms;
    double   gpu_pre_ms;
    double   npu_fft_ms;
    double   gpu_fft_ms;
    double   gpu_post_ms;
    double   cpu_analyze_ms;
    uint32_t total_frames;
    uint32_t num_transients;
    uint32_t num_pools;
    uint32_t batch_size;
    uint32_t batch_min_used;
    uint32_t batch_max_used;
    uint32_t peak_in_flight;
    uint32_t total_handoffs;
    uint32_t npu_batches;
    uint32_t gpu_steals;
    uint32_t peak_npu_lanes;
    uint32_t max_npu_lanes;
    uint32_t peak_gpu_lanes;
    uint32_t max_gpu_lanes;
    double   lat_p50_ms;
    double   lat_p95_ms;
    double   lat_p99_ms;
    int      is_scheduler;
    float    *all_power_db; /* [total_frames][512], owned by caller if requested */
    uint32_t *all_rgb;      /* [total_frames][512], owned by caller if requested */
} run_result_t;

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

static int run_pipeline_cpu(const zp_source_t *src, uint32_t batch_size,
                            const char *out_prefix, int save_buffers,
                            run_result_t *res) {
    uint32_t total_frames = (uint32_t)((src->num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1u);
    uint32_t total_batches = (total_frames + batch_size - 1u) / batch_size;
    res->total_frames   = total_frames;
    res->num_pools      = 1u;
    res->batch_size     = batch_size;
    res->batch_min_used = batch_size;
    res->batch_max_used = batch_size;
    res->peak_in_flight = 1u;
    res->is_scheduler   = 0;

    zp_arena_t arena;
    if (zp_arena_init(&arena, 0) != 0) return -1;

    uint32_t *all_rgb = NULL;
    float    *all_db  = NULL;
    zp_frame_summary_t *summaries = (zp_frame_summary_t *)calloc(total_frames, sizeof(zp_frame_summary_t));
    float    *batch_first_db = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    float    *batch_last_db  = (float *)calloc((size_t)total_batches * ZP_NUM_BINS, sizeof(float));
    uint32_t *job_f_base     = (uint32_t *)calloc(total_batches, sizeof(uint32_t));
    if (!summaries || !batch_first_db || !batch_last_db || !job_f_base) goto fail;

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
        job_f_base[b] = f_base;

        double t0 = now_ms();
        int16_t *reg_a = zp_arena_region_a(&arena);
        size_t start_sample = (size_t)f_base * ZP_HOP_SIZE;
        size_t num_samples  = (size_t)(batch - 1u) * ZP_HOP_SIZE + ZP_FFT_SIZE;
        zp_fill_region_a(reg_a, src, start_sample, num_samples);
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
        zp_analyze_batch_inplace(reg_d, b, f_base, batch,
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

    zp_finalize_onsets_and_csv(summaries, batch_first_db, batch_last_db,
                               job_f_base, total_frames, total_batches,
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
    free(job_f_base);
    zp_arena_destroy(&arena);
    return 0;

fail:
    free(all_rgb);
    free(all_db);
    free(summaries);
    free(batch_first_db);
    free(batch_last_db);
    free(job_f_base);
    zp_arena_destroy(&arena);
    return -1;
}

static int run_pipeline(const zp_source_t *src, int cpu_only,
                        const zp_sched_config_t *cfg_in,
                        const char *out_prefix, int save_buffers,
                        run_result_t *res) {
    memset(res, 0, sizeof(*res));
    if (!src || src->num_samples < ZP_FFT_SIZE) {
        fprintf(stderr, "[PIPE] Audio too short (need at least %u samples)\n", ZP_FFT_SIZE);
        return -1;
    }

    zp_sched_config_t cfg = *cfg_in;
    if (cfg.batch_size == 0) cfg.batch_size = ZP_BATCH_MAX;
    if (cfg.batch_size > ZP_BATCH_MAX) cfg.batch_size = ZP_BATCH_MAX;
    if (cfg.num_pools == 0) cfg.num_pools = ZP_DEFAULT_POOLS;
    if (cfg.num_pools > ZP_MAX_POOLS) cfg.num_pools = ZP_MAX_POOLS;
    if (cfg.max_npu_lanes < 1u) cfg.max_npu_lanes = 1u;
    if (cfg.max_npu_lanes > ZP_MAX_NPU_LANES) cfg.max_npu_lanes = ZP_MAX_NPU_LANES;
    if (cfg.max_gpu_lanes < 1u) cfg.max_gpu_lanes = 1u;
    if (cfg.max_gpu_lanes > ZP_MAX_GPU_LANES) cfg.max_gpu_lanes = ZP_MAX_GPU_LANES;

    if (cpu_only) {
        return run_pipeline_cpu(src, cfg.batch_size, out_prefix, save_buffers, res);
    }

    uint32_t total_frames = (uint32_t)((src->num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1u);
    res->total_frames = total_frames;
    res->num_pools    = cfg.num_pools;
    res->batch_size   = cfg.batch_size;
    res->is_scheduler = 1;

    zp_arena_t pools[ZP_MAX_POOLS];
    memset(pools, 0, sizeof(pools));
    uint32_t pools_inited = 0;

    zp_gpu_t gpu;
    zp_npu_t npu_lanes[ZP_MAX_NPU_LANES];
    memset(&gpu, 0, sizeof(gpu));
    memset(npu_lanes, 0, sizeof(npu_lanes));
    uint32_t npu_lanes_opened = 0;

    uint32_t *all_rgb = NULL;
    float    *all_db  = NULL;
    zp_frame_summary_t *summaries = NULL;
    FILE *csv = NULL;
    char csv_path[512] = {0};
    char ppm_path[512] = {0};

    for (uint32_t p = 0; p < cfg.num_pools; p++) {
        if (zp_arena_init(&pools[p], 1) != 0) {
            fprintf(stderr, "[PIPE] Failed to allocate dma_heap pool %u/%u\n", p, cfg.num_pools);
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
        if (zp_gpu_init_pools(&gpu, pools, cfg.num_pools, shader_dir) != 0) {
            goto fail;
        }
        if (zp_npu_init_pools(&npu_lanes[0], pools, cfg.num_pools) != 0) {
            goto fail;
        }
        npu_lanes_opened = 1u;
        for (uint32_t l = 1u; l < cfg.max_npu_lanes; l++) {
            int lrc = zp_npu_lane_open(&npu_lanes[l]);
            if (lrc != 0) {
                fprintf(stderr, "[PIPE] Warning: NPU lane %u open failed (0x%x); capping at %u lanes\n",
                        l, (unsigned)lrc, npu_lanes_opened);
                break;
            }
            npu_lanes_opened++;
        }
        cfg.max_npu_lanes = npu_lanes_opened;
    }

    printf("[ZEROPOOL] %u x 16 MB dma_heap pools | NPU lanes=%u (thr=2) | GPU lanes=%u (%s) | spillover=%s | auto-batch=%s",
           cfg.num_pools, cfg.max_npu_lanes, cfg.max_gpu_lanes, gpu.device_name,
           cfg.no_spillover ? "off" : "on",
           cfg.auto_batch ? "on" : "off");
    if (cfg.auto_batch) {
        printf(" (%u..%u, target=%.1f ms)\n", cfg.min_batch, cfg.max_batch, cfg.target_latency_ms);
    } else {
        printf(" (batch=%u)\n", cfg.batch_size);
    }

    summaries = (zp_frame_summary_t *)calloc(total_frames, sizeof(zp_frame_summary_t));
    if (!summaries) goto fail;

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

    zp_sched_stats_t sstats;
    if (zp_sched_run(src, pools, &gpu, npu_lanes, &cfg,
                     summaries, all_db, all_rgb,
                     &res->num_transients, csv, &sstats) != 0) {
        goto fail;
    }

    res->total_ms       = sstats.total_ms;
    res->cpu_pack_ms    = sstats.fill_ms;
    res->gpu_pre_ms     = sstats.gpu_pre_ms;
    res->npu_fft_ms     = sstats.npu_fft_ms;
    res->gpu_fft_ms     = sstats.gpu_fft_ms;
    res->gpu_post_ms    = sstats.gpu_post_ms;
    res->cpu_analyze_ms = sstats.analyze_ms;
    res->peak_in_flight = sstats.peak_in_flight;
    res->total_handoffs = sstats.total_handoffs;
    res->npu_batches    = sstats.npu_batches;
    res->gpu_steals     = sstats.gpu_steals;
    res->peak_npu_lanes = sstats.peak_npu_lanes;
    res->max_npu_lanes  = sstats.max_npu_lanes;
    res->peak_gpu_lanes = sstats.peak_gpu_lanes;
    res->max_gpu_lanes  = sstats.max_gpu_lanes;
    res->batch_min_used = sstats.batch_min_used;
    res->batch_max_used = sstats.batch_max_used;
    res->lat_p50_ms     = sstats.lat_p50_ms;
    res->lat_p95_ms     = sstats.lat_p95_ms;
    res->lat_p99_ms     = sstats.lat_p99_ms;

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
    for (uint32_t l = 1u; l < npu_lanes_opened; l++) {
        zp_npu_lane_close(&npu_lanes[l]);
    }
    zp_npu_destroy_pools(&npu_lanes[0], pools, cfg.num_pools);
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
    for (uint32_t l = 1u; l < npu_lanes_opened; l++) {
        zp_npu_lane_close(&npu_lanes[l]);
    }
    if (npu_lanes_opened > 0) {
        zp_npu_destroy_pools(&npu_lanes[0], pools, pools_inited);
    }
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

/* =========================================================================
 * Phase 4 Milestone 1: multi-lane Hexagon NPU concurrency probe
 * ========================================================================= */

#define ZP_PROBE_POOLS        4u
#define ZP_PROBE_TOTAL_CALLS  16u
#define ZP_PROBE_TONE_HZ      1000.0

typedef struct {
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    uint32_t          target;
    uint32_t          count;
    int               released;
    int               aborted;
} probe_gate_t;

typedef struct {
    uint32_t          lane_idx;
    zp_npu_t         *lane;
    const zp_arena_t *pools;
    uint32_t          num_pools;
    uint32_t          calls;
    uint32_t          num_lanes;
    uint32_t          hvx_threads;
    probe_gate_t     *gate;
    int               rc;
    uint32_t          done;
    uint64_t          dsp_us_sum;
} probe_lane_job_t;

static void probe_gate_wait(probe_gate_t *g) {
    pthread_mutex_lock(&g->mu);
    g->count++;
    pthread_cond_broadcast(&g->cv); /* wake main, which waits for all lanes to arrive */
    if (g->count >= g->target) {
        g->released = 1;
        pthread_cond_broadcast(&g->cv);
    } else {
        while (!g->released) pthread_cond_wait(&g->cv, &g->mu);
    }
    pthread_mutex_unlock(&g->mu);
}

static void *probe_lane_thread(void *arg) {
    probe_lane_job_t *j = (probe_lane_job_t *)arg;
    probe_gate_wait(j->gate);

    pthread_mutex_lock(&j->gate->mu);
    int aborted = j->gate->aborted;
    pthread_mutex_unlock(&j->gate->mu);
    if (aborted) {
        j->rc = -1;
        return NULL;
    }

    j->rc = 0;
    for (uint32_t k = 0; k < j->calls; k++) {
        /* stride by num_lanes keeps each lane on its own disjoint subset of pools */
        const zp_arena_t *pool = &j->pools[(j->lane_idx + k * j->num_lanes) % j->num_pools];
        int rc = zp_npu_fft1024_batch_thr(j->lane, pool, ZP_BATCH_MAX,
                                          ZP_OFF_REGION_B, ZP_OFF_REGION_C, j->hvx_threads);
        if (rc != 0) {
            j->rc = rc;
            break;
        }
        j->dsp_us_sum += j->lane->last_stats[0];
        j->done++;
    }
    return NULL;
}

/* Peak bin of row 0 in Region C (planar int32 re[1024] then im[1024]) */
static uint32_t probe_row0_peak_bin(const zp_arena_t *arena) {
    const int32_t *reg_c = zp_arena_region_c(arena);
    uint32_t peak = 0;
    double best = -1.0;
    zp_arena_sync_start(arena, 0);
    for (uint32_t b = 1; b < ZP_NUM_BINS; b++) {
        double mag = hypot((double)reg_c[b], (double)reg_c[ZP_FFT_SIZE + b]);
        if (mag > best) { best = mag; peak = b; }
    }
    zp_arena_sync_end(arena, 0);
    return peak;
}

typedef struct {
    char     name;
    uint32_t lanes;
    uint32_t hvx_threads;
} probe_config_t;

static int run_probe_npu_lanes(void) {
    printf("=== ZeroPool Phase 4 Milestone 1: Multi-Lane Hexagon NPU Probe ===\n");

    zp_arena_t pools[ZP_PROBE_POOLS];
    zp_npu_t   lanes[ZP_MAX_NPU_LANES];
    int        lane_open_rc[ZP_MAX_NPU_LANES];
    uint32_t   allocated = 0;
    int        exit_code = 0;

    memset(pools, 0, sizeof(pools));
    memset(lanes, 0, sizeof(lanes));

    for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
        if (zp_arena_init(&pools[p], 1) != 0) {
            fprintf(stderr, "[PROBE] Failed to allocate dma_heap pool %u\n", p);
            for (uint32_t k = 0; k < p; k++) zp_arena_destroy(&pools[k]);
            return 1;
        }
        allocated++;
    }

    /* Lane 0 = primary handle; maps all 4 pools into the cDSP exactly once */
    int rc = zp_npu_init_pools(&lanes[0], pools, ZP_PROBE_POOLS);
    if (rc != 0) {
        fprintf(stderr, "[PROBE] zp_npu_init_pools (lane 0) failed: 0x%x\n", (unsigned)rc);
        for (uint32_t k = 0; k < allocated; k++) zp_arena_destroy(&pools[k]);
        return 1;
    }
    lane_open_rc[0] = 0;

    printf("[PROBE] Lane 0: remote_handle64_open OK (primary, %u pools fastrpc_mmap'd once)\n", ZP_PROBE_POOLS);
    /* Additional lanes: separate FastRPC handles, sharing the already-mapped pools */
    uint32_t lanes_available = 1;
    for (uint32_t l = 1; l < ZP_MAX_NPU_LANES; l++) {
        lane_open_rc[l] = zp_npu_lane_open(&lanes[l]);
        if (lane_open_rc[l] == 0) {
            printf("[PROBE] Lane %u: remote_handle64_open OK\n", l);
            if (lanes_available == l) lanes_available++;
        } else {
            printf("[PROBE] Lane %u: remote_handle64_open FAILED rc=0x%x\n", l, (unsigned)lane_open_rc[l]);
        }
    }
    printf("[PROBE] Independent NPU lanes available: %u / %u\n", lanes_available, ZP_MAX_NPU_LANES);

    /* Fill every row of each pool's Region B with the 1000 Hz Hann-windowed offset-binary
     * sine used by --calibrate. Identical rows keep the 2D FFT's vertical transform from
     * mixing different spectra into row 0, so row 0 must still peak at bin 23. */
    const double sr = 44100.0, amp = 120.0;
    uint8_t tone[ZP_FFT_SIZE];
    for (uint32_t i = 0; i < ZP_FFT_SIZE; i++) {
        double hann = 0.5 * (1.0 - cos(2.0 * M_PI * (double)i / 1023.0));
        double val  = 128.0 + amp * hann * sin(2.0 * M_PI * ZP_PROBE_TONE_HZ * (double)i / sr);
        if (val < 0.0) val = 0.0;
        if (val > 255.0) val = 255.0;
        tone[i] = (uint8_t)lrint(val);
    }
    const uint32_t expected_bin = (uint32_t)lrint(ZP_PROBE_TONE_HZ * (double)ZP_FFT_SIZE / sr);

    for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
        zp_arena_sync_start(&pools[p], 1);
        uint8_t *reg_b = zp_arena_region_b_u8(&pools[p]);
        for (uint32_t row = 0; row < ZP_FFT_SIZE; row++) {
            memcpy(reg_b + (size_t)row * ZP_FFT_SIZE, tone, ZP_FFT_SIZE);
        }
        memset(zp_arena_region_c(&pools[p]), 0, ZP_NPU_DST_BYTES);
        zp_arena_sync_end(&pools[p], 1);
    }
    printf("[PROBE] %u pools filled: %.0f Hz Hann sine in all %u rows of Region B (expected peak bin %u)\n\n",
           ZP_PROBE_POOLS, ZP_PROBE_TONE_HZ, ZP_FFT_SIZE, expected_bin);

    const probe_config_t cfgs[] = {
        { 'A', 1u, 1u },
        { 'B', 1u, 2u },
        { 'C', 2u, 1u },
        { 'D', 2u, 2u },
        { 'E', 4u, 1u },
    };
    const size_t num_cfgs = sizeof(cfgs) / sizeof(cfgs[0]);
    double baseline_ms = 0.0; /* Config B wall-clock */

    for (size_t c = 0; c < num_cfgs; c++) {
        const probe_config_t *cfg = &cfgs[c];
        printf("[PROBE] Config %c: %u lane%s x thr=%u (%u calls/lane, %u total)\n",
               cfg->name, cfg->lanes, cfg->lanes > 1 ? "s" : " ", cfg->hvx_threads,
               ZP_PROBE_TOTAL_CALLS / cfg->lanes, ZP_PROBE_TOTAL_CALLS);

        /* Check that every required lane handle is open */
        int missing = 0;
        for (uint32_t l = 0; l < cfg->lanes; l++) {
            if (lane_open_rc[l] != 0 || !lanes[l].initialized) {
                printf("        rc=0x%x (lane %u handle unavailable) | SKIPPED\n",
                       (unsigned)lane_open_rc[l], l);
                missing = 1;
                break;
            }
        }
        if (missing) { printf("\n"); exit_code = 1; continue; }

        /* Clear outputs so verification cannot pass on stale data */
        for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
            zp_arena_sync_start(&pools[p], 1);
            memset(zp_arena_region_c(&pools[p]), 0, ZP_NPU_DST_BYTES);
            zp_arena_sync_end(&pools[p], 1);
        }

        probe_gate_t gate;
        pthread_mutex_init(&gate.mu, NULL);
        pthread_cond_init(&gate.cv, NULL);
        gate.target = cfg->lanes + 1u; /* lanes + main thread */
        gate.count = 0;
        gate.released = 0;
        gate.aborted = 0;

        probe_lane_job_t jobs[ZP_MAX_NPU_LANES];
        pthread_t tids[ZP_MAX_NPU_LANES];
        uint32_t created = 0;
        memset(jobs, 0, sizeof(jobs));

        for (uint32_t l = 0; l < cfg->lanes; l++) {
            jobs[l].lane_idx = l;
            jobs[l].lane = &lanes[l];
            jobs[l].pools = pools;
            jobs[l].num_pools = ZP_PROBE_POOLS;
            jobs[l].calls = ZP_PROBE_TOTAL_CALLS / cfg->lanes;
            jobs[l].num_lanes = cfg->lanes;
            jobs[l].hvx_threads = cfg->hvx_threads;
            jobs[l].gate = &gate;
            jobs[l].rc = 0;
            int prc = pthread_create(&tids[l], NULL, probe_lane_thread, &jobs[l]);
            if (prc != 0) {
                fprintf(stderr, "        pthread_create failed for lane %u: %s\n", l, strerror(prc));
                break;
            }
            created++;
        }

        if (created != cfg->lanes) {
            pthread_mutex_lock(&gate.mu);
            gate.aborted = 1;
            pthread_mutex_unlock(&gate.mu);
        }

        /* Wait until all created lanes are parked at the gate, then release together */
        pthread_mutex_lock(&gate.mu);
        while (gate.count < created) pthread_cond_wait(&gate.cv, &gate.mu);
        gate.released = 1;
        pthread_cond_broadcast(&gate.cv);
        pthread_mutex_unlock(&gate.mu);

        double t0 = now_ms();
        for (uint32_t l = 0; l < created; l++) pthread_join(tids[l], NULL);
        double wall_ms = now_ms() - t0;

        pthread_mutex_destroy(&gate.mu);
        pthread_cond_destroy(&gate.cv);

        int cfg_rc = (created != cfg->lanes) ? -1 : 0;
        uint32_t total_done = 0;
        for (uint32_t l = 0; l < created; l++) {
            if (jobs[l].rc != 0 && cfg_rc == 0) cfg_rc = jobs[l].rc;
            total_done += jobs[l].done;
        }

        if (cfg_rc != 0) {
            printf("        rc=0x%x | FAILED after %u/%u batches (%.2f ms)\n",
                   (unsigned)cfg_rc, total_done, ZP_PROBE_TOTAL_CALLS, wall_ms);
            for (uint32_t l = 0; l < created; l++) {
                printf("        lane %u: rc=0x%x done=%u/%u\n", l, (unsigned)jobs[l].rc,
                       jobs[l].done, jobs[l].calls);
            }
            printf("\n");
            exit_code = 1;
            continue;
        }

        double ms_per_batch = wall_ms / (double)ZP_PROBE_TOTAL_CALLS;
        double bps = (wall_ms > 0.0) ? ((double)ZP_PROBE_TOTAL_CALLS * 1000.0 / wall_ms) : 0.0;
        double fps = bps * (double)ZP_BATCH_MAX;
        if (cfg->name == 'B') baseline_ms = wall_ms;

        printf("        rc=0x0 | wall=%.2f ms | %.3f ms/batch | %.1f batches/sec | %.1f frames/sec",
               wall_ms, ms_per_batch, bps, fps);
        if (baseline_ms > 0.0 && wall_ms > 0.0) {
            printf(" | speedup vs B=%.2fx", baseline_ms / wall_ms);
        } else if (cfg->name == 'A') {
            printf(" | speedup vs B=n/a (B not run yet)");
        }
        printf("\n");

        printf("        per-lane avg dsp_us:");
        for (uint32_t l = 0; l < created; l++) {
            double avg = jobs[l].done ? ((double)jobs[l].dsp_us_sum / (double)jobs[l].done) : 0.0;
            printf(" L%u=%.1f", l, avg);
        }
        printf("\n");

        uint32_t ok_pools = 0;
        printf("        verify peak bin %u:", expected_bin);
        for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
            uint32_t pk = probe_row0_peak_bin(&pools[p]);
            int ok = (pk == expected_bin);
            if (ok) ok_pools++;
            printf(" pool%u=%u(%s)", p, pk, ok ? "MATCH" : "FAIL");
        }
        printf(" => %s (%u/%u)\n\n", (ok_pools == ZP_PROBE_POOLS) ? "MATCH" : "FAIL",
               ok_pools, ZP_PROBE_POOLS);
        if (ok_pools != ZP_PROBE_POOLS) exit_code = 1;
    }

    for (uint32_t l = 1; l < ZP_MAX_NPU_LANES; l++) zp_npu_lane_close(&lanes[l]);
    zp_npu_destroy_pools(&lanes[0], pools, ZP_PROBE_POOLS);
    for (uint32_t p = 0; p < allocated; p++) zp_arena_destroy(&pools[p]);

    printf("[PROBE] Done (%s)\n", exit_code == 0 ? "all configs OK" : "one or more configs failed/skipped");
    return exit_code;
}

/* =========================================================================
 * Phase 4 Milestone 2: multi-lane Vulkan GPU + fused GPU spillover STFT probe
 * ========================================================================= */


typedef struct {
    uint32_t     lane_idx;
    uint32_t     num_lanes;
    uint32_t     batches;
    zp_gpu_t    *gpu;
    probe_gate_t *gate;
    int          rc;
    uint32_t     done;
    double       busy_ms;
} gpu_probe_job_t;

static void *gpu_probe_lane_thread(void *arg) {
    gpu_probe_job_t *j = (gpu_probe_job_t *)arg;
    probe_gate_wait(j->gate);

    pthread_mutex_lock(&j->gate->mu);
    int aborted = j->gate->aborted;
    pthread_mutex_unlock(&j->gate->mu);
    if (aborted) {
        j->rc = -1;
        return NULL;
    }

    j->rc = 0;
    double t0 = now_ms();
    for (uint32_t k = 0; k < j->batches; k++) {
        /* stride by num_lanes keeps each lane on its own disjoint subset of pools */
        uint32_t p = (j->lane_idx + k * j->num_lanes) % ZP_PROBE_POOLS;
        int rc = zp_gpu_preprocess_lane(j->gpu, j->lane_idx, p, ZP_BATCH_MAX,
                                        ZP_WORD_OFF_A, ZP_WORD_OFF_B);
        if (rc == 0) {
            rc = zp_gpu_spillover_fft_lane(j->gpu, j->lane_idx, p, ZP_BATCH_MAX,
                                           ZP_WORD_OFF_B, ZP_WORD_OFF_D, ZP_WORD_OFF_E,
                                           ZP_DB_MIN, ZP_DB_MAX, ZP_GPU_SPILL_SCALE);
        }
        if (rc != 0) {
            j->rc = rc;
            break;
        }
        j->done++;
    }
    j->busy_ms = now_ms() - t0;
    return NULL;
}

/* Compare Region D (dB) of gpu_arena against Region D of cpu_arena, frame by frame */
static void gpu_probe_compare_region_d(const zp_arena_t *gpu_arena, const zp_arena_t *cpu_arena,
                                       uint32_t num_frames) {
    const float *gpu_d = zp_arena_region_d(gpu_arena);
    const float *cpu_d = zp_arena_region_d(cpu_arena);
    uint32_t peak_matches = 0;
    double sum_abs_db = 0.0, max_abs_db = 0.0;
    uint64_t active_bins = 0;

    zp_arena_sync_start(gpu_arena, 0);
    for (uint32_t f = 0; f < num_frames; f++) {
        const float *g_f = gpu_d + (size_t)f * ZP_NUM_BINS;
        const float *c_f = cpu_d + (size_t)f * ZP_NUM_BINS;
        uint32_t g_pk = 2, c_pk = 2;
        float g_mx = -200.0f, c_mx = -200.0f;
        for (uint32_t b = 2; b < ZP_NUM_BINS; b++) {
            if (g_f[b] > g_mx) { g_mx = g_f[b]; g_pk = b; }
            if (c_f[b] > c_mx) { c_mx = c_f[b]; c_pk = b; }
            if (c_f[b] > -50.0f) {
                double d = fabs((double)g_f[b] - (double)c_f[b]);
                sum_abs_db += d;
                if (d > max_abs_db) max_abs_db = d;
                active_bins++;
            }
        }
        if (abs((int)g_pk - (int)c_pk) <= 1) peak_matches++;
    }
    zp_arena_sync_end(gpu_arena, 0);

    printf("[VERIFY] Peak-bin agreement (+/-1 bin): %u/%u (%.1f%%) | Active-bin mean |dB delta|=%.2f dB, max=%.2f dB\n",
           peak_matches, num_frames,
           num_frames ? 100.0 * (double)peak_matches / (double)num_frames : 0.0,
           active_bins ? (sum_abs_db / (double)active_bins) : 0.0,
           max_abs_db);
}

static int run_probe_gpu_lanes(void) {
    printf("=== ZeroPool Phase 4 Milestone 2: Multi-Lane Vulkan GPU + Spillover STFT Probe ===\n");

    zp_arena_t pools[ZP_PROBE_POOLS];
    zp_arena_t cpu_ref;
    zp_gpu_t   gpu;
    uint32_t   allocated = 0;
    int        cpu_ref_alloc = 0;
    int        exit_code = 0;
    char       shader_dir[512];

    memset(pools, 0, sizeof(pools));
    memset(&cpu_ref, 0, sizeof(cpu_ref));
    memset(&gpu, 0, sizeof(gpu));

    for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
        if (zp_arena_init(&pools[p], 1) != 0) {
            fprintf(stderr, "[GPU PROBE] Failed to allocate dma_heap pool %u\n", p);
            for (uint32_t k = 0; k < p; k++) zp_arena_destroy(&pools[k]);
            return 1;
        }
        allocated++;
    }
    /* Separate dma_heap arena holding the CPU reference spectrogram (verification only) */
    if (zp_arena_init(&cpu_ref, 1) != 0) {
        fprintf(stderr, "[GPU PROBE] Failed to allocate CPU reference arena\n");
        for (uint32_t k = 0; k < allocated; k++) zp_arena_destroy(&pools[k]);
        return 1;
    }
    cpu_ref_alloc = 1;

    resolve_shader_dir(shader_dir, sizeof(shader_dir));
    if (zp_gpu_init_pools(&gpu, pools, ZP_PROBE_POOLS, shader_dir) != 0) {
        fprintf(stderr, "[GPU PROBE] zp_gpu_init_pools failed\n");
        exit_code = 1;
        goto cleanup;
    }
    printf("[GPU PROBE] Device: %s | %u pools imported | %u Vulkan lanes (cmd pool/buffer/fence each)\n\n",
           gpu.device_name, ZP_PROBE_POOLS, ZP_MAX_GPU_LANES);

    /* ---------------- Step A: accuracy of fused GPU spillover STFT ---------------- */
    {
        const uint32_t sr = 44100u;
        const double dur = 5.0;
        const size_t num_samples = (size_t)(dur * (double)sr);
        const uint32_t frames = (uint32_t)((num_samples - ZP_FFT_SIZE) / ZP_HOP_SIZE + 1);

        printf("[GPU PROBE] Step A: accuracy, %.0f s synth (%zu samples, %u frames) in Pool 0 Region A\n",
               dur, num_samples, frames);

        /* Synthesize the same audio directly into Pool 0 and the CPU reference arena */
        zp_arena_sync_start(&pools[0], 1);
        zp_wav_synth_chunk(zp_arena_region_a(&pools[0]), 0, num_samples, dur, sr);
        memset(zp_arena_region_d(&pools[0]), 0, (size_t)ZP_BATCH_MAX * ZP_NUM_BINS * sizeof(float));
        zp_arena_sync_end(&pools[0], 1);
        zp_wav_synth_chunk(zp_arena_region_a(&cpu_ref), 0, num_samples, dur, sr);

        double t0 = now_ms();
        int rc = zp_gpu_preprocess_lane(&gpu, 0u, 0u, frames, ZP_WORD_OFF_A, ZP_WORD_OFF_B);
        double t1 = now_ms();
        if (rc == 0) {
            rc = zp_gpu_spillover_fft_lane(&gpu, 0u, 0u, frames, ZP_WORD_OFF_B,
                                           ZP_WORD_OFF_D, ZP_WORD_OFF_E,
                                           ZP_DB_MIN, ZP_DB_MAX, ZP_GPU_SPILL_SCALE);
        }
        double t2 = now_ms();
        if (rc != 0) {
            fprintf(stderr, "[GPU PROBE] Step A GPU dispatch failed rc=%d\n", rc);
            exit_code = 1;
        } else {
            printf("            GPU lane 0: preprocess=%.2f ms, spillover_fft=%.2f ms (scale_norm=%.1f)\n",
                   t1 - t0, t2 - t1, (double)ZP_GPU_SPILL_SCALE);

            double c0 = now_ms();
            zp_ref_preprocess_batch(&cpu_ref, frames);
            zp_ref_fft_batch(&cpu_ref, frames, ZP_NPU_FFT_DIV);
            zp_ref_postprocess_batch(&cpu_ref, frames, ZP_DB_MIN, ZP_DB_MAX, ZP_DB_SCALE);
            double c1 = now_ms();
            printf("            CPU reference: %.2f ms\n            ", c1 - c0);
            gpu_probe_compare_region_d(&pools[0], &cpu_ref, frames);
        }
        printf("\n");
    }

    /* ---------------- Step B: multi-lane scaling ---------------- */
    {
        const size_t samples_1024 = (size_t)(ZP_BATCH_MAX - 1u) * ZP_HOP_SIZE + ZP_FFT_SIZE;
        const double dur = (double)samples_1024 / 44100.0;
        for (uint32_t p = 0; p < ZP_PROBE_POOLS; p++) {
            zp_arena_sync_start(&pools[p], 1);
            zp_wav_synth_chunk(zp_arena_region_a(&pools[p]), 0, samples_1024, dur, 44100u);
            zp_arena_sync_end(&pools[p], 1);
        }
        printf("[GPU PROBE] Step B: %u pools prefilled with %u frames each (%zu samples); %u total batches (preprocess + spillover_fft)\n\n",
               ZP_PROBE_POOLS, ZP_BATCH_MAX, samples_1024, ZP_PROBE_TOTAL_CALLS);

        const uint32_t lane_counts[] = { 1u, 2u, 4u };
        double baseline_ms = 0.0;

        for (size_t c = 0; c < sizeof(lane_counts) / sizeof(lane_counts[0]); c++) {
            uint32_t nl = lane_counts[c];
            printf("[GPU PROBE] %u lane%s (%u batches/lane, %u total)\n",
                   nl, nl > 1 ? "s" : " ", ZP_PROBE_TOTAL_CALLS / nl, ZP_PROBE_TOTAL_CALLS);

            probe_gate_t gate;
            pthread_mutex_init(&gate.mu, NULL);
            pthread_cond_init(&gate.cv, NULL);
            gate.target = nl + 1u;
            gate.count = 0;
            gate.released = 0;
            gate.aborted = 0;

            gpu_probe_job_t jobs[ZP_MAX_GPU_LANES];
            pthread_t tids[ZP_MAX_GPU_LANES];
            uint32_t created = 0;
            memset(jobs, 0, sizeof(jobs));

            for (uint32_t l = 0; l < nl; l++) {
                jobs[l].lane_idx = l;
                jobs[l].num_lanes = nl;
                jobs[l].batches = ZP_PROBE_TOTAL_CALLS / nl;
                jobs[l].gpu = &gpu;
                jobs[l].gate = &gate;
                int prc = pthread_create(&tids[l], NULL, gpu_probe_lane_thread, &jobs[l]);
                if (prc != 0) {
                    fprintf(stderr, "        pthread_create failed for lane %u: %s\n", l, strerror(prc));
                    break;
                }
                created++;
            }
            if (created != nl) {
                pthread_mutex_lock(&gate.mu);
                gate.aborted = 1;
                pthread_mutex_unlock(&gate.mu);
            }

            pthread_mutex_lock(&gate.mu);
            while (gate.count < created) pthread_cond_wait(&gate.cv, &gate.mu);
            double t0 = now_ms();
            gate.released = 1;
            pthread_cond_broadcast(&gate.cv);
            pthread_mutex_unlock(&gate.mu);

            for (uint32_t l = 0; l < created; l++) pthread_join(tids[l], NULL);
            double wall_ms = now_ms() - t0;

            pthread_mutex_destroy(&gate.mu);
            pthread_cond_destroy(&gate.cv);

            int cfg_rc = (created != nl) ? -1 : 0;
            uint32_t total_done = 0;
            for (uint32_t l = 0; l < created; l++) {
                if (jobs[l].rc != 0 && cfg_rc == 0) cfg_rc = jobs[l].rc;
                total_done += jobs[l].done;
            }
            if (cfg_rc != 0) {
                printf("        rc=%d | FAILED after %u/%u batches (%.2f ms)\n\n",
                       cfg_rc, total_done, ZP_PROBE_TOTAL_CALLS, wall_ms);
                exit_code = 1;
                continue;
            }

            if (nl == 1u) baseline_ms = wall_ms;
            double ms_per_batch = wall_ms / (double)ZP_PROBE_TOTAL_CALLS;
            double fps = (wall_ms > 0.0)
                ? ((double)ZP_PROBE_TOTAL_CALLS * (double)ZP_BATCH_MAX * 1000.0 / wall_ms) : 0.0;
            printf("        rc=0 | wall=%.2f ms | %.3f ms/batch | %.1f frames/sec",
                   wall_ms, ms_per_batch, fps);
            if (baseline_ms > 0.0 && wall_ms > 0.0) {
                printf(" | speedup vs 1 lane=%.2fx", baseline_ms / wall_ms);
            }
            printf("\n        per-lane busy:");
            for (uint32_t l = 0; l < created; l++) printf(" L%u=%.2f ms(%u)", l, jobs[l].busy_ms, jobs[l].done);
            printf("\n\n");
        }
    }

    zp_gpu_destroy(&gpu);

cleanup:
    if (cpu_ref_alloc) zp_arena_destroy(&cpu_ref);
    for (uint32_t p = 0; p < allocated; p++) zp_arena_destroy(&pools[p]);
    printf("[GPU PROBE] Done (%s)\n", exit_code == 0 ? "OK" : "failed");
    return exit_code;
}


static void print_timing(const char *label, const run_result_t *r) {
    double fps = (r->total_ms > 0.0) ? ((double)r->total_frames * 1000.0 / r->total_ms) : 0.0;
    double sum_stages = r->cpu_pack_ms + r->gpu_pre_ms + r->npu_fft_ms +
                        r->gpu_fft_ms + r->gpu_post_ms + r->cpu_analyze_ms;
    double overlap = (r->total_ms > 0.0) ? (sum_stages / r->total_ms) : 1.0;

    printf("[%s] %u frames in %.2f ms (%.1f frames/sec) | pools=%u batch=%u..%u peak_in_flight=%u handoffs=%u overlap=%.2fx\n",
           label, r->total_frames, r->total_ms, fps,
           r->num_pools, r->batch_min_used, r->batch_max_used,
           r->peak_in_flight, r->total_handoffs, overlap);
    printf("           stages (sum=%.2f ms): fill=%.2f pre=%.2f npu_fft=%.2f gpu_fft=%.2f post=%.2f analyze=%.2f ms\n",
           sum_stages, r->cpu_pack_ms, r->gpu_pre_ms, r->npu_fft_ms,
           r->gpu_fft_ms, r->gpu_post_ms, r->cpu_analyze_ms);
    if (r->is_scheduler) {
        printf("[SCHED]    npu_batches=%u gpu_steals=%u | peak_lanes: NPU=%u/%u GPU=%u/%u | pool_latency: p50=%.2f p95=%.2f p99=%.2f ms\n",
               r->npu_batches, r->gpu_steals,
               r->peak_npu_lanes, r->max_npu_lanes,
               r->peak_gpu_lanes, r->max_gpu_lanes,
               r->lat_p50_ms, r->lat_p95_ms, r->lat_p99_ms);
    }
}

static void usage(const char *prog) {
    printf("Usage: %s [input.wav | --synth [seconds]] [options]\n"
           "  --synth [sec]          Synthesize audio directly into pools (default 5.0 s at 44.1 kHz)\n"
           "  --pools N              Number of persistent 16 MB dma_heap pools (default %u, 1..%u)\n"
           "  --batch N              Frames per pool batch (default %u, 1..%u)\n"
           "  --npu-lanes K          Max concurrent Hexagon NPU lanes (default %u, 1..%u)\n"
           "  --gpu-lanes M          Max concurrent Adreno GPU lanes (default 2, 1..%u)\n"
           "  --no-spillover         Disable GPU work-stealing from Q_FFT (A/B comparison)\n"
           "  --auto-batch           Enable adaptive batch sizing between min-batch and max-batch\n"
           "  --min-batch N          Minimum auto-batch size (power of 2 in 16..1024, default 64)\n"
           "  --max-batch N          Maximum auto-batch size (power of 2 in 16..1024, default 1024)\n"
           "  --target-latency-ms F  Target per-pool latency in ms (default 12.0)\n"
           "  -o <prefix>            Output prefix for <prefix>.ppm and <prefix>_events.csv\n"
           "  --cpu-only             Run full STFT pipeline on CPU (no dma_heap/GPU/NPU)\n"
           "  --benchmark            Run both ZeroPool (GPU+NPU) and CPU-only and compare\n"
           "  --calibrate            Calibrate NPU benchmark_fft1024 on 440/1000/4000 Hz tones\n"
           "  --probe-npu-lanes      Phase 4 M1: probe 1/2/4 concurrent NPU lanes (thr=1 vs thr=2)\n"
           "  --probe-gpu-lanes      Phase 4 M2: verify GPU spillover STFT + probe 1/2/4 Vulkan lanes\n",
           prog, ZP_DEFAULT_POOLS, ZP_MAX_POOLS, ZP_BATCH_MAX, ZP_BATCH_MAX,
           ZP_MAX_NPU_LANES, ZP_MAX_NPU_LANES, ZP_MAX_GPU_LANES);
}

int main(int argc, char **argv) {
    const char *wav_path = NULL;
    const char *out_prefix = "zeropool_out";
    double synth_sec = 5.0;
    zp_sched_config_t sched_cfg;
    zp_sched_config_defaults(&sched_cfg);
    int cpu_only = 0;
    int benchmark = 0;
    int calibrate = 0;
    int probe_lanes = 0;
    int probe_gpu_lanes = 0;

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
        } else if (strcmp(argv[i], "--probe-npu-lanes") == 0) {
            probe_lanes = 1;
        } else if (strcmp(argv[i], "--probe-gpu-lanes") == 0) {
            probe_gpu_lanes = 1;
        } else if (strcmp(argv[i], "--no-spillover") == 0) {
            sched_cfg.no_spillover = 1;
        } else if (strcmp(argv[i], "--auto-batch") == 0) {
            sched_cfg.auto_batch = 1;
        } else if (strcmp(argv[i], "--pools") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_MAX_POOLS) v = (int)ZP_MAX_POOLS;
            sched_cfg.num_pools = (uint32_t)v;
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_BATCH_MAX) v = (int)ZP_BATCH_MAX;
            sched_cfg.batch_size = (uint32_t)v;
            sched_cfg.batch_explicit = 1;
        } else if (strcmp(argv[i], "--npu-lanes") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_MAX_NPU_LANES) v = (int)ZP_MAX_NPU_LANES;
            sched_cfg.max_npu_lanes = (uint32_t)v;
        } else if (strcmp(argv[i], "--gpu-lanes") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)ZP_MAX_GPU_LANES) v = (int)ZP_MAX_GPU_LANES;
            sched_cfg.max_gpu_lanes = (uint32_t)v;
        } else if (strcmp(argv[i], "--min-batch") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 16) v = 16;
            sched_cfg.min_batch = zp_sched_clamp_pow2((uint32_t)v, 16u, ZP_BATCH_MAX);
        } else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 16) v = 16;
            sched_cfg.max_batch = zp_sched_clamp_pow2((uint32_t)v, 16u, ZP_BATCH_MAX);
        } else if (strcmp(argv[i], "--target-latency-ms") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (v > 0.1) sched_cfg.target_latency_ms = v;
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

    if (sched_cfg.max_batch < sched_cfg.min_batch) {
        sched_cfg.max_batch = sched_cfg.min_batch;
    }

    if (calibrate) {
        return run_calibrate();
    }
    if (probe_lanes) {
        return run_probe_npu_lanes();
    }
    if (probe_gpu_lanes) {
        return run_probe_gpu_lanes();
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
        printf("\n=== Benchmark: ZeroPool Phase 4 (%u pools, NPU=%u GPU=%u, %s) vs CPU-only ===\n",
               sched_cfg.num_pools, sched_cfg.max_npu_lanes, sched_cfg.max_gpu_lanes,
               sched_cfg.auto_batch ? "auto-batch" : "fixed-batch");
        if (run_pipeline(&src, 0, &sched_cfg, out_prefix, 1, &r_zp) != 0) {
            fprintf(stderr, "[BENCH] ZeroPool hardware run failed\n");
            zp_wav_free(&wav_audio);
            return 1;
        }
        zp_sched_config_t cpu_cfg = sched_cfg;
        cpu_cfg.num_pools = 1u;
        if (run_pipeline(&src, 1, &cpu_cfg, NULL, 1, &r_cpu) != 0) {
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
        if (run_pipeline(&src, cpu_only, &sched_cfg, out_prefix, 0, &r) != 0) {
            zp_wav_free(&wav_audio);
            return 1;
        }
        print_timing(cpu_only ? "CPU-ONLY" : "ZEROPOOL", &r);
    }

    zp_wav_free(&wav_audio);
    return 0;
}
