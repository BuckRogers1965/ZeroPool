#include "zp_wav.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int zp_wav_load(const char *path, zp_audio_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[WAV] Cannot open %s\n", path);
        return -1;
    }

    uint8_t riff[12];
    if (fread(riff, 1, 12, f) != 12 ||
        memcmp(riff, "RIFF", 4) != 0 ||
        memcmp(riff + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "[WAV] Not a valid RIFF/WAVE file: %s\n", path);
        fclose(f);
        return -1;
    }

    uint16_t audio_fmt = 0, channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    int got_fmt = 0;

    while (!feof(f)) {
        uint8_t hdr[8];
        if (fread(hdr, 1, 8, f) != 8) break;
        uint32_t chunk_sz = rd_u32(hdr + 4);

        if (memcmp(hdr, "fmt ", 4) == 0) {
            if (chunk_sz < 16) { fclose(f); return -1; }
            uint8_t fmt[16];
            if (fread(fmt, 1, 16, f) != 16) { fclose(f); return -1; }
            audio_fmt       = rd_u16(fmt + 0);
            channels        = rd_u16(fmt + 2);
            sample_rate     = rd_u32(fmt + 4);
            bits_per_sample = rd_u16(fmt + 14);
            got_fmt = 1;
            if (chunk_sz > 16) {
                fseek(f, (long)(chunk_sz - 16), SEEK_CUR);
            }
        } else if (memcmp(hdr, "data", 4) == 0) {
            if (!got_fmt || audio_fmt != 1 || bits_per_sample != 16 || (channels != 1 && channels != 2)) {
                fprintf(stderr, "[WAV] Unsupported format (need 16-bit PCM mono/stereo, got fmt=%u ch=%u bits=%u)\n",
                        audio_fmt, channels, bits_per_sample);
                fclose(f);
                return -1;
            }
            size_t total_frames = chunk_sz / (size_t)(channels * 2u);
            int16_t *mono = (int16_t *)malloc(total_frames * sizeof(int16_t));
            if (!mono) { fclose(f); return -1; }

            if (channels == 1) {
                size_t got = fread(mono, sizeof(int16_t), total_frames, f);
                total_frames = got;
            } else {
                int16_t *raw = (int16_t *)malloc(total_frames * 2 * sizeof(int16_t));
                if (!raw) { free(mono); fclose(f); return -1; }
                size_t got = fread(raw, sizeof(int16_t) * 2, total_frames, f);
                total_frames = got;
                for (size_t i = 0; i < total_frames; i++) {
                    int32_t avg = ((int32_t)raw[2 * i] + (int32_t)raw[2 * i + 1]) / 2;
                    mono[i] = (int16_t)avg;
                }
                free(raw);
            }

            fclose(f);
            out->samples = mono;
            out->num_samples = total_frames;
            out->sample_rate = sample_rate;
            return 0;
        } else {
            long skip = (long)chunk_sz + (long)(chunk_sz & 1u);
            if (fseek(f, skip, SEEK_CUR) != 0) break;
        }
    }

    fprintf(stderr, "[WAV] Missing data chunk in %s\n", path);
    fclose(f);
    return -1;
}

static inline uint32_t sample_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

void zp_wav_synth_chunk(int16_t *dst, size_t start_sample, size_t num_samples,
                        double total_duration_sec, uint32_t sample_rate) {
    if (!dst || num_samples == 0) return;
    if (total_duration_sec <= 0.1) total_duration_sec = 5.0;
    if (sample_rate == 0) sample_rate = 44100;

    const double f0 = 500.0;
    const double f1 = 8000.0;
    const double k_chirp = (f1 - f0) / total_duration_sec;
    const double inv_sr = 1.0 / (double)sample_rate;

    for (size_t k = 0; k < num_samples; k++) {
        size_t i = start_sample + k;
        double t = (double)i * inv_sr;

        /* Harmonic tones: 440 Hz (A4) + 880 Hz (2nd harmonic) + 1000 Hz reference tone */
        double s = 0.0;
        s += 5500.0 * sin(2.0 * M_PI * 440.0 * t);
        s += 2200.0 * sin(2.0 * M_PI * 880.0 * t);
        if (fmod(t, 2.0) < 1.2) {
            s += 4500.0 * sin(2.0 * M_PI * 1000.0 * t);
        }

        /* Rising linear chirp from 500 Hz to 8000 Hz */
        double chirp_phase = 2.0 * M_PI * (f0 * t + 0.5 * k_chirp * t * t);
        s += 3200.0 * sin(chirp_phase);

        /* Percussive broadband transient bursts every 1.0 s (at t = 0.75, 1.75, ...) */
        double t_mod = fmod(t + 0.25, 1.0);
        if (t >= 0.5 && t_mod < 0.045) {
            double env = exp(-t_mod * 95.0);
            uint32_t h1 = sample_hash((uint32_t)i * 2u + 0x13579BDFu);
            double nval = ((double)(int32_t)h1 / 2147483648.0);
            s += 14000.0 * env * (0.65 * nval + 0.35 * sin(2.0 * M_PI * 2400.0 * t_mod));
        }

        /* Gentle background noise floor */
        uint32_t h2 = sample_hash((uint32_t)i * 2u + 0x9E3779B9u);
        double noise = ((double)(int32_t)h2 / 2147483648.0) * 140.0;
        s += noise;

        if (s > 32767.0) s = 32767.0;
        if (s < -32767.0) s = -32767.0;
        dst[k] = (int16_t)lrint(s);
    }
}

int zp_wav_synth(double duration_sec, uint32_t sample_rate, zp_audio_t *out) {
    memset(out, 0, sizeof(*out));
    if (duration_sec <= 0.1) duration_sec = 5.0;
    if (sample_rate == 0) sample_rate = 44100;

    size_t n = (size_t)(duration_sec * (double)sample_rate);
    int16_t *buf = (int16_t *)malloc(n * sizeof(int16_t));
    if (!buf) return -1;

    zp_wav_synth_chunk(buf, 0, n, duration_sec, sample_rate);

    out->samples = buf;
    out->num_samples = n;
    out->sample_rate = sample_rate;
    return 0;
}

void zp_wav_free(zp_audio_t *audio) {
    if (!audio) return;
    free(audio->samples);
    audio->samples = NULL;
    audio->num_samples = 0;
    audio->sample_rate = 0;
}
