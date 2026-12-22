#ifndef ZP_WAV_H
#define ZP_WAV_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int16_t *samples;
    size_t   num_samples;
    uint32_t sample_rate;
} zp_audio_t;

int  zp_wav_load(const char *path, zp_audio_t *out);
void zp_wav_synth_chunk(int16_t *dst, size_t start_sample, size_t num_samples,
                        double total_duration_sec, uint32_t sample_rate);
int  zp_wav_synth(double duration_sec, uint32_t sample_rate, zp_audio_t *out);
void zp_wav_free(zp_audio_t *audio);

#endif /* ZP_WAV_H */
