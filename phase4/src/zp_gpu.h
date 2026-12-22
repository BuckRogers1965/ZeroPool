#ifndef ZP_GPU_H
#define ZP_GPU_H

#include "zp_arena.h"
#include <stdint.h>
#include <pthread.h>
#include <vulkan/vulkan.h>

/* Phase 4: independent Vulkan execution lanes (one command pool/buffer/fence each) */
#define ZP_MAX_GPU_LANES 4u

typedef struct {
    VkCommandPool   cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence         fence;
} zp_gpu_lane_t;

typedef struct {
    VkInstance            instance;
    VkPhysicalDevice      phys_dev;
    VkDevice              device;
    VkQueue               queue;
    uint32_t              num_pools;
    VkDeviceMemory        memories[ZP_MAX_POOLS];
    VkBuffer              buffers[ZP_MAX_POOLS];
    VkDescriptorSetLayout desc_layout;
    VkDescriptorPool      desc_pool;
    VkDescriptorSet       desc_sets[ZP_MAX_POOLS];
    VkPipelineLayout      pre_layout;
    VkPipeline            pre_pipeline;
    VkPipelineLayout      post_layout;
    VkPipeline            post_pipeline;
    VkPipelineLayout      spillover_layout;
    VkPipeline            spillover_pipe;
    zp_gpu_lane_t         lanes[ZP_MAX_GPU_LANES];
    pthread_mutex_t       queue_mu;       /* guards vkQueueSubmit only */
    int                   queue_mu_init;
    char                  device_name[256];
    int                   initialized;
} zp_gpu_t;

int  zp_gpu_init_pools(zp_gpu_t *gpu, const zp_arena_t *pools, uint32_t num_pools,
                       const char *shader_dir);
int  zp_gpu_init(zp_gpu_t *gpu, const zp_arena_t *arena, const char *shader_dir);
void zp_gpu_destroy(zp_gpu_t *gpu);

int zp_gpu_preprocess_pool(zp_gpu_t *gpu, uint32_t pool_idx, uint32_t num_frames,
                           uint32_t in_offset_words, uint32_t out_offset_words);

int zp_gpu_postprocess_pool(zp_gpu_t *gpu, uint32_t pool_idx, uint32_t num_frames,
                            uint32_t in_offset_words, uint32_t power_offset_words,
                            uint32_t rgb_offset_words,
                            float db_min, float db_max, float scale_norm);

/* Phase 4 lane-indexed helpers. Each lane_idx (0..ZP_MAX_GPU_LANES-1) must be used
 * by at most one thread at a time; different lanes may run concurrently. */
int zp_gpu_preprocess_lane(zp_gpu_t *gpu, uint32_t lane_idx, uint32_t pool_idx,
                           uint32_t num_frames, uint32_t in_off_words, uint32_t out_off_words);

int zp_gpu_postprocess_lane(zp_gpu_t *gpu, uint32_t lane_idx, uint32_t pool_idx,
                            uint32_t num_frames, uint32_t in_off_words,
                            uint32_t power_off_words, uint32_t rgb_off_words,
                            float db_min, float db_max, float scale_norm);

/* Fused GPU STFT spillover: Region B (uint8) -> 1024-pt forward FFT -> Region D/E. */
int zp_gpu_spillover_fft_lane(zp_gpu_t *gpu, uint32_t lane_idx, uint32_t pool_idx,
                              uint32_t num_frames, uint32_t in_off_words,
                              uint32_t power_off_words, uint32_t rgb_off_words,
                              float db_min, float db_max, float scale_norm);

int zp_gpu_preprocess(zp_gpu_t *gpu, uint32_t num_frames,
                      uint32_t in_offset_words, uint32_t out_offset_words);

int zp_gpu_postprocess(zp_gpu_t *gpu, uint32_t num_frames,
                       uint32_t in_offset_words, uint32_t power_offset_words,
                       uint32_t rgb_offset_words,
                       float db_min, float db_max, float scale_norm);

#endif /* ZP_GPU_H */
