#ifndef ZP_GPU_H
#define ZP_GPU_H

#include "zp_arena.h"
#include <stdint.h>
#include <vulkan/vulkan.h>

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
    VkCommandPool         cmd_pool;
    VkCommandBuffer       cmd_buf;
    VkFence               fence;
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

int zp_gpu_preprocess(zp_gpu_t *gpu, uint32_t num_frames,
                      uint32_t in_offset_words, uint32_t out_offset_words);

int zp_gpu_postprocess(zp_gpu_t *gpu, uint32_t num_frames,
                       uint32_t in_offset_words, uint32_t power_offset_words,
                       uint32_t rgb_offset_words,
                       float db_min, float db_max, float scale_norm);

#endif /* ZP_GPU_H */
