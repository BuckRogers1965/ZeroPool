#define _GNU_SOURCE
#include "zp_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint32_t num_frames;
    uint32_t in_offset_words;
    uint32_t out_offset_words;
} pre_push_t;

typedef struct {
    uint32_t num_frames;
    uint32_t in_offset_words;
    uint32_t power_offset_words;
    uint32_t rgb_offset_words;
    float    db_min;
    float    db_max;
    float    scale_norm;
} post_push_t;

static int load_shader_module(VkDevice device, const char *path, VkShaderModule *out_mod) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[GPU] Cannot open shader: %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long len = ftell(f);
    if (len <= 0 || (len % 4) != 0) { fclose(f); return -1; }
    rewind(f);

    uint32_t *code = (uint32_t *)malloc((size_t)len);
    if (!code) { fclose(f); return -1; }
    if (fread(code, 1, (size_t)len, f) != (size_t)len) {
        free(code);
        fclose(f);
        return -1;
    }
    fclose(f);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)len,
        .pCode = code,
    };
    VkResult res = vkCreateShaderModule(device, &smci, NULL, out_mod);
    free(code);
    return (res == VK_SUCCESS) ? 0 : -1;
}

static int create_compute_pipeline(VkDevice device, VkDescriptorSetLayout dsl,
                                   const char *spv_path, uint32_t push_size,
                                   VkPipelineLayout *out_layout, VkPipeline *out_pipe) {
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_size,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    if (vkCreatePipelineLayout(device, &plci, NULL, out_layout) != VK_SUCCESS) {
        return -1;
    }

    VkShaderModule mod = VK_NULL_HANDLE;
    if (load_shader_module(device, spv_path, &mod) != 0) {
        return -2;
    }

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = *out_layout,
    };
    VkResult res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    vkDestroyShaderModule(device, mod, NULL);
    return (res == VK_SUCCESS) ? 0 : -3;
}

int zp_gpu_init_pools(zp_gpu_t *gpu, const zp_arena_t *pools, uint32_t num_pools,
                      const char *shader_dir) {
    memset(gpu, 0, sizeof(*gpu));
    if (!pools || num_pools == 0 || num_pools > ZP_MAX_POOLS) {
        fprintf(stderr, "[GPU] Invalid pool count: %u (max %u)\n", num_pools, ZP_MAX_POOLS);
        return -1;
    }
    for (uint32_t p = 0; p < num_pools; p++) {
        if (!pools[p].is_dma_heap || pools[p].fd < 0) {
            fprintf(stderr, "[GPU] Pool %u requires a dma_heap-backed arena\n", p);
            return -1;
        }
    }
    gpu->num_pools = num_pools;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ZeroPoolPhase3",
        .apiVersion = VK_API_VERSION_1_2,
    };
    const char *inst_exts[] = { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = inst_exts,
    };
    if (vkCreateInstance(&ici, NULL, &gpu->instance) != VK_SUCCESS) {
        fprintf(stderr, "[GPU] vkCreateInstance failed\n");
        return -1;
    }

    uint32_t gpu_count = 1;
    VkResult er = vkEnumeratePhysicalDevices(gpu->instance, &gpu_count, &gpu->phys_dev);
    if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || gpu_count == 0) {
        fprintf(stderr, "[GPU] No Vulkan physical device found\n");
        zp_gpu_destroy(gpu);
        return -2;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu->phys_dev, &props);
    snprintf(gpu->device_name, sizeof(gpu->device_name), "%s", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *dev_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = dev_exts,
    };
    if (vkCreateDevice(gpu->phys_dev, &dci, NULL, &gpu->device) != VK_SUCCESS) {
        fprintf(stderr, "[GPU] vkCreateDevice failed\n");
        zp_gpu_destroy(gpu);
        return -3;
    }
    vkGetDeviceQueue(gpu->device, 0, 0, &gpu->queue);

    PFN_vkGetMemoryFdPropertiesKHR fnGetFdProps =
        (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(gpu->device, "vkGetMemoryFdPropertiesKHR");
    if (!fnGetFdProps) {
        fprintf(stderr, "[GPU] vkGetMemoryFdPropertiesKHR symbol missing\n");
        zp_gpu_destroy(gpu);
        return -4;
    }

    for (uint32_t p = 0; p < num_pools; p++) {
        VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
        if (fnGetFdProps(gpu->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                         pools[p].fd, &fd_props) != VK_SUCCESS) {
            fprintf(stderr, "[GPU] vkGetMemoryFdPropertiesKHR failed on pool %u\n", p);
            zp_gpu_destroy(gpu);
            return -4;
        }

        uint32_t mem_type = 0;
        for (uint32_t i = 0; i < 32; i++) {
            if (fd_props.memoryTypeBits & (1u << i)) { mem_type = i; break; }
        }

        int dup_fd = dup(pools[p].fd);
        if (dup_fd < 0) {
            zp_gpu_destroy(gpu);
            return -5;
        }
        VkImportMemoryFdInfoKHR import_info = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            .fd = dup_fd,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &import_info,
            .allocationSize = pools[p].size,
            .memoryTypeIndex = mem_type,
        };
        if (vkAllocateMemory(gpu->device, &mai, NULL, &gpu->memories[p]) != VK_SUCCESS) {
            close(dup_fd);
            fprintf(stderr, "[GPU] vkAllocateMemory (dma_buf import) failed on pool %u\n", p);
            zp_gpu_destroy(gpu);
            return -6;
        }

        VkExternalMemoryBufferCreateInfo ext_buf = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &ext_buf,
            .size = pools[p].size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(gpu->device, &bci, NULL, &gpu->buffers[p]) != VK_SUCCESS ||
            vkBindBufferMemory(gpu->device, gpu->buffers[p], gpu->memories[p], 0) != VK_SUCCESS) {
            fprintf(stderr, "[GPU] vkCreateBuffer/vkBindBufferMemory failed on pool %u\n", p);
            zp_gpu_destroy(gpu);
            return -7;
        }
    }

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    if (vkCreateDescriptorSetLayout(gpu->device, &dslci, NULL, &gpu->desc_layout) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -8;
    }

    char pre_path[512], post_path[512];
    snprintf(pre_path, sizeof(pre_path), "%s/stft_preprocess.spv", shader_dir);
    snprintf(post_path, sizeof(post_path), "%s/stft_postprocess.spv", shader_dir);

    if (create_compute_pipeline(gpu->device, gpu->desc_layout, pre_path,
                                sizeof(pre_push_t), &gpu->pre_layout, &gpu->pre_pipeline) != 0) {
        fprintf(stderr, "[GPU] Failed to create preprocess pipeline from %s\n", pre_path);
        zp_gpu_destroy(gpu);
        return -9;
    }
    if (create_compute_pipeline(gpu->device, gpu->desc_layout, post_path,
                                sizeof(post_push_t), &gpu->post_layout, &gpu->post_pipeline) != 0) {
        fprintf(stderr, "[GPU] Failed to create postprocess pipeline from %s\n", post_path);
        zp_gpu_destroy(gpu);
        return -10;
    }

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = ZP_MAX_POOLS,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = ZP_MAX_POOLS,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    if (vkCreateDescriptorPool(gpu->device, &dpci, NULL, &gpu->desc_pool) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -11;
    }

    VkDescriptorSetLayout layouts[ZP_MAX_POOLS];
    for (uint32_t p = 0; p < num_pools; p++) {
        layouts[p] = gpu->desc_layout;
    }
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = gpu->desc_pool,
        .descriptorSetCount = num_pools,
        .pSetLayouts = layouts,
    };
    if (vkAllocateDescriptorSets(gpu->device, &dsai, gpu->desc_sets) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -12;
    }

    for (uint32_t p = 0; p < num_pools; p++) {
        VkDescriptorBufferInfo dbi = {
            .buffer = gpu->buffers[p],
            .offset = 0,
            .range = pools[p].size,
        };
        VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = gpu->desc_sets[p],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi,
        };
        vkUpdateDescriptorSets(gpu->device, 1, &wds, 0, NULL);
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    if (vkCreateCommandPool(gpu->device, &cpci, NULL, &gpu->cmd_pool) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -13;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = gpu->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(gpu->device, &cbai, &gpu->cmd_buf) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -14;
    }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(gpu->device, &fci, NULL, &gpu->fence) != VK_SUCCESS) {
        zp_gpu_destroy(gpu);
        return -15;
    }

    gpu->initialized = 1;
    return 0;
}

int zp_gpu_init(zp_gpu_t *gpu, const zp_arena_t *arena, const char *shader_dir) {
    return zp_gpu_init_pools(gpu, arena, 1u, shader_dir);
}

static int submit_and_wait(zp_gpu_t *gpu) {
    vkResetFences(gpu->device, 1, &gpu->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &gpu->cmd_buf,
    };
    if (vkQueueSubmit(gpu->queue, 1, &si, gpu->fence) != VK_SUCCESS) {
        return -1;
    }
    if (vkWaitForFences(gpu->device, 1, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return -2;
    }
    return 0;
}

int zp_gpu_preprocess_pool(zp_gpu_t *gpu, uint32_t pool_idx, uint32_t num_frames,
                           uint32_t in_offset_words, uint32_t out_offset_words) {
    if (!gpu || !gpu->initialized || num_frames == 0 || pool_idx >= gpu->num_pools) return -1;

    pre_push_t pc = {
        .num_frames = num_frames,
        .in_offset_words = in_offset_words,
        .out_offset_words = out_offset_words,
    };

    vkResetCommandBuffer(gpu->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(gpu->cmd_buf, &cbbi);
    vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pre_pipeline);
    vkCmdBindDescriptorSets(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            gpu->pre_layout, 0, 1, &gpu->desc_sets[pool_idx], 0, NULL);
    vkCmdPushConstants(gpu->cmd_buf, gpu->pre_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(gpu->cmd_buf, num_frames, 1, 1);
    vkEndCommandBuffer(gpu->cmd_buf);

    return submit_and_wait(gpu);
}

int zp_gpu_postprocess_pool(zp_gpu_t *gpu, uint32_t pool_idx, uint32_t num_frames,
                            uint32_t in_offset_words, uint32_t power_offset_words,
                            uint32_t rgb_offset_words,
                            float db_min, float db_max, float scale_norm) {
    if (!gpu || !gpu->initialized || num_frames == 0 || pool_idx >= gpu->num_pools) return -1;

    post_push_t pc = {
        .num_frames = num_frames,
        .in_offset_words = in_offset_words,
        .power_offset_words = power_offset_words,
        .rgb_offset_words = rgb_offset_words,
        .db_min = db_min,
        .db_max = db_max,
        .scale_norm = scale_norm,
    };

    vkResetCommandBuffer(gpu->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(gpu->cmd_buf, &cbbi);
    vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->post_pipeline);
    vkCmdBindDescriptorSets(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            gpu->post_layout, 0, 1, &gpu->desc_sets[pool_idx], 0, NULL);
    vkCmdPushConstants(gpu->cmd_buf, gpu->post_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(gpu->cmd_buf, ZP_NUM_BINS / 4u, 1, 1);
    vkEndCommandBuffer(gpu->cmd_buf);

    return submit_and_wait(gpu);
}

int zp_gpu_preprocess(zp_gpu_t *gpu, uint32_t num_frames,
                      uint32_t in_offset_words, uint32_t out_offset_words) {
    return zp_gpu_preprocess_pool(gpu, 0u, num_frames, in_offset_words, out_offset_words);
}

int zp_gpu_postprocess(zp_gpu_t *gpu, uint32_t num_frames,
                       uint32_t in_offset_words, uint32_t power_offset_words,
                       uint32_t rgb_offset_words,
                       float db_min, float db_max, float scale_norm) {
    return zp_gpu_postprocess_pool(gpu, 0u, num_frames, in_offset_words, power_offset_words,
                                   rgb_offset_words, db_min, db_max, scale_norm);
}

void zp_gpu_destroy(zp_gpu_t *gpu) {
    if (!gpu) return;
    if (gpu->device) {
        vkDeviceWaitIdle(gpu->device);
        if (gpu->fence)         vkDestroyFence(gpu->device, gpu->fence, NULL);
        if (gpu->cmd_pool)      vkDestroyCommandPool(gpu->device, gpu->cmd_pool, NULL);
        if (gpu->desc_pool)     vkDestroyDescriptorPool(gpu->device, gpu->desc_pool, NULL);
        if (gpu->post_pipeline) vkDestroyPipeline(gpu->device, gpu->post_pipeline, NULL);
        if (gpu->post_layout)   vkDestroyPipelineLayout(gpu->device, gpu->post_layout, NULL);
        if (gpu->pre_pipeline)  vkDestroyPipeline(gpu->device, gpu->pre_pipeline, NULL);
        if (gpu->pre_layout)    vkDestroyPipelineLayout(gpu->device, gpu->pre_layout, NULL);
        if (gpu->desc_layout)   vkDestroyDescriptorSetLayout(gpu->device, gpu->desc_layout, NULL);
        for (uint32_t p = 0; p < ZP_MAX_POOLS; p++) {
            if (gpu->buffers[p])  vkDestroyBuffer(gpu->device, gpu->buffers[p], NULL);
            if (gpu->memories[p]) vkFreeMemory(gpu->device, gpu->memories[p], NULL);
        }
        vkDestroyDevice(gpu->device, NULL);
    }
    if (gpu->instance) {
        vkDestroyInstance(gpu->instance, NULL);
    }
    memset(gpu, 0, sizeof(*gpu));
}
