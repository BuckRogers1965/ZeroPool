#define _GNU_SOURCE
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <misc/fastrpc.h>
#include <shaderc/shaderc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#define ARENA_SIZE (4 * 1024 * 1024)
#define NUM_ELEMENTS 1024
static const char *SCALE_GLSL =
    "#version 450\n"
    "layout(local_size_x = 64) in;\n"
    "layout(std430, binding = 0) buffer Arena { int data[]; };\n"
    "layout(push_constant) uniform PC { uint base_idx; uint count; int mult; } pc;\n"
    "void main() {\n"
    "    uint i = gl_GlobalInvocationID.x;\n"
    "    if (i < pc.count) data[pc.base_idx + i] *= pc.mult;\n"
    "}\n";
typedef struct {
    int dmabuf_fd;
    size_t total_size;
    void *cpu_base;
    uint64_t npu_dsp_vaddr;
    VkInstance vk_inst;
    VkPhysicalDevice vk_phys;
    VkDevice vk_dev;
    VkQueue vk_queue;
    uint32_t queue_family;
    VkDeviceMemory vk_mem;
    VkBuffer vk_buf;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipe_layout;
    VkPipeline pipeline;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
} ComputeArena;
typedef struct {
    ComputeArena *arena;
    size_t byte_offset;
    uint32_t element_count;
} TensorView;
static void die(const char *msg) {
    perror(msg);
    exit(EXIT_FAILURE);
}
static void arena_cpu_sync(int dmabuf_fd, uint64_t flags) {
    struct dma_buf_sync sync = {.flags = flags};
    if (ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync) < 0)
        die("DMA_BUF_IOCTL_SYNC failed");
}
static void arena_init_dmabuf(ComputeArena *a, size_t size) {
    int heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap_fd < 0)
        die("open /dev/dma_heap/system");
    struct dma_heap_allocation_data alloc = {
        .len = size,
        .fd_flags = O_RDWR | O_CLOEXEC,
        .heap_flags = 0,
    };
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0)
        die("DMA_HEAP_IOCTL_ALLOC");
    close(heap_fd);
    a->dmabuf_fd = alloc.fd;
    a->total_size = size;
    a->cpu_base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, a->dmabuf_fd, 0);
    if (a->cpu_base == MAP_FAILED)
        die("mmap dmabuf");
    printf("[HAL] Allocated %zu MB dma_heap slab (fd=%d, cpu_vaddr=%p)\n", size / (1024 * 1024),
           a->dmabuf_fd, a->cpu_base);
}
static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t filter, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        if ((filter & (1 << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    fprintf(stderr, "No compatible Vulkan memory type found\n");
    exit(EXIT_FAILURE);
}
static void arena_bind_adreno_gpu(ComputeArena *a) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &a->vk_inst) != VK_SUCCESS)
        die("vkCreateInstance");
    uint32_t dev_count = 1;
    vkEnumeratePhysicalDevices(a->vk_inst, &dev_count, &a->vk_phys);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(a->vk_phys, &props);
    printf("[GPU] Vulkan Physical Device: %s\n", props.deviceName);
    a->queue_family = 0;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = a->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = exts,
    };
    if (vkCreateDevice(a->vk_phys, &dci, NULL, &a->vk_dev) != VK_SUCCESS)
        die("vkCreateDevice");
    vkGetDeviceQueue(a->vk_dev, a->queue_family, 0, &a->vk_queue);
    VkExternalMemoryBufferCreateInfo ext_buf = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_buf,
        .size = a->total_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    vkCreateBuffer(a->vk_dev, &bci, NULL, &a->vk_buf);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(a->vk_dev, a->vk_buf, &req);
    int import_fd = dup(a->dmabuf_fd);
    VkImportMemoryFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = import_fd,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = req.size,
        .memoryTypeIndex =
            find_mem_type(a->vk_phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    if (vkAllocateMemory(a->vk_dev, &mai, NULL, &a->vk_mem) != VK_SUCCESS)
        die("vkAllocateMemory");
    vkBindBufferMemory(a->vk_dev, a->vk_buf, a->vk_mem, 0);
    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    shaderc_compilation_result_t res =
        shaderc_compile_into_spv(compiler, SCALE_GLSL, strlen(SCALE_GLSL),
                                 shaderc_glsl_compute_shader, "scale.comp", "main", NULL);
    if (shaderc_result_get_compilation_status(res) != shaderc_compilation_status_success) {
        fprintf(stderr, "SPIR-V compile error: %s\n", shaderc_result_get_error_message(res));
        exit(EXIT_FAILURE);
    }
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = shaderc_result_get_length(res),
        .pCode = (const uint32_t *)shaderc_result_get_bytes(res),
    };
    VkShaderModule shader;
    vkCreateShaderModule(a->vk_dev, &smci, NULL, &shader);
    shaderc_result_release(res);
    shaderc_compiler_release(compiler);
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
    vkCreateDescriptorSetLayout(a->vk_dev, &dslci, NULL, &a->dsl);
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(uint32_t) * 2 + sizeof(int32_t),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    vkCreatePipelineLayout(a->vk_dev, &plci, NULL, &a->pipe_layout);
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = shader,
                .pName = "main",
            },
        .layout = a->pipe_layout,
    };
    vkCreateComputePipelines(a->vk_dev, VK_NULL_HANDLE, 1, &cpci, NULL, &a->pipeline);
    vkDestroyShaderModule(a->vk_dev, shader, NULL);
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    vkCreateDescriptorPool(a->vk_dev, &dpci, NULL, &a->desc_pool);
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &a->dsl,
    };
    vkAllocateDescriptorSets(a->vk_dev, &dsai, &a->desc_set);
    VkDescriptorBufferInfo dbi = {
        .buffer = a->vk_buf,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->desc_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(a->vk_dev, 1, &wds, 0, NULL);
    VkCommandPoolCreateInfo cmd_pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = a->queue_family,
    };
    vkCreateCommandPool(a->vk_dev, &cmd_pci, NULL, &a->cmd_pool);
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    vkAllocateCommandBuffers(a->vk_dev, &cbai, &a->cmd_buf);
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(a->vk_dev, &fci, NULL, &a->fence);
    printf("[GPU] Imported dmabuf_fd=%d & bound full arena descriptor once at startup\n",
           a->dmabuf_fd);
}
static int arena_bind_hexagon_npu(ComputeArena *a) {
    int cdsp_fd = open("/dev/fastrpc-cdsp", O_RDWR | O_CLOEXEC);
    if (cdsp_fd < 0) {
        perror("[NPU] open /dev/fastrpc-cdsp");
        return -1;
    }
    if (ioctl(cdsp_fd, FASTRPC_IOCTL_INIT_ATTACH, NULL) < 0) {
        perror("[NPU] FASTRPC_IOCTL_INIT_ATTACH");
        close(cdsp_fd);
        return -1;
    }

    struct fastrpc_mem_map map = {
        .fd = a->dmabuf_fd,
        .offset = 0,
        .flags = FASTRPC_MAP_FD,
        .attrs = 0,
        .vaddrin = 0,
        .length = a->total_size,
    };
    if (ioctl(cdsp_fd, FASTRPC_IOCTL_MEM_MAP, &map) < 0) {
        perror("[NPU] FASTRPC_IOCTL_MEM_MAP");
        close(cdsp_fd);
        return -1;
    }
    a->npu_dsp_vaddr = map.vaddrout;

    printf("[NPU] Mapped dmabuf_fd=%d zero-copy into Hexagon CDSP IOMMU (dsp_vaddr=0x%lx)\n",
           a->dmabuf_fd, (unsigned long)a->npu_dsp_vaddr);
    return cdsp_fd;
}
static void gpu_dispatch_scale(TensorView *tv, int multiplier) {
    ComputeArena *a = tv->arena;
    vkResetFences(a->vk_dev, 1, &a->fence);
    vkResetCommandBuffer(a->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(a->cmd_buf, &cbbi);
    vkCmdBindPipeline(a->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, a->pipeline);
    vkCmdBindDescriptorSets(a->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, a->pipe_layout, 0, 1,
                            &a->desc_set, 0, NULL);
    struct {
        uint32_t base_idx;
        uint32_t count;
        int32_t mult;
    } pc = {
        .base_idx = (uint32_t)(tv->byte_offset / sizeof(int32_t)),
        .count = tv->element_count,
        .mult = multiplier,
    };
    vkCmdPushConstants(a->cmd_buf, a->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(a->cmd_buf, (tv->element_count + 63) / 64, 1, 1);
    vkEndCommandBuffer(a->cmd_buf);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd_buf,
    };
    vkQueueSubmit(a->vk_queue, 1, &si, a->fence);
    vkWaitForFences(a->vk_dev, 1, &a->fence, VK_TRUE, UINT64_MAX);
}
int main(void) {
    ComputeArena arena = {0};
    arena_init_dmabuf(&arena, ARENA_SIZE);
    arena_bind_adreno_gpu(&arena);
    int cdsp_fd = arena_bind_hexagon_npu(&arena);
    TensorView tv = {
        .arena = &arena,
        .byte_offset = 0,
        .element_count = NUM_ELEMENTS,
    };
    arena_cpu_sync(arena.dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    int32_t *ptr = (int32_t *)((uint8_t *)arena.cpu_base + tv.byte_offset);
    for (uint32_t i = 0; i < tv.element_count; i += 4) {
        int32x4_t v = {(int32_t)i, (int32_t)(i + 1), (int32_t)(i + 2), (int32_t)(i + 3)};
        vst1q_s32(&ptr[i], v);
    }
    arena_cpu_sync(arena.dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    printf("[STAGE 1 - CPU] Wrote [0, 1, 2, 3, ...] via ARM NEON & flushed cache.\n");
    gpu_dispatch_scale(&tv, 2);
    printf("[STAGE 2 - GPU] Dispatched push-constant offset shader on Adreno X1-85.\n");
    if (cdsp_fd >= 0) {
        printf("[STAGE 3 - NPU] Hexagon CDSP sees live tensor at dsp_vaddr=0x%lx (zero copy).\n",
               (unsigned long)(arena.npu_dsp_vaddr + tv.byte_offset));
    }
    arena_cpu_sync(arena.dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    printf("[VERIFY] First 6 elements after CPU -> GPU -> NPU handoff: ");
    for (int i = 0; i < 6; i++) {
        printf("%d ", ptr[i]);
    }
    printf("\n");
    arena_cpu_sync(arena.dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    if (cdsp_fd >= 0)
        close(cdsp_fd);
    return 0;
}
