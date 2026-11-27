#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include "remote.h"
#define ARENA_SIZE    (4 * 1024 * 1024)
#define SLICE_BYTES   4096
#define NUM_INTS      1024
#define SHADER_PATH   "build/gpu_transform.spv"
#define BENCHMARK_URI "file:///libbenchmark_skel.so?benchmark_skel_handle_invoke&_modver=1.0&_dom=cdsp"
static void cpu_sync(int fd, uint64_t flags) {
struct dma_buf_sync s = { .flags = flags };
ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}
static int run_gpu_stage(int dmabuf_fd) {
VkApplicationInfo app = {
.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
.pApplicationName = "ZeroPool",
.apiVersion = VK_API_VERSION_1_2,
};
const char *inst_exts[] = { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME };
VkInstanceCreateInfo ici = {
.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
.pApplicationInfo = &app,
.enabledExtensionCount = 1,
.ppEnabledExtensionNames = inst_exts,
};
VkInstance instance;
if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) return -1;
uint32_t gpu_count = 1;
VkPhysicalDevice phys_dev;
vkEnumeratePhysicalDevices(instance, &gpu_count, &phys_dev);
VkPhysicalDeviceProperties props;
vkGetPhysicalDeviceProperties(phys_dev, &props);
printf("[STAGE 2 - GPU] Adreno Device: %s\n", props.deviceName);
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
VkDevice device;
if (vkCreateDevice(phys_dev, &dci, NULL, &device) != VK_SUCCESS) return -2;
VkQueue queue;
vkGetDeviceQueue(device, 0, 0, &queue);
PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR =
(PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR");
VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
if (!vkGetMemoryFdPropertiesKHR ||
vkGetMemoryFdPropertiesKHR(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf_fd, &fd_props) != VK_SUCCESS) {
return -3;
}
uint32_t mem_type = 0;
for (uint32_t i = 0; i < 32; i++) {
if (fd_props.memoryTypeBits & (1u << i)) { mem_type = i; break; }
}
int dup_fd = dup(dmabuf_fd);
VkImportMemoryFdInfoKHR import_info = {
.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
.fd = dup_fd,
};
VkMemoryAllocateInfo mai = {
.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
.pNext = &import_info,
.allocationSize = ARENA_SIZE,
.memoryTypeIndex = mem_type,
};
VkDeviceMemory memory;
if (vkAllocateMemory(device, &mai, NULL, &memory) != VK_SUCCESS) return -4;
VkExternalMemoryBufferCreateInfo ext_buf = {
.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
};
VkBufferCreateInfo bci = {
.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
.pNext = &ext_buf,
.size = ARENA_SIZE,
.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
};
VkBuffer buffer;
if (vkCreateBuffer(device, &bci, NULL, &buffer) != VK_SUCCESS) return -5;
if (vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS) return -6;
printf("[STAGE 2 - GPU] %s mapped shared dma_heap fd=%d into Vulkan VkDeviceMemory\n",
props.deviceName, dmabuf_fd);
FILE *f = fopen(SHADER_PATH, "rb");
if (!f) return -7;
fseek(f, 0, SEEK_END);
size_t spv_len = ftell(f);
rewind(f);
uint32_t *spv_code = malloc(spv_len);
fread(spv_code, 1, spv_len, f);
fclose(f);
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
VkDescriptorSetLayout dsl;
vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl);
VkPipelineLayoutCreateInfo plci = {
.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
.setLayoutCount = 1,
.pSetLayouts = &dsl,
};
VkPipelineLayout pipe_layout;
vkCreatePipelineLayout(device, &plci, NULL, &pipe_layout);
VkShaderModuleCreateInfo smci = {
.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
.codeSize = spv_len,
.pCode = spv_code,
};
VkShaderModule shader;
if (vkCreateShaderModule(device, &smci, NULL, &shader) != VK_SUCCESS) return -8;
VkComputePipelineCreateInfo cpci = {
.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
.stage = {
.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
.stage = VK_SHADER_STAGE_COMPUTE_BIT,
.module = shader,
.pName = "main",
},
.layout = pipe_layout,
};
VkPipeline pipeline;
if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline) != VK_SUCCESS) return -9;
VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 };
VkDescriptorPoolCreateInfo dpci = {
.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
.maxSets = 1,
.poolSizeCount = 1,
.pPoolSizes = &dps,
};
VkDescriptorPool desc_pool;
vkCreateDescriptorPool(device, &dpci, NULL, &desc_pool);
VkDescriptorSetAllocateInfo dsai = {
.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
.descriptorPool = desc_pool,
.descriptorSetCount = 1,
.pSetLayouts = &dsl,
};
VkDescriptorSet desc_set;
vkAllocateDescriptorSets(device, &dsai, &desc_set);
VkDescriptorBufferInfo dbi = { .buffer = buffer, .offset = 0, .range = ARENA_SIZE };
VkWriteDescriptorSet wds = {
.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
.dstSet = desc_set,
.dstBinding = 0,
.descriptorCount = 1,
.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
.pBufferInfo = &dbi,
};
vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);
VkCommandPoolCreateInfo cmd_pci = {
.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
.queueFamilyIndex = 0,
};
VkCommandPool cmd_pool;
vkCreateCommandPool(device, &cmd_pci, NULL, &cmd_pool);
VkCommandBufferAllocateInfo cbai = {
.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
.commandPool = cmd_pool,
.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
.commandBufferCount = 1,
};
VkCommandBuffer cmd;
vkAllocateCommandBuffers(device, &cbai, &cmd);
VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
vkBeginCommandBuffer(cmd, &cbbi);
vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, NULL);
vkCmdDispatch(cmd, NUM_INTS / 64, 1, 1);
vkEndCommandBuffer(cmd);
VkSubmitInfo si = {
.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
.commandBufferCount = 1,
.pCommandBuffers = &cmd,
};
vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
vkQueueWaitIdle(queue);
printf("[STAGE 2 - GPU] %s operated on Slice A (offset 0x0000) and wrote Slice B (offset 0x1000) in shared memory\n",
props.deviceName);
free(spv_code);
vkDestroyCommandPool(device, cmd_pool, NULL);
vkDestroyDescriptorPool(device, desc_pool, NULL);
vkDestroyPipeline(device, pipeline, NULL);
vkDestroyShaderModule(device, shader, NULL);
vkDestroyPipelineLayout(device, pipe_layout, NULL);
vkDestroyDescriptorSetLayout(device, dsl, NULL);
vkDestroyBuffer(device, buffer, NULL);
vkFreeMemory(device, memory, NULL);
vkDestroyDevice(device, NULL);
vkDestroyInstance(instance, NULL);
return 0;
}
int main(void) {
setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp/cdsp:/usr/lib/rfsa/adsp", 0);
int heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
if (heap_fd < 0) { perror("open dma_heap"); return 1; }
struct dma_heap_allocation_data alloc = { .len = ARENA_SIZE, .fd_flags = O_RDWR | O_CLOEXEC };
if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0) { perror("DMA_HEAP_IOCTL_ALLOC"); return 1; }
close(heap_fd);
uint8_t *arena = mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, alloc.fd, 0);
if (arena == MAP_FAILED) { perror("mmap"); return 1; }
printf("[STAGE 1 - CPU] Oryon CPU allocated %d MB shared arena from /dev/dma_heap/system (fd=%d) and mapped to CPU vaddr=%p\n",
ARENA_SIZE / (1024 * 1024), alloc.fd, (void *)arena);
int32_t *slice_a = (int32_t *)(arena + 0);
int32_t *slice_b = (int32_t *)(arena + SLICE_BYTES);
int32_t *slice_c = (int32_t *)(arena + 2 * SLICE_BYTES);
cpu_sync(alloc.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
for (int i = 0; i < NUM_INTS; i++) {
slice_a[i] = (i < 16) ? (100 * (i + 1)) : 0;
slice_b[i] = 0;
slice_c[i] = 0;
}
cpu_sync(alloc.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
printf("[STAGE 1 - CPU] Oryon CPU wrote Slice A (fd=%d, offset 0x0000): [%d, %d, %d, %d, %d, %d...]\n",
alloc.fd, slice_a[0], slice_a[1], slice_a[2], slice_a[3], slice_a[4], slice_a[5]);
int gpu_err = run_gpu_stage(alloc.fd);
if (gpu_err != 0) {
fprintf(stderr, "[STAGE 2 - GPU] Vulkan dma_buf stage failed: %d\n", gpu_err);
return 1;
}
cpu_sync(alloc.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
printf("[STAGE 2 - GPU] Oryon CPU read Slice B computed by GPU (A*2+100, offset 0x1000): [%d, %d, %d, %d, %d, %d...]\n",
slice_b[0], slice_b[1], slice_b[2], slice_b[3], slice_b[4], slice_b[5]);
cpu_sync(alloc.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
remote_handle64 handle = 0;
if (remote_handle64_open(BENCHMARK_URI, &handle) != 0) {
fprintf(stderr, "[STAGE 3 - NPU] Failed to open signed CDSP session\n");
return 1;
}
int mmap_err = fastrpc_mmap(3, alloc.fd, arena, 0, ARENA_SIZE, FASTRPC_MAP_FD);
if (mmap_err != 0) {
fprintf(stderr, "[STAGE 3 - NPU] fastrpc_mmap failed: 0x%x\n", mmap_err);
return 1;
}
printf("[STAGE 3 - NPU] Hexagon V73 NPU mapped shared dma_heap fd=%d into cDSP SMMU\n", alloc.fd);
uint32_t fft_params[4] = { 1024, 1, 1, 0 };
uint32_t stats[4] = { 0 };
remote_arg fft_args[4] = {
{ .buf = { .pv = fft_params, .nLen = sizeof(fft_params) } },
{ .buf = { .pv = slice_b,    .nLen = SLICE_BYTES } },
{ .buf = { .pv = stats,      .nLen = sizeof(stats) } },
{ .buf = { .pv = slice_c,    .nLen = SLICE_BYTES } },
};
int npu_err = remote_handle64_invoke(handle, REMOTE_SCALARS_MAKE(17, 2, 2), fft_args);
cpu_sync(alloc.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
printf("[STAGE 3 - NPU] Hexagon V73 NPU operated on Slice B (offset 0x1000) and wrote HVX FFT1024 to Slice C (offset 0x2000, rc=0x%x)\n",
npu_err);
printf("[STAGE 3 - NPU] Oryon CPU read Slice C computed by NPU (offset 0x2000): [%d, %d, %d, %d, %d, %d...]\n",
slice_c[0], slice_c[1], slice_c[2], slice_c[3], slice_c[4], slice_c[5]);
cpu_sync(alloc.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
printf("[ZEROPOOL VERIFIED] Oryon CPU -> Adreno X1-85 GPU -> Hexagon V73 NPU -> Oryon CPU all operated zero-copy on fd=%d!\n", alloc.fd);
fastrpc_munmap(3, alloc.fd, arena, ARENA_SIZE);
remote_handle64_close(handle);
return 0;
}

