#include "compute.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TIMESTAMPS 8192
#define EXTRA_COMMANDS 47
#define UPLOAD_MARGIN (256u << 20)

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, profile_mode, recording_mode, wave32;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    int owns_workspace, borrows_local;
    uint32_t private_mask, shared_mask, matrix_layout;
    VkDeviceMemory local_memory;
    // A sparse arena keeps the ranges named by citron_host_ranges in system
    // memory. The GPU reads them over the bus; everything else stays local.
    int sparse, radv;
    VkDeviceMemory host_memory;
    uint64_t *host_ranges, host_bytes;
    uint32_t host_range_count;
    // The memory behind each page of a sparse arena: the page index within
    // its allocation, with the top bit set for system memory.
    uint32_t *backing, page;
    // Device memory through which citron_exchange_ranges passes contents. It
    // belongs to the first context of a device, which the others name.
    VkBuffer exchange_buffer;
    VkDeviceMemory exchange_memory;
    Compute *root;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd, decode_cmd, prompt_cmd, extra[EXTRA_COMMANDS];
    VkQueryPool timers;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

void citron_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        vkDestroyQueryPool(c->device, c->timers, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            vkFreeMemory(c->device, c->workspace_memory, NULL);
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkFreeMemory(c->device, c->host_memory, NULL);
        vkDestroyBuffer(c->device, c->exchange_buffer, NULL);
        vkFreeMemory(c->device, c->exchange_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        if (c->owns_device) vkDestroyDevice(c->device, NULL);
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->spans);
    free(c->host_ranges);
    free(c->backing);
    free(c);
}

void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave32) {
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 2) return VK_ERROR_TOO_MANY_OBJECTS;
    VkSpecializationMapEntry entries[5] = {{0,0,4},{1,4,4}};
    uint32_t data[5] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    // Cooperative-matrix kernels index the board's lane layout (coop_layout.glsl).
    entries[count] = (VkSpecializationMapEntry){4, count*4, 4};
    data[count++] = c->matrix_layout;
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave32 && c->wave32 ? &wave : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = &spec}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 1);
}

int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 1);
}

int citron_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citron_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)

// Memory this process can still allocate without displacing other users of
// the board, in device-local heaps or in system memory. The driver's budget
// already excludes what the desktop and other processes hold.
static uint64_t free_memory(VkPhysicalDevice gpu, int local) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mem = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
    vkGetPhysicalDeviceMemoryProperties2(gpu, &mem);
    uint64_t best = 0;
    for (uint32_t i = 0; i < mem.memoryProperties.memoryHeapCount; ++i) {
        VkMemoryHeap heap = mem.memoryProperties.memoryHeaps[i];
        if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == !local) {
            // Without VK_EXT_memory_budget the driver leaves the budget at zero.
            uint64_t limit = budget.heapBudget[i] ? budget.heapBudget[i] : heap.size;
            uint64_t left = limit > budget.heapUsage[i] ? limit - budget.heapUsage[i] : 0;
            if (left > best) best = left;
        }
    }
    return best;
}

// Whether one buffer can take its memory from several allocations, and the
// granularity of that binding. The amdgpu kernel driver maps GPU pages of
// 4 KiB and RADV forwards each range as given. Other drivers bind in units
// of the buffer's alignment, typically 64 KiB.
static uint32_t sparse_page(VkPhysicalDevice gpu, uint32_t queue_flags, int *radv) {
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(gpu, &features);
    VkPhysicalDeviceDriverProperties driver = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
    vkGetPhysicalDeviceProperties2(gpu, &props);
    *radv = driver.driverID == VK_DRIVER_ID_MESA_RADV;
    if (!features.sparseBinding || !(queue_flags & VK_QUEUE_SPARSE_BINDING_BIT)) return 0;
    return *radv ? 4096 : 65536;
}

static VkResult create_mapped_buffer(Compute *c,uint32_t bytes,int transfer) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    int roomy=transfer || free_memory(c->gpu,1) >= 2*(uint64_t)bytes + UPLOAD_MARGIN;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        // The resident buffer handles GPU arithmetic. Readback spans also
        // carry tens of KiB of features per accepted token back to the CPU.
        // An upload needs this arena and its device copy at once. When the
        // board cannot hold both, stage the upload in system memory.
        int score=transfer || !roomy ? 2*cached + !local : local;
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Match the board rather than just the PCI ID shared by several models:
 * Navi 31 covers the RX 7900 XTX, Navi 44 the RX 9060 XT. The matrix layout
 * is how the board's WMMA registers hold a cooperative matrix: gfx11 (0)
 * or gfx12 (1), as coop_layout.glsl describes. */
static const struct { const char *name; uint32_t matrix_layout; } supported_boards[] = {
    {"7900 XTX", 0}, {"9060 XT", 1}};

static int supported_board(const VkPhysicalDeviceProperties *props, uint32_t *matrix_layout) {
    if (props->vendorID != 0x1002) return 0;
    for (size_t i = 0; i < sizeof(supported_boards)/sizeof(supported_boards[0]); ++i)
        if (strstr(props->deviceName, supported_boards[i].name)) {
            *matrix_layout = supported_boards[i].matrix_layout;
            return 1;
        }
    return 0;
}

static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, uint32_t *matrix_layout, char *error) {
    VkResult rc;
    do {
        uint32_t count = 0;
        rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
        if (rc != VK_SUCCESS) return rc;
        if (!count) break;
        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
        rc = vkEnumeratePhysicalDevices(instance, &count, devices);
        if (rc == VK_SUCCESS) {
            for (uint32_t i = 0; i < count; ++i) {
                if (index >= 0 && i != (uint32_t)index) continue;
                vkGetPhysicalDeviceProperties(devices[i], props);
                if (supported_board(props, matrix_layout)) {
                    *gpu = devices[i];
                    free(devices);
                    return VK_SUCCESS;
                }
                if (index >= 0) {
                    snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                             "Vulkan GPU %d is %s. Citron requires a Radeon RX 7900 XTX or RX 9060 XT.", index, props->deviceName);
                }
            }
        }
        free(devices);
    } while (rc == VK_INCOMPLETE);
    if (rc != VK_SUCCESS) return rc;
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No Radeon RX 7900 XTX or RX 9060 XT is visible to Vulkan");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

// What a model may plan to use before it creates a device: free device-local
// bytes, free system-memory bytes, and the sparse binding granularity (zero
// when arenas cannot mix the two).
int citron_device_memory(int gpu_index, uint64_t out[3], char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128]) {
    device_error[0] = 0;
    VkInstance instance = VK_NULL_HANDLE;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkResult rc = vkCreateInstance(&info, NULL, &instance);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties props;
    uint32_t layout, n = 0, family = 0;
    rc = select_gpu(instance, gpu_index, &gpu, &props, &layout, device_error);
    if (rc == VK_SUCCESS) {
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n ? n : 1, sizeof(*families));
        if (families) {
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
            while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
            int radv;
            out[0] = free_memory(gpu, 1);
            out[1] = free_memory(gpu, 0);
            out[2] = family < n ? sparse_page(gpu, families[family].queueFlags, &radv) : 0;
            free(families);
        } else {
            rc = VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    vkDestroyInstance(instance, NULL);
    return rc;
}

int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    c->root = parent ? parent->root : c;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->matrix_layout = parent->matrix_layout;
        c->sparse = parent->sparse;
        c->radv = parent->radv;
        c->queue = parent->queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, &c->matrix_layout, device_error));
        c->gpu = gpu;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        timestamps = family < n && families[family].timestampValidBits == 64;
        c->sparse = family < n && sparse_page(gpu, families[family].queueFlags, &c->radv) != 0;
        free(families);
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        v13 = (VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int cooperative = matrix.cooperativeMatrix && v12.shaderFloat16 && v11.storageBuffer16BitAccess;
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        v12 = (VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = cooperative, .shaderInt8 = v12.shaderInt8,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            .vulkanMemoryModel = v12.vulkanMemoryModel, .pNext = &matrix};
        v11 = (VkPhysicalDeviceVulkan11Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = cooperative, .pNext = &v12};
        if (!cooperative) v12.pNext = NULL;
        v13.pNext = &v11;
        const char *extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        VkPhysicalDeviceFeatures core = {.sparseBinding = c->sparse};
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pNext = &v13, .pEnabledFeatures = &core,
            .enabledExtensionCount = cooperative ? 1u : 0u, .ppEnabledExtensionNames = extensions};
        CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    CHECK(create_mapped_buffer(c,bytes,0));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[8];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citron_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->workspace_memory));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->profile_mode = getenv("CITRON_PROFILE_PROMPT") ? 1 : 0;
    const char *width = getenv("CITRON_PROFILE_VERIFY_WIDTH");
    if (width) {
        // Match Qwen4VerifierGraph::WIDTH_MODES for the recorded windows.
        static const uint8_t modes[] = {2,16,3,17,18,19,4};
        if (!strcmp(width, "16")) c->profile_mode = 41;
        else if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        else c->profile_mode = modes[width[0] - '2'];
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    if (timestamps && (profile_decode || getenv("CITRON_PROFILE") || c->profile_mode)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citron_free(c);
    return rc;
}

uint32_t citron_mapped_bytes(Compute *c) { return c->mapped_bytes; }
void *citron_mapped(Compute *c) { return c->mapped; }
const char *citron_device_name(Compute *c) { return c->name; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int join) {
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,1);
}

// The following independent dispatch provides the barrier for both grids.
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citron_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
static uint32_t memory_type(Compute *c, uint32_t allowed, int local) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = mem.memoryTypes[i].propertyFlags;
        if (!(allowed & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != !local) continue;
        if (local || (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return i;
    }
    return UINT32_MAX;
}

// Name the byte ranges of the resident arena that live in system memory,
// as ascending [offset, bytes] pairs. Call it before the upload. Each range
// shrinks to whole pages, so a caller can pass tensor slices as they are.
int citron_host_ranges(Compute *c, const uint64_t *ranges, uint32_t count) {
    if (c->local_buffer || c->host_ranges || !count) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->sparse) return VK_ERROR_FEATURE_NOT_PRESENT;
    for (uint32_t i = 0; i < count; ++i)
        if (ranges[2*i] > c->bytes || ranges[2*i+1] > c->bytes - ranges[2*i] ||
            (i && ranges[2*i] < ranges[2*i-2] + ranges[2*i-1])) return VK_ERROR_INITIALIZATION_FAILED;
    c->host_ranges = malloc(count * 2 * sizeof(*ranges));
    if (!c->host_ranges) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memcpy(c->host_ranges, ranges, count * 2 * sizeof(*ranges));
    c->host_range_count = count;
    return VK_SUCCESS;
}

uint64_t citron_host_bytes(Compute *c) { return c->host_bytes; }

// Bind the arena's pages in order: system memory for the host ranges and
// one device-local allocation for the rest.
static int bind_sparse(Compute *c, VkMemoryRequirements req) {
    VkResult rc;
    VkDeviceSize page = c->radv ? 4096 : req.alignment, sizes[2] = {0,0}, cursor = 0;
    uint32_t count = 0, types[2] = {memory_type(c,req.memoryTypeBits,1), memory_type(c,req.memoryTypeBits,0)};
    VkSparseMemoryBind *binds = calloc(2*c->host_range_count+1, sizeof(*binds));
    uint8_t *host = calloc(2*c->host_range_count+1, 1);
    if (!binds || !host) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    if (types[0] == UINT32_MAX || types[1] == UINT32_MAX) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    for (uint32_t i = 0; i <= c->host_range_count; ++i) {
        VkDeviceSize start = req.size, end = req.size;
        if (i < c->host_range_count) {
            start = (c->host_ranges[2*i] + page-1) / page * page;
            end = (c->host_ranges[2*i] + c->host_ranges[2*i+1]) / page * page;
            if (end <= start) continue;
        }
        if (start > cursor) {
            binds[count++] = (VkSparseMemoryBind){.resourceOffset = cursor, .size = start-cursor, .memoryOffset = sizes[0]};
            sizes[0] += start-cursor;
        }
        if (end > start) {
            host[count] = 1;
            binds[count++] = (VkSparseMemoryBind){.resourceOffset = start, .size = end-start, .memoryOffset = sizes[1]};
            sizes[1] += end-start;
        }
        cursor = end;
    }
    VkDeviceMemory *memory[2] = {&c->local_memory, &c->host_memory};
    for (int k = 0; k < 2; ++k) {
        if (!sizes[k]) continue;
        VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = sizes[k], .memoryTypeIndex = types[k]};
        CHECK(vkAllocateMemory(c->device, &alloc, NULL, memory[k]));
    }
    for (uint32_t i = 0; i < count; ++i) binds[i].memory = *memory[host[i]];
    VkSparseBufferMemoryBindInfo buffer = {.buffer = c->local_buffer, .bindCount = count, .pBinds = binds};
    VkBindSparseInfo info = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &buffer};
    CHECK(vkQueueBindSparse(c->queue, 1, &info, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    c->host_bytes = sizes[1];
    c->page = (uint32_t)page;
    c->backing = malloc((req.size/page + 1) * sizeof(*c->backing));
    if (!c->backing) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    for (uint32_t i = 0; i < count; ++i)
        for (VkDeviceSize p = 0; p < binds[i].size/page; ++p)
            c->backing[binds[i].resourceOffset/page + p] = (uint32_t)host[i] << 31 | (uint32_t)(binds[i].memoryOffset/page + p);
fail:
    free(binds);
    free(host);
    return rc;
}

// Whether every triple is [a, b, bytes] in whole pages inside the arena, with
// `a` and `b` apart. Returns the longest of them through `most`.
static int valid_exchange(Compute *c, const uint64_t *triples, uint32_t count, uint64_t *most) {
    if (!c->backing || c->borrows_local || !count) return 0;
    uint64_t page = c->page;
    *most = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t *t = triples + 3*i;
        if (!t[2] || t[0] % page || t[1] % page || t[2] % page || t[0] > c->bytes || t[1] > c->bytes ||
            t[2] > c->bytes - t[0] || t[2] > c->bytes - t[1] || (t[0] < t[1] + t[2] && t[1] < t[0] + t[2]))
            return 0;
        if (t[2] > *most) *most = t[2];
    }
    return 1;
}

// Give each `a` the memory that was behind its `b` and the reverse.
static int exchange_backing(Compute *c, const uint64_t *triples, uint32_t count, uint64_t most) {
    VkResult rc = VK_SUCCESS;
    uint64_t page = c->page;
    uint32_t bind_count = 0, bind_capacity = 4*count;
    VkSparseMemoryBind *binds = malloc(bind_capacity * sizeof(*binds));
    uint32_t *old = malloc(most/page * sizeof(*old));
    if (!binds || !old) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t ends[2] = {(uint32_t)(triples[3*i]/page), (uint32_t)(triples[3*i+1]/page)}, n = (uint32_t)(triples[3*i+2]/page);
        memcpy(old, c->backing + ends[0], n * sizeof(*old));
        memcpy(c->backing + ends[0], c->backing + ends[1], n * sizeof(*old));
        memcpy(c->backing + ends[1], old, n * sizeof(*old));
        for (int side = 0; side < 2; ++side) {
            for (uint32_t p = 0, run; p < n; p += run) {
                uint32_t v = c->backing[ends[side] + p];
                for (run = 1; p+run < n && c->backing[ends[side] + p+run] == v+run; ++run);
                if (bind_count == bind_capacity) {
                    VkSparseMemoryBind *more = realloc(binds, 2*bind_capacity * sizeof(*binds));
                    if (!more) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
                    binds = more;
                    bind_capacity *= 2;
                }
                binds[bind_count++] = (VkSparseMemoryBind){.resourceOffset = (VkDeviceSize)(ends[side] + p) * page,
                    .size = (VkDeviceSize)run * page, .memory = v >> 31 ? c->host_memory : c->local_memory,
                    .memoryOffset = (VkDeviceSize)(v & 0x7fffffffu) * page};
            }
        }
    }
    VkSparseBufferMemoryBindInfo buffer = {.buffer = c->local_buffer, .bindCount = bind_count, .pBinds = binds};
    VkBindSparseInfo info = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &buffer};
    CHECK(vkQueueBindSparse(c->queue, 1, &info, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
fail:
    free(binds);
    free(old);
    return rc;
}

// Exchange the memory behind pairs of page ranges of a sparse arena. Each
// triple is [a, b, bytes] in whole pages. The contents of `a` stay with it
// and those of `b` are lost. With `a` in device memory and `b` in system
// memory, `a` moves to system memory and `b` becomes device memory; the same
// call moves them back. Nothing is allocated, so it cannot run out of memory.
int citron_swap_ranges(Compute *c, const uint64_t *triples, uint32_t count) {
    VkResult rc;
    uint64_t most;
    if (!valid_exchange(c, triples, count, &most)) return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCopy *copies = malloc(count * sizeof(*copies));
    VkCommandBuffer tmp = VK_NULL_HANDLE;
    if (!copies) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    for (uint32_t i = 0; i < count; ++i) copies[i] = (VkBufferCopy){triples[3*i], triples[3*i+1], triples[3*i+2]};
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    memory_barrier(tmp, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(tmp, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    rc = exchange_backing(c, triples, count, most);
fail:
    if (tmp) vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    free(copies);
    return rc;
}

// Bytes that pass through device memory in one job of citron_exchange_ranges.
// A job costs about a tenth of a millisecond before it copies anything, so
// the contexts of a device share one buffer of this size and not each a small
// one.
#define EXCHANGE_BYTES (32u << 20)
#define EXCHANGE_PIECES 256

static int exchange_scratch(Compute *c) {
    VkResult rc = VK_SUCCESS;
    c = c->root;
    if (c->exchange_buffer) return rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = EXCHANGE_BYTES,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->exchange_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->exchange_buffer, &req);
    uint32_t type = memory_type(c, req.memoryTypeBits, 1);
    if (type == UINT32_MAX) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type};
    CHECK(vkAllocateMemory(c->device, &ai, NULL, &c->exchange_memory));
    CHECK(vkBindBufferMemory(c->device, c->exchange_buffer, c->exchange_memory, 0));
    return rc;
fail:
    vkDestroyBuffer(c->device, c->exchange_buffer, NULL);
    vkFreeMemory(c->device, c->exchange_memory, NULL);
    c->exchange_buffer = VK_NULL_HANDLE;
    c->exchange_memory = VK_NULL_HANDLE;
    return rc;
}

static int exchange_job(Compute *c, const VkBufferCopy *out, const VkBufferCopy *across, const VkBufferCopy *back, uint32_t pieces) {
    VkResult rc;
    VkCommandBuffer tmp = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    const VkAccessFlags both = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memory_barrier(tmp, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
    vkCmdCopyBuffer(tmp, c->local_buffer, c->root->exchange_buffer, pieces, out);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
    vkCmdCopyBuffer(tmp, c->local_buffer, c->local_buffer, pieces, across);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
    vkCmdCopyBuffer(tmp, c->root->exchange_buffer, c->local_buffer, pieces, back);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
fail:
    if (tmp) vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return rc;
}

// Set aside the device memory that citron_exchange_ranges works through. A
// caller that checks this first knows that an exchange cannot fail halfway
// for want of memory.
int citron_exchange_ready(Compute *c) {
    return c->backing && !c->borrows_local ? exchange_scratch(c) : VK_ERROR_INITIALIZATION_FAILED;
}

// As citron_swap_ranges, but both sides keep their contents: with `a` in
// device memory and `b` in system memory, what was read from the board is
// afterwards read over the bus and the reverse. The contents pass through
// EXCHANGE_BYTES of device memory, in jobs short enough for any driver.
int citron_exchange_ranges(Compute *c, const uint64_t *triples, uint32_t count) {
    VkResult rc;
    uint64_t most;
    if (!valid_exchange(c, triples, count, &most)) return VK_ERROR_INITIALIZATION_FAILED;
    CHECK(exchange_scratch(c));
    VkBufferCopy out[EXCHANGE_PIECES], across[EXCHANGE_PIECES], back[EXCHANGE_PIECES];
    uint32_t pieces = 0;
    uint64_t used = 0;
    // The contents trade places first: `a` goes aside, `b` takes its place,
    // and what was `a` lands where `b` was.
    for (uint32_t i = 0; i <= count; ++i) {
        uint64_t a = i < count ? triples[3*i] : 0, b = i < count ? triples[3*i+1] : 0, bytes = i < count ? triples[3*i+2] : 0, done = 0;
        do {
            uint64_t n = bytes - done < EXCHANGE_BYTES - used ? bytes - done : EXCHANGE_BYTES - used;
            if (n) {
                out[pieces] = (VkBufferCopy){a + done, used, n};
                across[pieces] = (VkBufferCopy){b + done, a + done, n};
                back[pieces++] = (VkBufferCopy){used, b + done, n};
                used += n;
                done += n;
            }
            if (pieces && (i == count || used == EXCHANGE_BYTES || pieces == EXCHANGE_PIECES)) {
                CHECK(exchange_job(c, out, across, back, pieces));
                pieces = 0;
                used = 0;
            }
        } while (done < bytes);
    }
    // Then the memory behind them does, which puts each back at its address.
    rc = exchange_backing(c, triples, count, most);
fail:
    return rc;
}

static int allocate_local(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .flags = c->host_range_count ? VK_BUFFER_CREATE_SPARSE_BINDING_BIT : 0,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    if (c->host_range_count) return bind_sparse(c, req);
    uint32_t i = memory_type(c, req.memoryTypeBits, 1);
    if (i == UINT32_MAX) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
int citron_upload_region(Compute *c, Compute *owner, uint32_t offset) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
    } else {
        CHECK(allocate_local(c));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citron_upload(Compute *c) { return citron_upload_region(c, NULL, 0); }

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes,1);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    vkFreeMemory(c->device,allocation,NULL);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citron_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Swap only occupied KV rows, through a bounded range of the host-visible staging buffer.
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t chunk, void *data, uint32_t bytes, int upload) {
    uint32_t host = transfer_offset(c, scratch, chunk);
    if (host == UINT32_MAX || !chunk || ((chunk | offset | bytes) & 3) ||
        offset > c->bytes || bytes > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t pos = 0; pos < bytes;) {
        uint32_t n = bytes - pos < chunk ? bytes - pos : chunk;
        char *mapped = (char *)c->mapped + host, *payload = (char *)data + pos;
        if (upload) memcpy(mapped, payload, n);
        VkCommandBuffer cmd;
        VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
        if (rc != VK_SUCCESS) return rc;
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        rc = vkBeginCommandBuffer(cmd, &begin);
        if (rc == VK_SUCCESS) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy copy = {upload ? host : offset+pos, upload ? offset+pos : host, n};
            vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
            memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
            rc = vkEndCommandBuffer(cmd);
        }
        VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
        if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
        vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
        if (rc != VK_SUCCESS) return rc;
        if (!upload) memcpy(payload, mapped, n);
        pos += n;
    }
    return VK_SUCCESS;
}

void citron_input(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (offset >> 32)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy copy = {host, (uint32_t)offset, bytes};
    vkCmdCopyBuffer(c->cmd, c->buffer, offset>>32 ? c->workspace : c->local_buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citron_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

int citron_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int citron_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citron_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBuffer source = output >> 32 ? src->workspace : src->local_buffer;
    VkBuffer target = input >> 32 ? dst->workspace : dst->local_buffer;
    uint32_t from=(uint32_t)output, to=(uint32_t)input;
    if (source == target && from == to) {
        memory_barrier(dst->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Record a second schedule against the same resident weights and recurrent state.
int citron_begin_prompt(Compute *c) {
    c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->prompt_cmd);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->prompt_cmd;
    c->recording_mode = 1;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == 1 && c->timers) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// Extra reusable schedules share the resident arena (verification widths and
// state copies). Each chain submission selects the same slot in every group.
int citron_begin_extra(Compute *c, unsigned slot) {
    if (slot >= EXTRA_COMMANDS || c->extra[slot]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->decode_cmd) c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->extra[slot]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->extra[slot];
    c->recording_mode = (int)slot + 2;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n, int split) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[n * count];
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        if (!length || length > count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) {
            Compute *c = groups[i];
            VkCommandBuffer cmd = mode >= 2 ? c->extra[mode-2] :
                                  mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
            if (!cmd) return VK_ERROR_INITIALIZATION_FAILED;
            cmds[total++] = cmd;
        }
    }
    // The kernel driver resets the GPU when one job runs past its timeout
    // (two seconds by default on amdgpu). A wide prompt batch through every
    // group can take longer than that, so each group becomes its own job.
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = split ? 1 : total, .pCommandBuffers = cmds};
    VkResult rc = VK_SUCCESS;
    for (uint32_t i = 0; rc == VK_SUCCESS && i < (split ? total : 1); ++i) {
        submit.pCommandBuffers = cmds+i;
        rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
    }
    // Wait even after a failed submission: earlier jobs may still be running.
    VkResult idle = vkQueueWaitIdle(groups[0]->queue);
    return rc == VK_SUCCESS ? idle : rc;
}

// Mode zero decodes one token. The other modes are prompt batches and state
// copies, whose time grows with the batch width and the context.
int citron_run_chain(Compute **groups, uint32_t count, int mode) {
    uint32_t step[] = {count,(uint32_t)mode};
    return run_sequence(groups,count,step,1,mode != 0);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citron_run_draft(Compute *c, uint32_t inject_mode) {
    if (inject_mode!=2 && inject_mode!=3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject_mode,1,0};
    return run_sequence(&c,1,steps,2,0);
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint) {
    // The commits of one to seven rows, of eight, and of nine to sixteen.
    if (count < 2 || restore < -1 || (restore > 13 && restore != 24 && (restore < 33 || restore > 40))) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (restore >= 0) { steps[2*n] = trunk; steps[2*n+1] = (uint32_t)restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = 5; ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    // Without the head this is a prompt batch or a state copy, which can
    // outlast the driver's job timeout as one job (see run_sequence). Decode
    // and verification rounds finish in milliseconds and stay one job.
    return run_sequence(groups,count,steps,n+1,!head && mode != 0);
}
