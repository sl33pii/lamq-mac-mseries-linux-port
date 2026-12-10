// Throwaway probe: time a LAMQ row-trellis mat-vec compute shader on the local Vulkan device and check it
// against a CPU reference of the same decode. Usage: ./probe <mode 0|1|2> <k 1..4> <m rows> <nwg> [reps]
//   mode 0: trellis, LUT read from a storage buffer   mode 1: trellis, LUT staged in shared memory
//   mode 2: dense float16 mat-vec baseline (same reduction)
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #x, r_); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return (uint32_t)(rng_s >> 16); }
static float rndf(void) { return (float)(rnd() & 0xFFFFFF) / 8388608.0f - 1.0f; }
static uint16_t f32_to_f16(float f) {  // enough for |f| < 2, normal range
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = (int)((x >> 23) & 0xFF) - 127 + 15; uint32_t m = (x >> 13) & 0x3FF;
    if (e <= 0) return (uint16_t)s; return (uint16_t)(s | (e << 10) | m);
}
static float f16_to_f32(uint16_t h) { int e = (h >> 10) & 31; float m = (h & 0x3FF) / 1024.0f; float v = e ? ldexpf(1.0f + m, e - 15) : 0.0f; return (h & 0x8000) ? -v : v; }

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; VkDeviceSize size; } Buf;
static VkDevice dev; static VkPhysicalDevice pd;
static Buf mkbuf(VkDeviceSize size) {
    Buf b = {0}; b.size = size < 16 ? 16 : size;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, b.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE };
    CHECK(vkCreateBuffer(dev, &bi, 0, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t ti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ti = i; break; }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, ti };
    CHECK(vkAllocateMemory(dev, &ai, 0, &b.mem)); CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0)); CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}

int main(int argc, char **argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 1; uint32_t k = argc > 2 ? atoi(argv[2]) : 2, m = argc > 3 ? atoi(argv[3]) : 3072, nwg = argc > 4 ? atoi(argv[4]) : 64;
    int reps = argc > 5 ? atoi(argv[5]) : 12; const uint32_t n = 2304, wpr = n * k / 32;
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "probe", 1, "probe", 1, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app };
    VkInstance inst; CHECK(vkCreateInstance(&ici, 0, &inst));
    uint32_t npd = 1; vkEnumeratePhysicalDevices(inst, &npd, &pd);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qf[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    uint32_t qi = 0; for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qi, 1, &prio };
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES }; f13.subgroupSizeControl = 1; f13.computeFullSubgroups = 1;
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13 }; f12.shaderFloat16 = 1;
    VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12 }; f11.storageBuffer16BitAccess = 1;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f11, 0, 1, &qci };
    CHECK(vkCreateDevice(pd, &dci, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);

    Buf codes = mkbuf(mode == 2 ? 16 : (VkDeviceSize)m * wpr * 4), x = mkbuf(n * 4), lut = mkbuf(4096 * 4), sc = mkbuf((VkDeviceSize)m * 4), y = mkbuf((VkDeviceSize)m * 4);
    Buf dense = mkbuf(mode == 2 ? (VkDeviceSize)m * n * 2 : 16);
    uint32_t *cw = codes.map; float *xv = x.map, *lv = lut.map, *sv = sc.map, *yv = y.map; uint16_t *dw = dense.map;
    for (uint32_t i = 0; i < n; i++) xv[i] = rndf();
    for (uint32_t i = 0; i < 4096; i++) lv[i] = f16_to_f32(f32_to_f16(rndf()));   // table values are float16 in the packs
    for (uint32_t i = 0; i < m; i++) sv[i] = 0.5f + 0.25f * rndf();
    if (mode == 2) for (uint64_t i = 0; i < (uint64_t)m * n; i++) dw[i] = f32_to_f16(rndf());
    else for (uint64_t i = 0; i < (uint64_t)m * wpr; i++) cw[i] = rnd() ^ (rnd() << 16);
    memset(yv, 0, (size_t)m * 4);

    char path[64]; snprintf(path, sizeof path, "mode%d.spv", mode); FILE *fp = fopen(path, "rb"); if (!fp) { perror(path); return 1; }
    static uint32_t spv[1 << 16]; size_t nb = fread(spv, 1, sizeof spv, fp); fclose(fp);
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, nb, spv }; VkShaderModule sm; CHECK(vkCreateShaderModule(dev, &smi, 0, &sm));
    VkDescriptorSetLayoutBinding b[6]; for (int i = 0; i < 6; i++) b[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0 };
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 6, b }; VkDescriptorSetLayout dsl; CHECK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 20 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr }; VkPipelineLayout pl; CHECK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0 };
    cpi.layout = pl; VkPipeline pipe; double t0 = now(); CHECK(vkCreateComputePipelines(dev, 0, 1, &cpi, 0, &pipe)); double t_pipe = now() - t0;
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 }; VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &dps };
    VkDescriptorPool dp; CHECK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl }; VkDescriptorSet ds; CHECK(vkAllocateDescriptorSets(dev, &dai, &ds));
    Buf *bs[6] = { &codes, &x, &lut, &sc, &y, &dense }; VkDescriptorBufferInfo dbi[6]; VkWriteDescriptorSet w[6];
    for (int i = 0; i < 6; i++) { dbi[i] = (VkDescriptorBufferInfo){ bs[i]->buf, 0, VK_WHOLE_SIZE }; w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &dbi[i], 0 }; }
    vkUpdateDescriptorSets(dev, 6, w, 0, 0);
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qi }; VkCommandPool cp; CHECK(vkCreateCommandPool(dev, &cpci, 0, &cp));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }; VkCommandBuffer cb; CHECK(vkAllocateCommandBuffers(dev, &cai, &cb));
    uint32_t pc[5] = { m, n, wpr, k, nwg }; double best = 1e9, sum = 0;
    for (int r = 0; r < reps; r++) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc); vkCmdDispatch(cb, nwg, 1, 1); CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        t0 = now(); CHECK(vkQueueSubmit(q, 1, &si, 0)); CHECK(vkQueueWaitIdle(q)); double dt = now() - t0;
        if (r > 0) { if (dt < best) best = dt; sum += dt; }
    }
    // CPU reference on a sample of rows
    double max_rel = 0; int checked = 0;
    for (uint32_t s = 0; s < 64; s++) {
        uint32_t row = s < 8 ? s : (s < 16 ? m - 1 - (s - 8) : rnd() % m); double acc = 0, mag = 0;
        for (uint32_t j = 0; j < n; j++) {
            double wv;
            if (mode == 2) wv = f16_to_f32(dw[(uint64_t)row * n + j]);
            else {
                uint64_t bp = (uint64_t)(n - 1 - j) * k; uint32_t wi = bp >> 5, off = bp & 31;
                uint64_t lo = cw[(uint64_t)row * wpr + wi], hi = wi + 1 < wpr ? cw[(uint64_t)row * wpr + wi + 1] : 0;
                wv = lv[((lo | hi << 32) >> off) & 4095];
            }
            acc += wv * xv[j]; mag += fabs(wv * xv[j]);
        }
        if (mode != 2) { acc *= sv[row]; mag *= sv[row]; }
        double rel = fabs(acc - yv[row]) / (mag + 1e-30); if (rel > max_rel) max_rel = rel; checked++;
    }
    double weights = (double)m * n;
    printf("%s | mode=%d k=%u m=%u n=%u nwg=%u | pipeline %.0f ms | best %.3f ms mean %.3f ms | %.1f G weights/s (best) | max rel err vs CPU ref (%d rows) %.2e\n",
           props.deviceName, mode, k, m, n, nwg, t_pipe * 1e3, best * 1e3, sum / (reps - 1) * 1e3, weights / best / 1e9, checked, max_rel);
    return 0;
}
