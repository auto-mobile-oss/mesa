// Draws one small scene and writes its pixels: plaincheck SHADER_DIR SCENE [split] [bgra] OUT.
// "split" draws each triangle by itself.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define W 128
#define VK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s: %d\n", #x, r_); exit(2); } } while (0)
#define S(t) .sType = VK_STRUCTURE_TYPE_##t
typedef struct { float x, y, c[4]; } Vert;
static Vert v[60000];
static int n;
static VkPhysicalDevice pd;
static VkDevice d;

static void at(float px, float py) {
  v[n++] = (Vert){px / (W / 2) - 1, py / (W / 2) - 1, {0.2f + px / 256, 0.1f + py / 256, 0.6f, 1}};
}
static void quad(float x0, float y0, float x1, float y1) {
  at(x0, y0); at(x0, y1); at(x1, y1);
  at(x0, y0); at(x1, y1); at(x1, y0);
}
static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags f) {
  VkPhysicalDeviceMemoryProperties p;
  vkGetPhysicalDeviceMemoryProperties(pd, &p);
  for (uint32_t i = 0; i < p.memoryTypeCount; i++)
    if ((bits >> i & 1) && (p.memoryTypes[i].propertyFlags & f) == f) return i;
  exit(2);
}
static VkBuffer buffer(size_t size, VkBufferUsageFlags u, void **map) {
  VkBuffer b;
  VkDeviceMemory m;
  VkMemoryRequirements q;
  VK(vkCreateBuffer(d, &(VkBufferCreateInfo){S(BUFFER_CREATE_INFO), .size = size, .usage = u}, 0, &b));
  vkGetBufferMemoryRequirements(d, b, &q);
  uint32_t t = memtype(q.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VK(vkAllocateMemory(d, &(VkMemoryAllocateInfo){S(MEMORY_ALLOCATE_INFO), .allocationSize = q.size, .memoryTypeIndex = t}, 0, &m));
  VK(vkBindBufferMemory(d, b, m, 0));
  VK(vkMapMemory(d, m, 0, size, 0, map));
  return b;
}
static VkShaderModule shader(const char *dir, const char *name) {
  static uint32_t code[1 << 14];
  char path[4096];
  VkShaderModule m;
  snprintf(path, sizeof path, "%s/%s.spv", dir, name);
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(2); }
  size_t k = fread(code, 1, sizeof code, f);
  fclose(f);
  VK(vkCreateShaderModule(d, &(VkShaderModuleCreateInfo){S(SHADER_MODULE_CREATE_INFO), .codeSize = k, .pCode = code}, 0, &m));
  return m;
}

int main(int argc, char **argv) {
  if (argc < 4) return 2;
  const char *dir = argv[1], *scene = argv[2], *out = argv[argc - 1], *fs = "first";
  int split = 0, bgra = 0, blend = 0, a2c = 0, passes = 1, query = 0;
  for (int i = 3; i < argc - 1; i++) {
    split |= !strcmp(argv[i], "split");
    bgra |= !strcmp(argv[i], "bgra");
  }
  float push[8] = {0.8f, 0.4f, 0.2f, 1, 0.2f, 0.6f, 0.8f, 1};
#define IS(s) (!strcmp(scene, s))
  if (IS("second") || IS("vec3") || IS("swizzle") || IS("inputswizzle")) {
    fs = scene;
    quad(8, 8, 120, 120);
  } else if (IS("first")) {
    quad(8, 8, 120, 120);
  } else if (IS("round")) {
    push[0] = 100.7f / 255;
    push[1] = 50.9f / 255;
    push[2] = 200.6f / 255;
    quad(8, 8, 120, 120);
  } else if (IS("fade")) {
    blend = 1;
    quad(8, 8, 120, 120);
  } else if (IS("coverage")) {
    a2c = 1;
    push[3] = 0;
    quad(8, 8, 120, 120);
  } else if (IS("query")) {
    passes = 3;
    query = 1;
    quad(0, 0, W, W);
  } else if (IS("seam")) {
    // The second triangle has other colors where it meets the first.
    fs = "input";
    quad(8, 8, 120, 120);
    for (int i = 3; i < 5; i++)
      for (int k = 0; k < 3; k++) v[i].c[k] = 1 - v[i].c[k];
  } else if (IS("sliver")) {
    // Pairs of very thin triangles: points of one line, rounded to float.
    srand(1);
    for (int i = 0; i < 4000; i++) {
      float s = 0.3f + rand() % 1000 / 500.0f, t = rand() % 1000 / 100.0f;
      for (int k = 0; k < 6; k++) {
        float x = 1 + rand() % 10000 / 200.0f;
        at(x, x * s + t);
      }
    }
  } else if (IS("nine")) {
    at(8, 8); at(8, 100); at(60, 60);
    at(70, 8); at(60, 100); at(120, 60);
    at(5, 5); at(5, 5); at(5, 5);
  } else {
    return 2;
  }

  VkInstance in;
  uint32_t one = 1;
  VkApplicationInfo app = {S(APPLICATION_INFO), .apiVersion = VK_API_VERSION_1_3};
  VK(vkCreateInstance(&(VkInstanceCreateInfo){S(INSTANCE_CREATE_INFO), .pApplicationInfo = &app}, 0, &in));
  VkResult r = vkEnumeratePhysicalDevices(in, &one, &pd);
  if (r < 0 || !one) return 2;
  VkPhysicalDeviceDriverProperties dp = {S(PHYSICAL_DEVICE_DRIVER_PROPERTIES)};
  VkPhysicalDeviceProperties2 props = {S(PHYSICAL_DEVICE_PROPERTIES_2), .pNext = &dp};
  vkGetPhysicalDeviceProperties2(pd, &props);
  fprintf(stderr, "%s\n", dp.driverInfo);
  VkPhysicalDeviceVulkan13Features f13 = {S(PHYSICAL_DEVICE_VULKAN_1_3_FEATURES), .dynamicRendering = 1};
  VkPhysicalDeviceFeatures feat = {.occlusionQueryPrecise = 1};
  float prio = 1;
  VkDeviceQueueCreateInfo qi = {S(DEVICE_QUEUE_CREATE_INFO), .queueCount = 1, .pQueuePriorities = &prio};
  VkDeviceCreateInfo di = {S(DEVICE_CREATE_INFO), .pNext = &f13, .pEnabledFeatures = &feat, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
  VK(vkCreateDevice(pd, &di, 0, &d));
  VkQueue q;
  vkGetDeviceQueue(d, 0, 0, &q);

  VkFormat fmt = bgra ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
  VkImage img;
  VkImageView view;
  VkMemoryRequirements mr;
  VkDeviceMemory mem;
  VkImageCreateInfo ii = {S(IMAGE_CREATE_INFO), .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {W, W, 1}, .mipLevels = 1, .arrayLayers = 1,
    .samples = VK_SAMPLE_COUNT_1_BIT, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
  VK(vkCreateImage(d, &ii, 0, &img));
  vkGetImageMemoryRequirements(d, img, &mr);
  VK(vkAllocateMemory(d, &(VkMemoryAllocateInfo){S(MEMORY_ALLOCATE_INFO), .allocationSize = mr.size, .memoryTypeIndex = memtype(mr.memoryTypeBits, 0)}, 0, &mem));
  VK(vkBindImageMemory(d, img, mem, 0));
  VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VK(vkCreateImageView(d, &(VkImageViewCreateInfo){S(IMAGE_VIEW_CREATE_INFO), .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt, .subresourceRange = range}, 0, &view));
  void *vmap, *pix;
  VkBuffer vb = buffer(sizeof v, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmap);
  VkBuffer rb = buffer(W * W * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &pix);
  memcpy(vmap, v, sizeof v);

  VkPipelineLayout pl;
  VkPipeline pipe;
  VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
  VK(vkCreatePipelineLayout(d, &(VkPipelineLayoutCreateInfo){S(PIPELINE_LAYOUT_CREATE_INFO), .pushConstantRangeCount = 1, .pPushConstantRanges = &pr}, 0, &pl));
  VkPipelineShaderStageCreateInfo st[2] = {
    {S(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = shader(dir, "v"), .pName = "main"},
    {S(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = shader(dir, fs), .pName = "main"},
  };
  VkVertexInputBindingDescription bind = {0, sizeof(Vert), VK_VERTEX_INPUT_RATE_VERTEX};
  VkVertexInputAttributeDescription attr[2] = {{0, 0, VK_FORMAT_R32G32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8}};
  VkPipelineVertexInputStateCreateInfo vi = {S(PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO), .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &bind,
    .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attr};
  VkPipelineInputAssemblyStateCreateInfo ia = {S(PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO), .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
  VkViewport vp = {0, 0, W, W, 0, 1};
  VkRect2D sc = {{0, 0}, {W, W}};
  VkPipelineViewportStateCreateInfo vs = {S(PIPELINE_VIEWPORT_STATE_CREATE_INFO), .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
  VkPipelineRasterizationStateCreateInfo rs = {S(PIPELINE_RASTERIZATION_STATE_CREATE_INFO), .lineWidth = 1};
  VkPipelineMultisampleStateCreateInfo ms = {S(PIPELINE_MULTISAMPLE_STATE_CREATE_INFO), .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT, .alphaToCoverageEnable = a2c};
  VkPipelineColorBlendAttachmentState ba = {.blendEnable = blend, .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA,
    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA, .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .colorWriteMask = 15};
  VkPipelineColorBlendStateCreateInfo cb = {S(PIPELINE_COLOR_BLEND_STATE_CREATE_INFO), .attachmentCount = 1, .pAttachments = &ba, .blendConstants = {0.1f, 0.2f, 0.9f, 0.3f}};
  VkPipelineRenderingCreateInfo pi = {S(PIPELINE_RENDERING_CREATE_INFO), .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
  VkGraphicsPipelineCreateInfo gp = {S(GRAPHICS_PIPELINE_CREATE_INFO), .pNext = &pi, .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
    .pViewportState = &vs, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb, .layout = pl};
  VK(vkCreateGraphicsPipelines(d, 0, 1, &gp, 0, &pipe));

  VkQueryPool qp;
  VkCommandPool cp;
  VkCommandBuffer c;
  VK(vkCreateQueryPool(d, &(VkQueryPoolCreateInfo){S(QUERY_POOL_CREATE_INFO), .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 1}, 0, &qp));
  VK(vkCreateCommandPool(d, &(VkCommandPoolCreateInfo){S(COMMAND_POOL_CREATE_INFO)}, 0, &cp));
  VK(vkAllocateCommandBuffers(d, &(VkCommandBufferAllocateInfo){S(COMMAND_BUFFER_ALLOCATE_INFO), .commandPool = cp, .commandBufferCount = 1}, &c));
  VK(vkBeginCommandBuffer(c, &(VkCommandBufferBeginInfo){S(COMMAND_BUFFER_BEGIN_INFO)}));
  vkCmdResetQueryPool(c, qp, 0, 1);
  VkImageMemoryBarrier ib = {S(IMAGE_MEMORY_BARRIER), .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
    .image = img, .subresourceRange = range};
  const VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  vkCmdPipelineBarrier(c, all, all, 0, 0, 0, 0, 0, 1, &ib);
  if (query) vkCmdBeginQuery(c, qp, 0, VK_QUERY_CONTROL_PRECISE_BIT);
  VkRenderingAttachmentInfo ca = {S(RENDERING_ATTACHMENT_INFO), .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
    .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.color.float32 = {0.25f, 0.25f, 0.25f, 1}};
  VkRenderingInfo ri = {S(RENDERING_INFO), .renderArea = sc, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &ca};
  VkMemoryBarrier mb = {S(MEMORY_BARRIER), .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  for (int p = 0; p < passes; p++) {
    vkCmdBeginRendering(c, &ri);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(c, 0, 1, &vb, &(VkDeviceSize){0});
    vkCmdPushConstants(c, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, push);
    if (split)
      for (int i = 0; i < n; i += 3) vkCmdDraw(c, 3, 1, i, 0);
    else
      vkCmdDraw(c, n, 1, 0, 0);
    vkCmdEndRendering(c);
    vkCmdPipelineBarrier(c, all, all, 0, 1, &mb, 0, 0, 0, 0);
  }
  if (query) vkCmdEndQuery(c, qp, 0);
  VkBufferImageCopy copy = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, W, 1}};
  vkCmdCopyImageToBuffer(c, img, VK_IMAGE_LAYOUT_GENERAL, rb, 1, &copy);
  VK(vkEndCommandBuffer(c));
  VK(vkQueueSubmit(q, 1, &(VkSubmitInfo){S(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &c}, 0));
  VK(vkQueueWaitIdle(q));
  if (query) {
    uint64_t count = 0;
    VK(vkGetQueryPoolResults(d, qp, 0, 1, 8, &count, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    printf("%llu of %d samples\n", (unsigned long long)count, passes * W * W);
  }
  FILE *f = fopen(out, "wb");
  return !f || fwrite(pix, 4, W * W, f) != W * W || fclose(f);
}
