#include "gpu_hand3d.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "doodle_style.h"
#include "openvr.h"

#ifndef GPU_OUTLINE_SHADER_DIR
#define GPU_OUTLINE_SHADER_DIR "shaders"
#endif

#define GPU_HAND3D_EMBED(symbol, file)                             \
  __asm__(".pushsection .rodata\n"                                 \
          ".balign 16\n"                                           \
          ".global " #symbol "\n"                                  \
          #symbol ":\n"                                            \
          ".incbin \"" GPU_OUTLINE_SHADER_DIR "/" file "\"\n"      \
          ".global " #symbol "_end\n"                              \
          #symbol "_end:\n"                                        \
          ".byte 0\n"                                              \
          ".popsection\n");                                        \
  extern "C" {                                                     \
  extern const unsigned char symbol[];                             \
  extern const unsigned char symbol##_end[];                       \
  }

GPU_HAND3D_EMBED(gpu_hand3d_vert_spv, "hand3d.vert.spv")
GPU_HAND3D_EMBED(gpu_hand3d_frag_spv, "hand3d.frag.spv")

namespace {

constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepthFormat = VK_FORMAT_D16_UNORM;
constexpr VkFormat kCamFormat = VK_FORMAT_R8_UNORM;
constexpr float kNearM = 0.03f;
constexpr float kFarM = 4.0f;
constexpr float kCutoutInflateM = 0.0085f;
constexpr uint32_t kOccluderSlot = 4;
constexpr uint32_t kUboSlots = 8;

struct EyeUniforms {
  float view_proj[16];
  float head_from_world[16];
  float cam0_from_head[16];
  float cam1_from_head[16];
  float cam0_K[4];
  float cam0_kb4[4];
  float cam1_K[4];
  float cam1_kb4[4];
  float cam_dims[4];
  float eye_world[4];
  float ink[4];
  float params[4];
  float time_misc[4];
  float button[4];
  float button_normal[4];
  float resize[hand_assets::kBoneCount][16];
  float dq_real[hand_assets::kBoneCount][4];
  float dq_dual[hand_assets::kBoneCount][4];
};
static_assert(sizeof(EyeUniforms) == 432 + hand_assets::kBoneCount * (64 + 32), "EyeUniforms std140 size mismatch");

std::string vk_err(const char* what, VkResult r) {
  return std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")";
}

VkShaderModule create_shader(VkDevice device, const unsigned char* begin, const unsigned char* end) {
  VkShaderModuleCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  info.codeSize = size_t(end - begin);
  info.pCode = reinterpret_cast<const uint32_t*>(begin);
  VkShaderModule mod = VK_NULL_HANDLE;
  return vkCreateShaderModule(device, &info, nullptr, &mod) == VK_SUCCESS ? mod : VK_NULL_HANDLE;
}

uint32_t align_up(uint32_t value, uint32_t align) { return (value + align - 1u) & ~(align - 1u); }

doodle::Color hue_mix(const doodle::Color& a, const doodle::Color& b, double t) {
  struct Hsv {
    double h, s, v;
  };
  const auto hsv = [](const doodle::Color& c) {
    const double hi = std::max({c.r, c.g, c.b}), lo = std::min({c.r, c.g, c.b}), range = hi - lo;
    double h = 0;
    if (range > 0) {
      h = hi == c.r   ? std::fmod((c.g - c.b) / range + 6.0, 6.0)
          : hi == c.g ? (c.b - c.r) / range + 2.0
                      : (c.r - c.g) / range + 4.0;
    }
    return Hsv{h * 60.0, hi > 0 ? range / hi : 0.0, hi};
  };
  const Hsv x = hsv(a), y = hsv(b);
  const double turn = std::fmod(y.h - x.h + 540.0, 360.0) - 180.0;
  const double h = std::fmod(x.h + turn * t + 360.0, 360.0) / 60.0;
  const double s = x.s + (y.s - x.s) * t, v = x.v + (y.v - x.v) * t;
  const double c = v * s, m = v - c, k = c * (1.0 - std::fabs(std::fmod(h, 2.0) - 1.0));
  const int sector = int(h) % 6;
  const double rgb[6][3] = {{c, k, 0}, {k, c, 0}, {0, c, k}, {0, k, c}, {k, 0, c}, {c, 0, k}};
  return {rgb[sector][0] + m, rgb[sector][1] + m, rgb[sector][2] + m, a.a + (b.a - a.a) * t};
}

doodle::Color status_ink(uint8_t flags, uint8_t hold) {
  doodle::Color ink = doodle::kChalk;
  ink.a = (flags & fho::kLaser) ? 0.96 : 0.80;
  if (flags & fho::kSystemDown) {
    ink = doodle::kOrange;
    ink.a = 0.98;
  } else if (flags & fho::kSystemArmed) {
    ink = hold > 0 ? hue_mix(doodle::kBlue, doodle::kOrange, hold / 255.0) : doodle::kBlue;
    ink.a = 0.96;
  }
  return ink;
}

}

GpuHand3D::~GpuHand3D() { destroy(); }

bool GpuHand3D::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf,
                              VkDeviceMemory& mem, void** mapped, std::string& error) {
  const VkDevice device = context_->device();
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = size;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateBuffer(device, &info, nullptr, &buf);
  if (r != VK_SUCCESS) {
    error = vk_err("vkCreateBuffer", r);
    return false;
  }
  VkMemoryRequirements need{};
  vkGetBufferMemoryRequirements(device, buf, &need);
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = need.size;
  alloc.memoryTypeIndex = context_->findMemoryType(need.memoryTypeBits, props);
  if (alloc.memoryTypeIndex == UINT32_MAX) {
    error = "no suitable Vulkan memory type for buffer";
    return false;
  }
  r = vkAllocateMemory(device, &alloc, nullptr, &mem);
  if (r != VK_SUCCESS) {
    error = vk_err("vkAllocateMemory(buffer)", r);
    return false;
  }
  r = vkBindBufferMemory(device, buf, mem, 0);
  if (r != VK_SUCCESS) {
    error = vk_err("vkBindBufferMemory", r);
    return false;
  }
  if (mapped != nullptr) {
    r = vkMapMemory(device, mem, 0, size, 0, mapped);
    if (r != VK_SUCCESS) {
      error = vk_err("vkMapMemory", r);
      return false;
    }
  }
  return true;
}

bool GpuHand3D::upload_static_mesh(const hand_assets::SkinnedVertex* verts, size_t vcount, const uint16_t* indices,
                                   size_t icount, StaticMesh& out, std::string& error) {
  const VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  void* vp = nullptr;
  const VkDeviceSize vsize = VkDeviceSize(vcount) * sizeof(hand_assets::SkinnedVertex);
  if (!create_buffer(vsize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_props, out.vbuf, out.vmem, &vp, error))
    return false;
  std::memcpy(vp, verts, size_t(vsize));
  vkUnmapMemory(context_->device(), out.vmem);

  void* ip = nullptr;
  const VkDeviceSize isize = VkDeviceSize(icount) * sizeof(uint16_t);
  if (!create_buffer(isize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_props, out.ibuf, out.imem, &ip, error))
    return false;
  std::memcpy(ip, indices, size_t(isize));
  vkUnmapMemory(context_->device(), out.imem);

  out.index_count = uint32_t(icount);
  return true;
}

void GpuHand3D::destroy_static_mesh(VkDevice device, StaticMesh& mesh) {
  if (mesh.ibuf != VK_NULL_HANDLE) vkDestroyBuffer(device, mesh.ibuf, nullptr);
  if (mesh.imem != VK_NULL_HANDLE) vkFreeMemory(device, mesh.imem, nullptr);
  if (mesh.vbuf != VK_NULL_HANDLE) vkDestroyBuffer(device, mesh.vbuf, nullptr);
  if (mesh.vmem != VK_NULL_HANDLE) vkFreeMemory(device, mesh.vmem, nullptr);
  mesh = StaticMesh{};
}

bool GpuHand3D::create(VulkanContext& context, const CameraCutoutRig& rig, std::string& error) {
  destroy();
  context_ = &context;
  rig_ = rig;
  const VkDevice device = context.device();

  const auto fail = [&](const char* what, VkResult r) {
    error = vk_err(what, r);
    destroy();
    return false;
  };
  VkResult r = VK_SUCCESS;

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(context.physicalDevice(), &props);
  const uint32_t ubo_align = std::max<uint32_t>(256u, uint32_t(props.limits.minUniformBufferOffsetAlignment));
  ubo_stride_ = align_up(sizeof(EyeUniforms), ubo_align);

  VkAttachmentDescription attachments[2] = {};
  attachments[0].format = kColorFormat;
  attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

  attachments[1].format = kDepthFormat;
  attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

  const VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  const VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &color_ref;
  subpass.pDepthStencilAttachment = &depth_ref;

  VkSubpassDependency deps[2] = {};
  deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
  deps[0].dstSubpass = 0;
  deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  deps[0].srcAccessMask =
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

  deps[1].srcSubpass = 0;
  deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
  deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;

  VkRenderPassCreateInfo rp_info{};
  rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  rp_info.attachmentCount = 2;
  rp_info.pAttachments = attachments;
  rp_info.subpassCount = 1;
  rp_info.pSubpasses = &subpass;
  rp_info.dependencyCount = 2;
  rp_info.pDependencies = deps;
  r = vkCreateRenderPass(device, &rp_info, nullptr, &render_pass_);
  if (r != VK_SUCCESS) return fail("vkCreateRenderPass", r);

  const VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  if (!create_buffer(VkDeviceSize(ubo_stride_) * kUboSlots, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_props, ubo_,
                     ubo_mem_, &ubo_mapped_, error)) {
    destroy();
    return false;
  }

  {
    std::vector<hand_assets::SkinnedVertex> mirror_v;
    std::vector<uint16_t> mirror_i;
    if (!upload_static_mesh(hand_assets::kHumanVertices, hand_assets::kHumanVertexCount, hand_assets::kHumanIndices,
                            hand_assets::kHumanIndexCount, meshes_[0][1], error)) {
      destroy();
      return false;
    }
    build_mirrored_mesh(hand_assets::kHumanVertices, hand_assets::kHumanVertexCount, hand_assets::kHumanIndices,
                        hand_assets::kHumanIndexCount, mirror_v, mirror_i);
    if (!upload_static_mesh(mirror_v.data(), mirror_v.size(), mirror_i.data(), mirror_i.size(), meshes_[0][0], error)) {
      destroy();
      return false;
    }
    if (!upload_static_mesh(hand_assets::kPawVertices, hand_assets::kPawVertexCount, hand_assets::kPawIndices,
                            hand_assets::kPawIndexCount, meshes_[1][1], error)) {
      destroy();
      return false;
    }
    build_mirrored_mesh(hand_assets::kPawVertices, hand_assets::kPawVertexCount, hand_assets::kPawIndices,
                        hand_assets::kPawIndexCount, mirror_v, mirror_i);
    if (!upload_static_mesh(mirror_v.data(), mirror_v.size(), mirror_i.data(), mirror_i.size(), meshes_[1][0], error)) {
      destroy();
      return false;
    }
  }

  void* cam_ptr = nullptr;
  if (!create_buffer(VkDeviceSize(CameraCutoutClient::kPlaneBytes) * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props,
                     cam_staging_, cam_staging_mem_, &cam_ptr, error)) {
    destroy();
    return false;
  }
  cam_staging_mapped_ = static_cast<uint8_t*>(cam_ptr);
  std::memset(cam_staging_mapped_, 0, CameraCutoutClient::kPlaneBytes * 2);

  for (int c = 0; c < 2; ++c) {
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = kCamFormat;
    ci.extent = {uint32_t(CameraCutoutClient::kWidth), uint32_t(CameraCutoutClient::kHeight), 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    r = vkCreateImage(device, &ci, nullptr, &cam_images_[c]);
    if (r != VK_SUCCESS) return fail("vkCreateImage(cam)", r);

    VkMemoryRequirements need{};
    vkGetImageMemoryRequirements(device, cam_images_[c], &need);
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = need.size;
    alloc.memoryTypeIndex = context.findMemoryType(need.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    r = alloc.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                            : vkAllocateMemory(device, &alloc, nullptr, &cam_mem_[c]);
    if (r != VK_SUCCESS) return fail("vkAllocateMemory(cam)", r);
    vkBindImageMemory(device, cam_images_[c], cam_mem_[c], 0);

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = cam_images_[c];
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = kCamFormat;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(device, &vi, nullptr, &cam_views_[c]);
    if (r != VK_SUCCESS) return fail("vkCreateImageView(cam)", r);
  }

  VkSamplerCreateInfo samp{};
  samp.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samp.magFilter = VK_FILTER_LINEAR;
  samp.minFilter = VK_FILTER_LINEAR;
  samp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  samp.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samp.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  r = vkCreateSampler(device, &samp, nullptr, &cam_sampler_);
  if (r != VK_SUCCESS) return fail("vkCreateSampler", r);

  VkDescriptorSetLayoutBinding bindings[3] = {};
  bindings[0].binding = 0;
  bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  bindings[0].descriptorCount = 1;
  bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  bindings[1].binding = 1;
  bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  bindings[1].descriptorCount = 1;
  bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  bindings[2].binding = 2;
  bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  bindings[2].descriptorCount = 1;
  bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

  VkDescriptorSetLayoutCreateInfo set_info{};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.bindingCount = 3;
  set_info.pBindings = bindings;
  r = vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout_);
  if (r != VK_SUCCESS) return fail("vkCreateDescriptorSetLayout", r);

  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
  };
  VkDescriptorPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = 1;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = pool_sizes;
  r = vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool_);
  if (r != VK_SUCCESS) return fail("vkCreateDescriptorPool", r);

  VkDescriptorSetAllocateInfo ds_alloc{};
  ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_alloc.descriptorPool = descriptor_pool_;
  ds_alloc.descriptorSetCount = 1;
  ds_alloc.pSetLayouts = &set_layout_;
  r = vkAllocateDescriptorSets(device, &ds_alloc, &descriptor_set_);
  if (r != VK_SUCCESS) return fail("vkAllocateDescriptorSets", r);

  const VkDescriptorBufferInfo ubo_info{ubo_, 0, sizeof(EyeUniforms)};
  const VkDescriptorImageInfo img0_info{cam_sampler_, cam_views_[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  const VkDescriptorImageInfo img1_info{cam_sampler_, cam_views_[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet writes[3] = {};
  writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  writes[0].dstSet = descriptor_set_;
  writes[0].dstBinding = 0;
  writes[0].descriptorCount = 1;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  writes[0].pBufferInfo = &ubo_info;

  writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  writes[1].dstSet = descriptor_set_;
  writes[1].dstBinding = 1;
  writes[1].descriptorCount = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &img0_info;

  writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  writes[2].dstSet = descriptor_set_;
  writes[2].dstBinding = 2;
  writes[2].descriptorCount = 1;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[2].pImageInfo = &img1_info;
  vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

  VkPipelineLayoutCreateInfo pl_info{};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 1;
  pl_info.pSetLayouts = &set_layout_;
  r = vkCreatePipelineLayout(device, &pl_info, nullptr, &pipeline_layout_);
  if (r != VK_SUCCESS) return fail("vkCreatePipelineLayout", r);

  const VkShaderModule vert = create_shader(device, gpu_hand3d_vert_spv, gpu_hand3d_vert_spv_end);
  const VkShaderModule frag = create_shader(device, gpu_hand3d_frag_spv, gpu_hand3d_frag_spv_end);
  r = VK_ERROR_INVALID_SHADER_NV;
  if (vert != VK_NULL_HANDLE && frag != VK_NULL_HANDLE) {
    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[0].pName = stages[1].pName = "main";

    VkVertexInputBindingDescription v_bind{};
    v_bind.binding = 0;
    v_bind.stride = sizeof(hand_assets::SkinnedVertex);
    v_bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription v_attrs[5] = {};
    v_attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    v_attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16};
    v_attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32};
    v_attrs[3] = {3, 0, VK_FORMAT_R8G8B8A8_UINT, 48};
    v_attrs[4] = {4, 0, VK_FORMAT_R8G8B8A8_UNORM, 52};

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &v_bind;
    vi.vertexAttributeDescriptionCount = 5;
    vi.pVertexAttributeDescriptions = v_attrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_BACK_BIT;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkGraphicsPipelineCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pi.stageCount = 2;
    pi.pStages = stages;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dyn;
    pi.layout = pipeline_layout_;
    pi.renderPass = render_pass_;
    r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline_);
    if (r != VK_SUCCESS) pipeline_ = VK_NULL_HANDLE;
  }
  if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(device, vert, nullptr);
  if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(device, frag, nullptr);
  if (r != VK_SUCCESS) return fail("creating hand3d graphics pipeline", r);

  {
    VkImageCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    di.imageType = VK_IMAGE_TYPE_2D;
    di.format = kDepthFormat;
    di.extent = {uint32_t(kTexWidth), uint32_t(kTexHeight), 1};
    di.mipLevels = 1;
    di.arrayLayers = 1;
    di.samples = VK_SAMPLE_COUNT_1_BIT;
    di.tiling = VK_IMAGE_TILING_OPTIMAL;
    di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    di.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    di.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    r = vkCreateImage(device, &di, nullptr, &depth_image_);
    if (r != VK_SUCCESS) return fail("vkCreateImage(depth)", r);

    VkMemoryRequirements need{};
    vkGetImageMemoryRequirements(device, depth_image_, &need);
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = need.size;
    alloc.memoryTypeIndex = context.findMemoryType(need.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    r = alloc.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                            : vkAllocateMemory(device, &alloc, nullptr, &depth_mem_);
    if (r != VK_SUCCESS) return fail("vkAllocateMemory(depth)", r);
    vkBindImageMemory(device, depth_image_, depth_mem_, 0);

    VkImageViewCreateInfo dvi{};
    dvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    dvi.image = depth_image_;
    dvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    dvi.format = kDepthFormat;
    dvi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(device, &dvi, nullptr, &depth_view_);
    if (r != VK_SUCCESS) return fail("vkCreateImageView(depth)", r);
  }

  for (int h = 0; h < 2; ++h) {
    for (int s = 0; s < 2; ++s) {
      VkImageCreateInfo ii{};
      ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      ii.imageType = VK_IMAGE_TYPE_2D;
      ii.format = kColorFormat;
      ii.extent = {uint32_t(kTexWidth), uint32_t(kTexHeight), 1};
      ii.mipLevels = 1;
      ii.arrayLayers = 1;
      ii.samples = VK_SAMPLE_COUNT_1_BIT;
      ii.tiling = VK_IMAGE_TILING_OPTIMAL;
      ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      r = vkCreateImage(device, &ii, nullptr, &color_images_[h][s]);
      if (r != VK_SUCCESS) return fail("vkCreateImage(color)", r);

      VkMemoryRequirements need{};
      vkGetImageMemoryRequirements(device, color_images_[h][s], &need);
      VkMemoryAllocateInfo alloc{};
      alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      alloc.allocationSize = need.size;
      alloc.memoryTypeIndex = context.findMemoryType(need.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      r = alloc.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                              : vkAllocateMemory(device, &alloc, nullptr, &color_mem_[h][s]);
      if (r != VK_SUCCESS) return fail("vkAllocateMemory(color)", r);
      vkBindImageMemory(device, color_images_[h][s], color_mem_[h][s], 0);

      VkImageViewCreateInfo vi{};
      vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      vi.image = color_images_[h][s];
      vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vi.format = kColorFormat;
      vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      r = vkCreateImageView(device, &vi, nullptr, &color_views_[h][s]);
      if (r != VK_SUCCESS) return fail("vkCreateImageView(color)", r);

      const VkImageView fb_views[2] = {color_views_[h][s], depth_view_};
      VkFramebufferCreateInfo fi{};
      fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
      fi.renderPass = render_pass_;
      fi.attachmentCount = 2;
      fi.pAttachments = fb_views;
      fi.width = uint32_t(kTexWidth);
      fi.height = uint32_t(kTexHeight);
      fi.layers = 1;
      r = vkCreateFramebuffer(device, &fi, nullptr, &framebuffers_[h][s]);
      if (r != VK_SUCCESS) return fail("vkCreateFramebuffer", r);
    }
  }

  VkCommandBufferAllocateInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbi.commandPool = context.commandPool();
  cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbi.commandBufferCount = 1;
  r = vkAllocateCommandBuffers(device, &cbi, &cmd_);
  if (r != VK_SUCCESS) return fail("vkAllocateCommandBuffers", r);

  VkFenceCreateInfo fi{};
  fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  r = vkCreateFence(device, &fi, nullptr, &fence_);
  if (r != VK_SUCCESS) return fail("vkCreateFence", r);

  cam_initialized_ = false;
  uploaded_cam_gen_ = 0;
  return true;
}

void GpuHand3D::destroy() {
  if (context_ != nullptr && context_->ready()) {
    const VkDevice device = context_->device();
    vkDeviceWaitIdle(device);
    if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device, fence_, nullptr);
    if (cmd_ != VK_NULL_HANDLE) vkFreeCommandBuffers(device, context_->commandPool(), 1, &cmd_);
    for (int h = 0; h < 2; ++h) {
      for (int s = 0; s < 2; ++s) {
        if (framebuffers_[h][s] != VK_NULL_HANDLE) vkDestroyFramebuffer(device, framebuffers_[h][s], nullptr);
        if (color_views_[h][s] != VK_NULL_HANDLE) vkDestroyImageView(device, color_views_[h][s], nullptr);
        if (color_images_[h][s] != VK_NULL_HANDLE) vkDestroyImage(device, color_images_[h][s], nullptr);
        if (color_mem_[h][s] != VK_NULL_HANDLE) vkFreeMemory(device, color_mem_[h][s], nullptr);
      }
    }
    if (depth_view_ != VK_NULL_HANDLE) vkDestroyImageView(device, depth_view_, nullptr);
    if (depth_image_ != VK_NULL_HANDLE) vkDestroyImage(device, depth_image_, nullptr);
    if (depth_mem_ != VK_NULL_HANDLE) vkFreeMemory(device, depth_mem_, nullptr);
    if (cam_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device, cam_sampler_, nullptr);
    for (int c = 0; c < 2; ++c) {
      if (cam_views_[c] != VK_NULL_HANDLE) vkDestroyImageView(device, cam_views_[c], nullptr);
      if (cam_images_[c] != VK_NULL_HANDLE) vkDestroyImage(device, cam_images_[c], nullptr);
      if (cam_mem_[c] != VK_NULL_HANDLE) vkFreeMemory(device, cam_mem_[c], nullptr);
    }
    if (cam_staging_ != VK_NULL_HANDLE) vkDestroyBuffer(device, cam_staging_, nullptr);
    if (cam_staging_mem_ != VK_NULL_HANDLE) vkFreeMemory(device, cam_staging_mem_, nullptr);
    if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline_, nullptr);
    if (pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
    if (descriptor_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    for (int k = 0; k < 2; ++k)
      for (int s = 0; s < 2; ++s) destroy_static_mesh(device, meshes_[k][s]);
    if (ubo_ != VK_NULL_HANDLE) vkDestroyBuffer(device, ubo_, nullptr);
    if (ubo_mem_ != VK_NULL_HANDLE) vkFreeMemory(device, ubo_mem_, nullptr);
    if (render_pass_ != VK_NULL_HANDLE) vkDestroyRenderPass(device, render_pass_, nullptr);
  }
  for (int h = 0; h < 2; ++h) {
    for (int s = 0; s < 2; ++s) {
      framebuffers_[h][s] = VK_NULL_HANDLE;
      color_views_[h][s] = VK_NULL_HANDLE;
      color_images_[h][s] = VK_NULL_HANDLE;
      color_mem_[h][s] = VK_NULL_HANDLE;
    }
    next_slot_[h] = 0;
  }
  for (int k = 0; k < 2; ++k)
    for (int s = 0; s < 2; ++s) meshes_[k][s] = StaticMesh{};
  depth_view_ = VK_NULL_HANDLE;
  depth_image_ = VK_NULL_HANDLE;
  depth_mem_ = VK_NULL_HANDLE;
  cam_sampler_ = VK_NULL_HANDLE;
  for (int c = 0; c < 2; ++c) {
    cam_views_[c] = VK_NULL_HANDLE;
    cam_images_[c] = VK_NULL_HANDLE;
    cam_mem_[c] = VK_NULL_HANDLE;
  }
  cam_staging_ = VK_NULL_HANDLE;
  cam_staging_mem_ = VK_NULL_HANDLE;
  cam_staging_mapped_ = nullptr;
  cam_initialized_ = false;
  uploaded_cam_gen_ = 0;
  fence_ = VK_NULL_HANDLE;
  cmd_ = VK_NULL_HANDLE;
  pipeline_ = VK_NULL_HANDLE;
  pipeline_layout_ = VK_NULL_HANDLE;
  descriptor_pool_ = VK_NULL_HANDLE;
  descriptor_set_ = VK_NULL_HANDLE;
  set_layout_ = VK_NULL_HANDLE;
  ubo_ = VK_NULL_HANDLE;
  ubo_mem_ = VK_NULL_HANDLE;
  ubo_mapped_ = nullptr;
  render_pass_ = VK_NULL_HANDLE;
  context_ = nullptr;
}

bool GpuHand3D::render_frame(const Hand3DInput hands[2], const float eyes_pos[2][3],
                             const float current_head_pose[3][4], const Hand3DCameraFrame& camera, float elapsed_s,
                             std::string& error) {
  if (!ready()) {
    error = "GpuHand3D is not initialized";
    return false;
  }
  bool any_visible = false;
  for (int h = 0; h < 2; ++h)
    if (hands[h].visible && hands[h].overlay != 0 && hands[h].rig != nullptr && hands[h].rig->valid) any_visible = true;
  if (!any_visible) return true;

  const VkDevice device = context_->device();
  const bool need_cam_upload =
      camera.valid && camera.left_plane != nullptr && camera.right_plane != nullptr &&
      (!cam_initialized_ || camera.generation != uploaded_cam_gen_);

  float head_from_world[16];
  invert_rigid_pose(camera.valid ? camera.head_pose_at_capture : current_head_pose, head_from_world);

  bool draw_hand[2] = {};
  int mesh_kind[2] = {};
  int slots[2] = {};
  EyeUniforms hand_u[2][2] = {};
  for (int h = 0; h < 2; ++h) {
    if (!hands[h].visible || hands[h].overlay == 0 || hands[h].rig == nullptr || !hands[h].rig->valid) continue;
    draw_hand[h] = true;
    const bool use_cutout = hands[h].cutout && camera.valid;
    mesh_kind[h] = (!hands[h].cutout && hands[h].style == HandStyle::Paw) ? 1 : 0;
    const int shader_mode = hands[h].cutout ? 4 : int(hands[h].style);

    slots[h] = next_slot_[h];
    next_slot_[h] = 1 - slots[h];

    const doodle::Color ink = status_ink(hands[h].flags, hands[h].hold);
    for (int eye = 0; eye < 2; ++eye) {
      EyeUniforms& u = hand_u[h][eye];
      build_offaxis_view_proj(hands[h].placement, hands[h].half_x_m, hands[h].half_y_m, eyes_pos[eye], kNearM, kFarM,
                              u.view_proj);
      std::memcpy(u.head_from_world, head_from_world, sizeof u.head_from_world);
      std::memcpy(u.cam0_from_head, rig_.cam[0].cam_from_head, sizeof u.cam0_from_head);
      std::memcpy(u.cam1_from_head, rig_.cam[1].cam_from_head, sizeof u.cam1_from_head);
      u.cam0_K[0] = rig_.cam[0].fx;
      u.cam0_K[1] = rig_.cam[0].fy;
      u.cam0_K[2] = rig_.cam[0].cx;
      u.cam0_K[3] = rig_.cam[0].cy;
      std::memcpy(u.cam0_kb4, rig_.cam[0].kb4, sizeof u.cam0_kb4);
      u.cam1_K[0] = rig_.cam[1].fx;
      u.cam1_K[1] = rig_.cam[1].fy;
      u.cam1_K[2] = rig_.cam[1].cx;
      u.cam1_K[3] = rig_.cam[1].cy;
      std::memcpy(u.cam1_kb4, rig_.cam[1].kb4, sizeof u.cam1_kb4);
      u.cam_dims[0] = 1.0f / float(rig_.cam[0].width);
      u.cam_dims[1] = 1.0f / float(rig_.cam[0].height);
      u.cam_dims[2] = 1.0f / float(rig_.cam[1].width);
      u.cam_dims[3] = 1.0f / float(rig_.cam[1].height);
      u.eye_world[0] = eyes_pos[eye][0];
      u.eye_world[1] = eyes_pos[eye][1];
      u.eye_world[2] = eyes_pos[eye][2];
      u.eye_world[3] = use_cutout ? kCutoutInflateM : 0.0f;
      u.ink[0] = float(ink.r);
      u.ink[1] = float(ink.g);
      u.ink[2] = float(ink.b);
      u.ink[3] = float(ink.a);
      u.params[0] = float(shader_mode);
      u.params[1] = float(eye);
      u.params[2] = hands[h].rig->pinch_glow;
      u.params[3] = camera.valid ? 1.0f : 0.0f;
      u.time_misc[0] = elapsed_s;
      u.time_misc[1] = float(h);
      if (hands[h].button) {
        std::memcpy(u.button, hands[h].button_center, sizeof hands[h].button_center);
        u.button[3] = hands[h].button_radius_m;
        std::memcpy(u.button_normal, hands[h].button_normal, sizeof hands[h].button_normal);
        u.time_misc[3] = hands[h].button_pressed ? 2.0f : std::clamp(hands[h].button_fill, 0.0f, 1.0f);
      }
      std::memcpy(u.resize, hands[h].rig->resize, sizeof u.resize);
      std::memcpy(u.dq_real, hands[h].rig->dq_real, sizeof u.dq_real);
      std::memcpy(u.dq_dual, hands[h].rig->dq_dual, sizeof u.dq_dual);

      const size_t offset = size_t(2 * h + eye) * size_t(ubo_stride_);
      std::memcpy(static_cast<uint8_t*>(ubo_mapped_) + offset, &u, sizeof u);
    }
  }

  bool has_occluder[2] = {};
  for (int h = 0; h < 2; ++h) {
    const int o = 1 - h;
    if (!draw_hand[h] || !draw_hand[o]) continue;
    has_occluder[h] = true;
    for (int eye = 0; eye < 2; ++eye) {
      EyeUniforms u = hand_u[h][eye];
      std::memcpy(u.resize, hands[o].rig->resize, sizeof u.resize);
      std::memcpy(u.dq_real, hands[o].rig->dq_real, sizeof u.dq_real);
      std::memcpy(u.dq_dual, hands[o].rig->dq_dual, sizeof u.dq_dual);
      u.eye_world[3] = hand_u[o][eye].eye_world[3];
      u.time_misc[2] = 1.0f;
      u.button[3] = 0;
      const size_t offset = size_t(kOccluderSlot + 2 * h + eye) * size_t(ubo_stride_);
      std::memcpy(static_cast<uint8_t*>(ubo_mapped_) + offset, &u, sizeof u);
    }
  }

  if (need_cam_upload) {
    std::memcpy(cam_staging_mapped_, camera.left_plane, CameraCutoutClient::kPlaneBytes);
    std::memcpy(cam_staging_mapped_ + CameraCutoutClient::kPlaneBytes, camera.right_plane,
                CameraCutoutClient::kPlaneBytes);
  }

  vkResetCommandBuffer(cmd_, 0);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd_, &begin);

  if (!cam_initialized_ || need_cam_upload) {
    VkImageMemoryBarrier to_dst[2] = {};
    for (int c = 0; c < 2; ++c) {
      to_dst[c].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      to_dst[c].oldLayout = cam_initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
      to_dst[c].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      to_dst[c].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_dst[c].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_dst[c].image = cam_images_[c];
      to_dst[c].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      to_dst[c].srcAccessMask = cam_initialized_ ? VK_ACCESS_SHADER_READ_BIT : 0;
      to_dst[c].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    vkCmdPipelineBarrier(cmd_, cam_initialized_ ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, to_dst);

    for (int c = 0; c < 2; ++c) {
      VkBufferImageCopy region{};
      region.bufferOffset = VkDeviceSize(c) * VkDeviceSize(CameraCutoutClient::kPlaneBytes);
      region.bufferRowLength = uint32_t(CameraCutoutClient::kWidth);
      region.bufferImageHeight = uint32_t(CameraCutoutClient::kHeight);
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageOffset = {0, 0, 0};
      region.imageExtent = {uint32_t(CameraCutoutClient::kWidth), uint32_t(CameraCutoutClient::kHeight), 1};
      vkCmdCopyBufferToImage(cmd_, cam_staging_, cam_images_[c], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }

    VkImageMemoryBarrier to_read[2] = {};
    for (int c = 0; c < 2; ++c) {
      to_read[c].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      to_read[c].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      to_read[c].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      to_read[c].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_read[c].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_read[c].image = cam_images_[c];
      to_read[c].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      to_read[c].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      to_read[c].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, to_read);
    cam_initialized_ = true;
    if (need_cam_upload) uploaded_cam_gen_ = camera.generation;
  }

  VkClearValue clears[2] = {};
  clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  clears[1].depthStencil = {1.0f, 0};

  const auto draw_eyes = [&](const StaticMesh& mesh, uint32_t first_slot) {
    const VkDeviceSize v_off = 0;
    vkCmdBindVertexBuffers(cmd_, 0, 1, &mesh.vbuf, &v_off);
    vkCmdBindIndexBuffer(cmd_, mesh.ibuf, 0, VK_INDEX_TYPE_UINT16);
    for (int eye = 0; eye < 2; ++eye) {
      const VkViewport vp{float(eye * kEyeSize), 0.0f, float(kEyeSize), float(kEyeSize), 0.0f, 1.0f};
      const VkRect2D sc{{eye * kEyeSize, 0}, {uint32_t(kEyeSize), uint32_t(kEyeSize)}};
      vkCmdSetViewport(cmd_, 0, 1, &vp);
      vkCmdSetScissor(cmd_, 0, 1, &sc);
      const uint32_t dyn_off = (first_slot + uint32_t(eye)) * ubo_stride_;
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &descriptor_set_, 1,
                              &dyn_off);
      vkCmdDrawIndexed(cmd_, mesh.index_count, 1, 0, 0, 0);
    }
  };

  for (int h = 0; h < 2; ++h) {
    if (!draw_hand[h]) continue;
    VkRenderPassBeginInfo rp{};
    rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass = render_pass_;
    rp.framebuffer = framebuffers_[h][slots[h]];
    rp.renderArea = {{0, 0}, {uint32_t(kTexWidth), uint32_t(kTexHeight)}};
    rp.clearValueCount = 2;
    rp.pClearValues = clears;
    vkCmdBeginRenderPass(cmd_, &rp, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    if (has_occluder[h]) draw_eyes(meshes_[mesh_kind[1 - h]][1 - h], kOccluderSlot + uint32_t(2 * h));
    draw_eyes(meshes_[mesh_kind[h]][h], uint32_t(2 * h));
    vkCmdEndRenderPass(cmd_);
  }

  vkEndCommandBuffer(cmd_);

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd_;
  vkResetFences(device, 1, &fence_);
  VkResult r = vkQueueSubmit(context_->queue(), 1, &submit, fence_);
  if (r != VK_SUCCESS) {
    error = vk_err("vkQueueSubmit", r);
    return false;
  }
  r = vkWaitForFences(device, 1, &fence_, VK_TRUE, 1'000'000'000ull);
  if (r != VK_SUCCESS) {
    error = vk_err("vkWaitForFences", r);
    return false;
  }

  for (int h = 0; h < 2; ++h) {
    if (!draw_hand[h]) continue;
    vr::VRVulkanTextureData_t data{};
    data.m_nImage = reinterpret_cast<uint64_t>(color_images_[h][slots[h]]);
    data.m_pDevice = reinterpret_cast<VkDevice_T*>(device);
    data.m_pPhysicalDevice = reinterpret_cast<VkPhysicalDevice_T*>(context_->physicalDevice());
    data.m_pInstance = reinterpret_cast<VkInstance_T*>(context_->instance());
    data.m_pQueue = reinterpret_cast<VkQueue_T*>(context_->queue());
    data.m_nQueueFamilyIndex = context_->queueFamily();
    data.m_nWidth = uint32_t(kTexWidth);
    data.m_nHeight = uint32_t(kTexHeight);
    data.m_nFormat = kColorFormat;
    data.m_nSampleCount = 1;
    vr::Texture_t texture{&data, vr::TextureType_Vulkan, vr::ColorSpace_Gamma};
    const vr::EVROverlayError ov_err = vr::VROverlay()->SetOverlayTexture(hands[h].overlay, &texture);
    if (ov_err != vr::VROverlayError_None) {
      error = std::string("SetOverlayTexture: ") + vr::VROverlay()->GetOverlayErrorNameFromEnum(ov_err);
      return false;
    }
  }
  return true;
}
