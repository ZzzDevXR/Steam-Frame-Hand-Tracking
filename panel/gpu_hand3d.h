#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "camera_cutout.h"
#include "hand_mesh.h"
#include "vk_texture.h"

struct Hand3DInput {
  bool visible = false;
  uint64_t overlay = 0;
  const HandPoseRig* rig = nullptr;
  OutlinePlacement placement{};
  float half_x_m = 0.18f;
  float half_y_m = 0.18f;
  uint8_t flags = 0;
  uint8_t hold = 0;
  HandStyle style = HandStyle::Holo;
  bool cutout = false;
  bool button = false;
  float button_center[3] = {};
  float button_normal[3] = {0, 1, 0};
  float button_radius_m = 0.016f;
  float button_fill = 0;
  bool button_pressed = false;
};

struct Hand3DCameraFrame {
  bool valid = false;
  uint64_t generation = 0;
  const uint8_t* left_plane = nullptr;
  const uint8_t* right_plane = nullptr;
  float head_pose_at_capture[3][4] = {};
};

class GpuHand3D {
 public:
  static constexpr int kEyeSize = 320;
  static constexpr int kTexWidth = kEyeSize * 2;
  static constexpr int kTexHeight = kEyeSize;

  GpuHand3D() = default;
  ~GpuHand3D();
  GpuHand3D(const GpuHand3D&) = delete;
  GpuHand3D& operator=(const GpuHand3D&) = delete;

  bool create(VulkanContext& context, const CameraCutoutRig& rig, std::string& error);
  void destroy();
  bool ready() const { return pipeline_ != VK_NULL_HANDLE; }

  bool render_frame(const Hand3DInput hands[2], const float eyes_pos[2][3], const float current_head_pose[3][4],
                    const Hand3DCameraFrame& camera, float elapsed_s, std::string& error);

 private:
  struct StaticMesh {
    VkBuffer vbuf = VK_NULL_HANDLE;
    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VkBuffer ibuf = VK_NULL_HANDLE;
    VkDeviceMemory imem = VK_NULL_HANDLE;
    uint32_t index_count = 0;
  };

  bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf,
                     VkDeviceMemory& mem, void** mapped, std::string& error);
  bool upload_static_mesh(const hand_assets::SkinnedVertex* verts, size_t vcount, const uint16_t* indices,
                          size_t icount, StaticMesh& out, std::string& error);
  void destroy_static_mesh(VkDevice device, StaticMesh& mesh);

  VulkanContext* context_ = nullptr;
  CameraCutoutRig rig_{};

  VkRenderPass render_pass_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set_ = VK_NULL_HANDLE;

  uint32_t ubo_stride_ = 1536;
  VkBuffer ubo_ = VK_NULL_HANDLE;
  VkDeviceMemory ubo_mem_ = VK_NULL_HANDLE;
  void* ubo_mapped_ = nullptr;

  StaticMesh meshes_[2][2] = {};

  VkImage color_images_[2][2] = {};
  VkDeviceMemory color_mem_[2][2] = {};
  VkImageView color_views_[2][2] = {};
  VkFramebuffer framebuffers_[2][2] = {};
  int next_slot_[2] = {};

  VkImage depth_image_ = VK_NULL_HANDLE;
  VkDeviceMemory depth_mem_ = VK_NULL_HANDLE;
  VkImageView depth_view_ = VK_NULL_HANDLE;

  VkImage cam_images_[2] = {};
  VkDeviceMemory cam_mem_[2] = {};
  VkImageView cam_views_[2] = {};
  VkSampler cam_sampler_ = VK_NULL_HANDLE;
  VkBuffer cam_staging_ = VK_NULL_HANDLE;
  VkDeviceMemory cam_staging_mem_ = VK_NULL_HANDLE;
  uint8_t* cam_staging_mapped_ = nullptr;
  bool cam_initialized_ = false;
  uint64_t uploaded_cam_gen_ = 0;

  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
};
