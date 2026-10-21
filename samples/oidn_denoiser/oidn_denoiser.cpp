/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

//////////////////////////////////////////////////////////////////////////
/*

    Denoising a path traced image with Open Image Denoise on Vulkan (vk_oidn)

    A small path tracer (ray queries in a compute shader) renders a Cornell box and writes, at each
    frame, three images that are accumulated over time:
      - the noisy color (HDR radiance)
      - the albedo of the first visible surface  (guide image)
      - the normal of the first visible surface  (guide image)

    vk_oidn then denoises the color with the help of the guides. The denoising is recorded in the
    same command buffer as the rendering (Denoiser::cmdDenoise), there is no extra submission or
    synchronization with the host.

    Steps (search for #OIDN):
      1. Device creation: enable the extensions and features required by vk_oidn
      2. vkoidn::Context: created once from the Vulkan device (creates the compute pipelines)
      3. vkoidn::Denoiser: created for a resolution and a set of guides (uploads the network weights)
      4. Every frame: barrier, cmdDenoise(), barrier

*/
//////////////////////////////////////////////////////////////////////////

#define VMA_IMPLEMENTATION
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
  {                                                                                                                    \
    printf((format), __VA_ARGS__);                                                                                     \
    printf("\n");                                                                                                      \
  }

#include <algorithm>
#include <array>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vulkan/vulkan_core.h>

#include "shaders/dh_bindings.h"
#include "shaders/shaderio.h"  // Shared between host and device

#include "_autogen/oidn_denoiser.slang.h"
#include "_autogen/tonemapper.slang.h"

#include <nvapp/application.hpp>
#include <nvapp/elem_camera.hpp>
#include <nvapp/elem_default_menu.hpp>
#include <nvapp/elem_default_title.hpp>
#include <nvapp/elem_profiler.hpp>
#include <nvapp/imgui_texture.hpp>
#include <nvgui/camera.hpp>
#include <nvgui/property_editor.hpp>
#include <nvgui/tonemapper.hpp>
#include <nvshaders_host/tonemapper.hpp>
#include <nvutils/camera_manipulator.hpp>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/parameter_parser.hpp>
#include <nvutils/primitives.hpp>
#include <nvutils/profiler.hpp>
#include <nvvk/acceleration_structures.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/context.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/descriptors.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvk/render_target.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/sampler_pool.hpp>
#include <nvvk/staging.hpp>
#include "common/utils.hpp"

// #OIDN: Open Image Denoise on Vulkan
#include <vk_oidn/vk_oidn.h>


// Global: shared by the camera element (input) and the sample (view matrix), created before both
std::shared_ptr<nvutils::CameraManipulator> g_cameraManip{};
// Global: the profiler element and the sample's GPU timeline must outlive the application elements
nvutils::ProfilerManager g_profilerManager;

// Command line options
struct Options
{
  int  view      = 3;    // image displayed (see OidnDenoiser::View)
  int  maxFrames = 100;  // number of accumulated frames
  bool denoise   = true;
  int  quality   = 2;  // 0 fast, 1 balanced, 2 high
  int  guides    = 2;  // 0 color only, 1 + albedo, 2 + albedo and normal
};


class OidnDenoiser : public nvapp::IAppElement
{
  // Images of the render target
  enum
  {
    eImgColor,        // RGBA32F: accumulated noisy color      (denoiser input)
    eImgAlbedo,       // RGBA32F: accumulated albedo           (denoiser guide)
    eImgNormal,       // RGBA32F: accumulated normal           (denoiser guide)
    eImgDenoised,     // RGBA32F: denoised color               (denoiser output)
    eImgColorLdr,     // RGBA8: tonemapped noisy color         (display)
    eImgAlbedoLdr,    // RGBA8: albedo                         (display)
    eImgNormalLdr,    // RGBA8: normal * 0.5 + 0.5             (display)
    eImgDenoisedLdr,  // RGBA8: tonemapped denoised color      (display)
    eImgCount
  };

public:
  // Images that can be displayed in the viewport
  enum View
  {
    eViewNoisy,
    eViewAlbedo,
    eViewNormal,
    eViewDenoised,
    eViewCount
  };

  // Guide images given to the denoiser
  enum Guides
  {
    eGuidesNone,
    eGuidesAlbedo,
    eGuidesAlbedoNormal,
  };

  OidnDenoiser(std::vector<const char*> enabledExtensions, const Options& options)
      : m_enabledExtensions(std::move(enabledExtensions))
      , m_view(options.view)
      , m_quality(options.quality)
      , m_guides(options.guides)
      , m_denoiseEnabled(options.denoise)
      , m_maxFrames(options.maxFrames)
  {
  }
  ~OidnDenoiser() override = default;

  void onAttach(nvapp::Application* app) override
  {
    m_app    = app;
    m_device = m_app->getDevice();

    m_allocator.init({
        .flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice   = app->getPhysicalDevice(),
        .device           = app->getDevice(),
        .instance         = app->getInstance(),
        .vulkanApiVersion = VK_API_VERSION_1_4,
    });

    // Sampler for the tonemapper input
    m_samplerPool.init(m_device);
    NVVK_CHECK(m_samplerPool.acquireSampler(m_linearSampler));
    NVVK_DBG_NAME(m_linearSampler);

    // Offscreen images, all in VK_IMAGE_LAYOUT_GENERAL with storage usage
    NVVK_CHECK(m_renderTarget.init({.alloc        = &m_allocator,
                                    .colorFormats = {VK_FORMAT_R32G32B32A32_SFLOAT,  // accumulated noisy color
                                                     VK_FORMAT_R32G32B32A32_SFLOAT,  // accumulated albedo
                                                     VK_FORMAT_R32G32B32A32_SFLOAT,  // accumulated normal
                                                     VK_FORMAT_R32G32B32A32_SFLOAT,  // denoised color
                                                     VK_FORMAT_R8G8B8A8_UNORM,       // tonemapped noisy color
                                                     VK_FORMAT_R8G8B8A8_UNORM,       // tonemapped albedo
                                                     VK_FORMAT_R8G8B8A8_UNORM,       // tonemapped normal
                                                     VK_FORMAT_R8G8B8A8_UNORM},      // tonemapped denoised color
                                    .debugName    = "OidnDenoiser"}));

    m_tonemapper.init(&m_allocator, std::span<const uint32_t>(tonemapper_slang));

    VkPhysicalDeviceProperties2 prop2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m_asProperties};
    vkGetPhysicalDeviceProperties2(m_app->getPhysicalDevice(), &prop2);

    // GPU timers, shown in the Profiler window and in the settings
    m_profilerTimeline = g_profilerManager.createTimeline({.name = "Primary Timeline"});
    m_profilerGpuTimer.init(m_profilerTimeline, m_device, m_app->getPhysicalDevice(), m_app->getQueue(0).familyIndex, false);

    createScene();
    createVkBuffers();
    createBottomLevelAS();
    createTopLevelAS();
    createCompPipeline();

    // #OIDN 2: the context holds the compute pipelines of the denoiser (created once per device).
    // vk_oidn does not link the Vulkan loader: it gets the functions from vkGet*ProcAddr.
    vkoidn::ContextCreateInfo contextInfo{
        .instance              = m_app->getInstance(),
        .physicalDevice        = m_app->getPhysicalDevice(),
        .device                = m_device,
        .getInstanceProcAddr   = vkGetInstanceProcAddr,
        .getDeviceProcAddr     = vkGetDeviceProcAddr,
        .enabledExtensions     = m_enabledExtensions.data(),
        .enabledExtensionCount = uint32_t(m_enabledExtensions.size()),
    };
    vkoidn::Result result = vkoidn::Context::create(contextInfo, m_oidnContext);
    if(result != vkoidn::Result::eSuccess)
    {
      LOGE("%s: vk_oidn context creation failed: %s\n", __FUNCTION__, vkoidn::getResultString(result));
    }
    else
    {
      LOGI("vk_oidn: %s, tensor cores (VK_KHR_cooperative_matrix): %s\n", m_oidnContext->getDeviceName(),
           m_oidnContext->isCooperativeMatrixEnabled() ? "yes" : "no");
    }
    // The denoiser is created in onResize(), once the size of the images is known
  }

  void onDetach() override
  {
    vkDeviceWaitIdle(m_device);
    destroyResources();
  }

  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) override
  {
    // The application waits for the GPU to be idle before calling onResize()
    NVVK_CHECK(m_renderTarget.update(cmd, size));
    m_imColorLdr.update(m_renderTarget.getUiImageView(eImgColorLdr));
    m_imAlbedoLdr.update(m_renderTarget.getUiImageView(eImgAlbedoLdr));
    m_imNormalLdr.update(m_renderTarget.getUiImageView(eImgNormalLdr));
    m_imDenoisedLdr.update(m_renderTarget.getUiImageView(eImgDenoisedLdr));

    // The denoiser is created for a given size: recreate it (the weights upload is recorded in cmd)
    createDenoiser(cmd);
    resetFrame();
  }

  void onUIRender() override
  {
    namespace PE = nvgui::PropertyEditor;

    bool resetRendering   = false;
    bool recreateDenoiser = false;

    ImGui::Begin("Settings");

    if(ImGui::CollapsingHeader("Denoiser", ImGuiTreeNodeFlags_DefaultOpen))
    {
      PE::begin();
      if(PE::Checkbox("Enable", &m_denoiseEnabled, "Toggle the denoiser (also with the D key over the viewport)"))
        m_denoiseDirty = true;
      ImGui::BeginDisabled(!m_denoiseEnabled);
      static constexpr const char* qualities[] = {"Fast", "Balanced", "High"};
      recreateDenoiser |= PE::Combo("Quality", &m_quality, qualities, IM_ARRAYSIZE(qualities), -1,
                                    "Size of the neural network: Fast is almost twice as fast as High");
      static constexpr const char* guides[] = {"Color only", "Color + Albedo", "Color + Albedo + Normal"};
      recreateDenoiser |=
          PE::Combo("Guides", &m_guides, guides, IM_ARRAYSIZE(guides), -1, "Guide (auxiliary) images given to the denoiser");
      ImGui::EndDisabled();
      PE::end();

      if(m_denoiser)
      {
        // GPU time of the "Denoise" section (kept when the denoiser stops running after convergence)
        nvutils::ProfilerTimeline::TimerInfo info;
        std::string                          apiName;
        if(m_profilerTimeline->getFrameTimerInfo("Denoise", info, apiName) && info.numAveraged > 0)
          m_denoiseTimeMs = info.gpu.average / 1000.0;
        ImGui::TextDisabled("Network: %s, %s", m_denoiser->getWeightsName(),
                            m_oidnContext->isCooperativeMatrixEnabled() ? "tensor cores" : "no tensor cores");
        ImGui::TextDisabled("Memory: %.1f MB, tiles: %u", double(m_denoiser->getMemoryUsage()) / (1024.0 * 1024.0),
                            m_denoiser->getTileCount());
        if(m_denoiseTimeMs > 0.0 && m_denoiseEnabled)
          ImGui::TextDisabled("GPU time: %.2f ms", m_denoiseTimeMs);
      }
      else
      {
        ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Denoiser not available");
      }

      // Thumbnails of the images: click to display one in the viewport
      ImGui::Separator();
      ImGui::TextDisabled("Click an image to display it");
      imageThumbnails();
    }

    if(ImGui::CollapsingHeader("Path Tracer", ImGuiTreeNodeFlags_DefaultOpen))
    {
      PE::begin();
      resetRendering |= PE::SliderInt("Max frames", &m_maxFrames, 1, 10000, "%d", ImGuiSliderFlags_Logarithmic,
                                      "Number of frames accumulated (1 sample per pixel per frame)");
      resetRendering |= PE::SliderInt("Samples per frame", &m_pushConst.samplesPerPixel, 1, 16);
      resetRendering |= PE::SliderInt("Max depth", &m_pushConst.maxDepth, 1, 16);
      resetRendering |= PE::SliderFloat("Light intensity", &m_lightIntensity, 0.1f, 10.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
      resetRendering |=
          PE::SliderFloat("Firefly clamp", &m_pushConst.fireflyClamp, 1.0f, 1000.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
      PE::end();
      ImGui::TextDisabled("Frame: %d / %d", std::min(m_frame + 1, m_maxFrames), m_maxFrames);
    }

    if(ImGui::CollapsingHeader("Tonemapper"))
    {
      nvgui::tonemapperWidget(m_tonemapperData);
    }

    if(ImGui::CollapsingHeader("Camera"))
    {
      nvgui::CameraWidget(g_cameraManip);
    }

    ImGui::End();

    if(recreateDenoiser)
    {
      // The previous denoiser may still be used by frames in flight
      vkDeviceWaitIdle(m_device);
      VkCommandBuffer cmd = m_app->createTempCmdBuffer();
      createDenoiser(cmd);
      m_app->submitAndWaitTempCmdBuffer(cmd);
    }
    if(resetRendering)
      resetFrame();

    {  // Rendering viewport
      ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
      ImGui::Begin("Viewport");

      if(ImGui::IsWindowHovered() && ImGui::IsKeyPressed(ImGuiKey_D, false))
      {
        m_denoiseEnabled = !m_denoiseEnabled;
        m_denoiseDirty   = true;
      }

      const ImVec2 corner = ImGui::GetCursorScreenPos();
      ImGui::Image(getViewTexture(getDisplayedView()), ImGui::GetContentRegionAvail());

      // Name of the displayed image
      static constexpr const char* viewNames[] = {"Noisy", "Albedo", "Normal", "Denoised"};
      ImGui::SetCursorScreenPos(ImVec2(corner.x + 8, corner.y + 8));
      ImGui::TextColored(ImVec4(1, 1, 1, 0.8f), "%s (frame %d)", viewNames[getDisplayedView()], std::min(m_frame + 1, m_maxFrames));

      ImGui::End();
      ImGui::PopStyleVar();
    }
  }

  void onRender(VkCommandBuffer cmd) override
  {
    NVVK_DBG_SCOPE(cmd);
    m_profilerTimeline->frameAdvance();

    const VkExtent2D size = m_renderTarget.getSize();

    // Path tracing: adds one frame to the accumulated color, albedo and normal
    const bool traced = updateFrame();
    if(traced)
    {
      nvvk::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Path trace");

      shaderio::CameraInfo cameraInfo{.projInv = glm::inverse(g_cameraManip->getPerspectiveMatrix()),
                                      .viewInv = glm::inverse(g_cameraManip->getViewMatrix())};
      vkCmdUpdateBuffer(cmd, m_bCameraInfo.buffer, 0, sizeof(shaderio::CameraInfo), &cameraInfo);
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

      m_pushConst.frame          = m_frame;
      m_pushConst.light          = m_light;
      m_pushConst.light.emission = m_light.emission * m_lightIntensity;

      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
      pushDescriptorSet(cmd);
      vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::PushConstant), &m_pushConst);
      vkCmdDispatch(cmd, (size.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, (size.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, 1);
    }

    // #OIDN 4: denoise when the accumulated images changed (or a denoiser setting changed)
    const bool denoise = m_denoiseEnabled && m_denoiser && (traced || m_denoiseDirty);
    if(denoise)
    {
      nvvk::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Denoise");

      // Before: the color and the guides written by the path tracer must be visible to compute reads
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

      // The images are passed as storage image views (VK_IMAGE_LAYOUT_GENERAL); RGBA images use
      // the RGB channels. Buffers (by device address) can be used instead.
      constexpr VkFormat    format = VK_FORMAT_R32G32B32A32_SFLOAT;
      vkoidn::DenoiseInputs inputs;
      inputs.colorView  = {m_renderTarget.getColorAttachmentView(eImgColor), format};
      inputs.outputView = {m_renderTarget.getColorAttachmentView(eImgDenoised), format};
      if(m_guides >= eGuidesAlbedo)
        inputs.albedoView = {m_renderTarget.getColorAttachmentView(eImgAlbedo), format};
      if(m_guides >= eGuidesAlbedoNormal)
        inputs.normalView = {m_renderTarget.getColorAttachmentView(eImgNormal), format};
      // inputs.inputScale: NaN (default) = automatic exposure, computed on the GPU

      const vkoidn::Result result = m_denoiser->cmdDenoise(cmd, inputs);
      if(result != vkoidn::Result::eSuccess)
        LOGE("%s: cmdDenoise failed (%ux%u): %s\n", __FUNCTION__, size.width, size.height, vkoidn::getResultString(result));

      // After: the denoised image is written by compute shaders (barrier below)
      m_denoiseDirty = false;
    }

    // Tonemap the noisy and denoised images for display
    {
      nvvk::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Tonemap");
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      m_tonemapper.runCompute(cmd, size, m_tonemapperData,
                              m_renderTarget.getColorSampleDescriptorImageInfo(eImgColor, m_linearSampler),
                              m_renderTarget.getColorSampleDescriptorImageInfo(eImgColorLdr));
      if(m_denoiseEnabled && m_denoiser)
        m_tonemapper.runCompute(cmd, size, m_tonemapperData,
                                m_renderTarget.getColorSampleDescriptorImageInfo(eImgDenoised, m_linearSampler),
                                m_renderTarget.getColorSampleDescriptorImageInfo(eImgDenoisedLdr));
    }
  }

  void onLastHeadlessFrame() override
  {
    const int image = getViewImage(getDisplayedView());
    m_app->saveImageToFile(m_renderTarget.getColorImage(image), m_renderTarget.getSize(),
                           nvutils::getExecutablePath().replace_extension(".jpg").string());
  }

private:
  //--------------------------------------------------------------------------------------------------
  // #OIDN 3: the denoiser is created for a resolution and a set of guide images. Creating it
  // records the upload of the network weights into cmd, which must be executed before the first
  // cmdDenoise(). Larger images than the default limit are processed in tiles.
  //
  void createDenoiser(VkCommandBuffer cmd)
  {
    m_denoiser.reset();
    m_denoiseDirty = true;
    if(!m_oidnContext)
      return;

    const VkExtent2D           size = m_renderTarget.getSize();
    vkoidn::DenoiserCreateInfo info{
        .width   = size.width,
        .height  = size.height,
        .hdr     = true,  // the color is HDR radiance
        .albedo  = m_guides >= eGuidesAlbedo,
        .normal  = m_guides >= eGuidesAlbedoNormal,
        .quality = vkoidn::Quality(m_quality),
    };
    const vkoidn::Result result = vkoidn::Denoiser::create(*m_oidnContext, cmd, info, m_denoiser);
    if(result != vkoidn::Result::eSuccess)
      LOGE("%s: vk_oidn denoiser creation failed (%ux%u, quality %d, guides %d): %s\n", __FUNCTION__, size.width,
           size.height, m_quality, m_guides, vkoidn::getResultString(result));
  }

  // Image shown in the viewport: the noisy image when the denoiser is off
  View getDisplayedView() const
  {
    if(m_view == eViewDenoised && !(m_denoiseEnabled && m_denoiser))
      return eViewNoisy;
    return View(m_view);
  }

  int getViewImage(View view) const
  {
    static constexpr int images[] = {eImgColorLdr, eImgAlbedoLdr, eImgNormalLdr, eImgDenoisedLdr};
    return images[view];
  }

  const nvapp::ImTexture& getViewTexture(View view) const
  {
    const nvapp::ImTexture* textures[] = {&m_imColorLdr, &m_imAlbedoLdr, &m_imNormalLdr, &m_imDenoisedLdr};
    return *textures[view];
  }

  //--------------------------------------------------------------------------------------------------
  // Clickable thumbnails of the noisy color, the two guides and the denoised result.
  // The selected one is highlighted and displayed in the viewport.
  //
  void imageThumbnails()
  {
    static constexpr const char* labels[]       = {"Noisy", "Albedo", "Normal", "Denoised"};
    static constexpr ImVec4      highlightColor = ImVec4(118.f / 255.f, 185.f / 255.f, 0.f, 1.f);

    const float  spacing = ImGui::GetStyle().ItemSpacing.x;
    const float  width   = std::min(100.0f, (ImGui::GetContentRegionAvail().x - spacing) * 0.5f - 10.0f);
    const ImVec2 thumbSize(width, width / std::max(m_renderTarget.getAspectRatio(), 0.01f));

    const View displayed = getDisplayedView();
    for(int v = 0; v < eViewCount; v++)
    {
      // Guides not used by the denoiser and the denoised image when disabled are dimmed
      const bool unused = (v == eViewAlbedo && m_guides < eGuidesAlbedo) || (v == eViewNormal && m_guides < eGuidesAlbedoNormal);
      const bool disabled = v == eViewDenoised && !(m_denoiseEnabled && m_denoiser);

      if(v % 2 != 0)
        ImGui::SameLine();
      ImGui::BeginGroup();
      ImGui::BeginDisabled(disabled);

      const ImVec4 selectedColor = (v == displayed) ? highlightColor : ImGui::GetStyleColorVec4(ImGuiCol_Button);
      ImGui::PushStyleColor(ImGuiCol_Button, selectedColor);
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                            ImVec4(selectedColor.x * 1.2f, selectedColor.y * 1.2f, selectedColor.z * 1.2f, 1.f));
      ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3, 3));
      ImGui::PushID(v);
      const ImVec4 tint = unused ? ImVec4(1, 1, 1, 0.35f) : ImVec4(1, 1, 1, 1);
      if(ImGui::ImageButton("##thumb", getViewTexture(View(v)), thumbSize, ImVec2(0, 0), ImVec2(1, 1), ImVec4(0, 0, 0, 0), tint))
        m_view = v;
      ImGui::PopID();
      ImGui::PopStyleVar();
      ImGui::PopStyleColor(2);

      if(unused)
        ImGui::TextDisabled("%s (unused)", labels[v]);
      else if(disabled)
        ImGui::TextDisabled("%s (off)", labels[v]);
      else
        ImGui::Text("%s", labels[v]);

      ImGui::EndDisabled();
      ImGui::EndGroup();
    }
  }

  //--------------------------------------------------------------------------------------------------
  // Cornell box: 2 x 2 x 2 units, open on +Z, with an area light below the ceiling
  //
  void createScene()
  {
    enum
    {
      eMatWhite,
      eMatRed,
      eMatGreen,
      eMatLight,
      eMatGlass
    };
    m_materials = {
        {.albedo = {0.73f, 0.73f, 0.73f}},
        {.albedo = {0.65f, 0.05f, 0.05f}},
        {.albedo = {0.12f, 0.45f, 0.15f}},
        {.albedo = {0.78f, 0.78f, 0.78f}, .emission = {17.0f, 12.0f, 4.0f}},
        {.albedo = {1.0f, 1.0f, 1.0f}, .ior = 1.5f},
    };

    enum
    {
      eMeshPlane,
      eMeshCube,
      eMeshSphere
    };
    m_meshes.push_back(nvutils::createPlane(1, 1.0f, 1.0f));  // XZ plane, normal +Y
    m_meshes.push_back(nvutils::createCube(1.0f, 1.0f, 1.0f));
    m_meshes.push_back(nvutils::createSphereUv(0.5f, 64, 32));

    auto addNode = [&](int mesh, int material, glm::vec3 translation, glm::quat rotation, glm::vec3 scale) {
      nvutils::Node& node = m_nodes.emplace_back();
      node.mesh           = mesh;
      node.material       = material;
      node.translation    = translation;
      node.rotation       = rotation;
      node.scale          = scale;
    };
    const glm::vec3 wallScale = {2.0f, 1.0f, 2.0f};
    const glm::vec3 xAxis = {1, 0, 0}, yAxis = {0, 1, 0}, zAxis = {0, 0, 1};
    const glm::quat noRotation = glm::quat(1, 0, 0, 0);

    addNode(eMeshPlane, eMatWhite, {0, 0, 0}, noRotation, wallScale);                                     // floor
    addNode(eMeshPlane, eMatWhite, {0, 2, 0}, glm::angleAxis(glm::pi<float>(), xAxis), wallScale);        // ceiling
    addNode(eMeshPlane, eMatWhite, {0, 1, -1}, glm::angleAxis(glm::half_pi<float>(), xAxis), wallScale);  // back
    addNode(eMeshPlane, eMatRed, {-1, 1, 0}, glm::angleAxis(-glm::half_pi<float>(), zAxis), wallScale);   // left
    addNode(eMeshPlane, eMatGreen, {1, 1, 0}, glm::angleAxis(glm::half_pi<float>(), zAxis), wallScale);   // right
    addNode(eMeshCube, eMatWhite, {-0.33f, 0.6f, -0.28f}, glm::angleAxis(glm::radians(18.0f), yAxis), {0.6f, 1.2f, 0.6f});
    addNode(eMeshSphere, eMatGlass, {0.34f, 0.35f, 0.36f}, noRotation, {0.7f, 0.7f, 0.7f});  // glass sphere

    // Area light, slightly below the ceiling and facing down
    const glm::vec2 lightSize = {0.47f, 0.38f};
    const float     lightY    = 1.999f;
    addNode(eMeshPlane, eMatLight, {0, lightY, 0}, glm::angleAxis(glm::pi<float>(), xAxis),
            {lightSize.x, 1.0f, lightSize.y});
    m_light.corner   = {-0.5f * lightSize.x, lightY, -0.5f * lightSize.y};
    m_light.edgeU    = {lightSize.x, 0, 0};
    m_light.edgeV    = {0, 0, lightSize.y};  // cross(edgeU, edgeV) points down
    m_light.emission = m_materials[eMatLight].emission;

    // Camera in front of the open side
    g_cameraManip->setClipPlanes({0.01F, 100.0F});
    g_cameraManip->setFov(40.0);
    g_cameraManip->setLookat({0.0, 1.0, 3.75}, {0.0, 1.0, 0.0}, {0.0, 1.0, 0.0});

    m_pushConst.maxDepth        = 8;
    m_pushConst.samplesPerPixel = 1;
    m_pushConst.fireflyClamp    = 100.0f;
  }

  //--------------------------------------------------------------------------------------------------
  // Geometry, instances, materials and camera buffers
  //
  void createVkBuffers()
  {
    VkCommandBuffer       cmd = m_app->createTempCmdBuffer();
    nvvk::StagingUploader uploader;
    uploader.init(&m_allocator, true);

    const VkBufferUsageFlags2 rtUsage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT
                                        | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    m_bMeshes.resize(m_meshes.size());
    std::vector<shaderio::PrimMeshInfo> primInfo;
    for(size_t i = 0; i < m_meshes.size(); i++)
    {
      PrimitiveMeshVk& m = m_bMeshes[i];
      NVVK_CHECK(m_allocator.createBuffer(m.vertices, std::span(m_meshes[i].vertices).size_bytes(), rtUsage));
      NVVK_CHECK(m_allocator.createBuffer(m.indices, std::span(m_meshes[i].triangles).size_bytes(), rtUsage));
      NVVK_CHECK(uploader.appendBuffer(m.vertices, 0, std::span(m_meshes[i].vertices)));
      NVVK_CHECK(uploader.appendBuffer(m.indices, 0, std::span(m_meshes[i].triangles)));
      NVVK_DBG_NAME(m.vertices.buffer);
      NVVK_DBG_NAME(m.indices.buffer);
      primInfo.push_back({.vertexAddress = m.vertices.address, .indexAddress = m.indices.address});
    }
    NVVK_CHECK(m_allocator.createBuffer(m_bPrimInfo, std::span(primInfo).size_bytes(), rtUsage));
    NVVK_CHECK(uploader.appendBuffer(m_bPrimInfo, 0, std::span(primInfo)));
    NVVK_DBG_NAME(m_bPrimInfo.buffer);

    NVVK_CHECK(m_allocator.createBuffer(m_bCameraInfo, sizeof(shaderio::CameraInfo),
                                        VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST));
    NVVK_DBG_NAME(m_bCameraInfo.buffer);

    std::vector<shaderio::InstanceInfo> instInfo;
    for(const nvutils::Node& node : m_nodes)
      instInfo.push_back({.transform = node.localMatrix(), .materialID = node.material});
    NVVK_CHECK(m_allocator.createBuffer(m_bInstInfo, std::span(instInfo).size_bytes(),
                                        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_CHECK(uploader.appendBuffer(m_bInstInfo, 0, std::span(instInfo)));
    NVVK_DBG_NAME(m_bInstInfo.buffer);

    NVVK_CHECK(m_allocator.createBuffer(m_bMaterials, std::span(m_materials).size_bytes(),
                                        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_CHECK(uploader.appendBuffer(m_bMaterials, 0, std::span(m_materials)));
    NVVK_DBG_NAME(m_bMaterials.buffer);

    const shaderio::SceneInfo sceneInfo{
        .materialAddress = m_bMaterials.address,
        .instInfoAddress = m_bInstInfo.address,
        .primInfoAddress = m_bPrimInfo.address,
    };
    NVVK_CHECK(m_allocator.createBuffer(m_bSceneInfo, sizeof(shaderio::SceneInfo), VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT));
    NVVK_CHECK(uploader.appendBuffer(m_bSceneInfo, 0, std::span(&sceneInfo, 1)));
    NVVK_DBG_NAME(m_bSceneInfo.buffer);

    uploader.cmdUploadAppended(cmd);
    m_app->submitAndWaitTempCmdBuffer(cmd);
    uploader.deinit();
  }

  //--------------------------------------------------------------------------------------------------
  // One BLAS per mesh
  //
  void createBottomLevelAS()
  {
    std::vector<nvvk::AccelerationStructureBuildData> blasData(m_meshes.size());
    m_bottomAs.resize(m_meshes.size());

    VkDeviceSize maxScratchSize = 0;
    for(size_t i = 0; i < m_meshes.size(); i++)
    {
      const nvutils::PrimitiveMesh& prim = m_meshes[i];

      VkAccelerationStructureGeometryTrianglesDataKHR triangles{
          .sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData   = {.deviceAddress = m_bMeshes[i].vertices.address},
          .vertexStride = sizeof(nvutils::PrimitiveVertex),
          .maxVertex    = uint32_t(prim.vertices.size()) - 1,
          .indexType    = VK_INDEX_TYPE_UINT32,
          .indexData    = {.deviceAddress = m_bMeshes[i].indices.address},
      };
      nvvk::AccelerationStructureGeometryInfo geometry;
      geometry.geometry  = {.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                            .geometry     = {.triangles = triangles},
                            .flags        = VK_GEOMETRY_OPAQUE_BIT_KHR};
      geometry.rangeInfo = {.primitiveCount = uint32_t(prim.triangles.size())};

      blasData[i].asType = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      blasData[i].addGeometry(geometry);
      const VkAccelerationStructureBuildSizesInfoKHR sizeInfo =
          blasData[i].finalizeGeometry(m_device, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
      maxScratchSize = std::max(maxScratchSize, sizeInfo.buildScratchSize);
    }

    nvvk::Buffer scratchBuffer;
    NVVK_CHECK(m_allocator.createBuffer(scratchBuffer, maxScratchSize,
                                        VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                                        VMA_MEMORY_USAGE_AUTO, {}, m_asProperties.minAccelerationStructureScratchOffsetAlignment));

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();
    for(size_t i = 0; i < m_bottomAs.size(); i++)
    {
      NVVK_CHECK(m_allocator.createAcceleration(m_bottomAs[i], blasData[i].makeCreateInfo()));
      NVVK_DBG_NAME(m_bottomAs[i].accel);
      blasData[i].cmdBuildAccelerationStructure(cmd, m_bottomAs[i].accel, scratchBuffer.address);
    }
    m_app->submitAndWaitTempCmdBuffer(cmd);
    m_allocator.destroyBuffer(scratchBuffer);
  }

  //--------------------------------------------------------------------------------------------------
  // TLAS with one instance per node
  //
  void createTopLevelAS()
  {
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    for(const nvutils::Node& node : m_nodes)
    {
      instances.push_back({.transform                      = nvvk::toTransformMatrixKHR(node.localMatrix()),
                           .instanceCustomIndex            = uint32_t(node.mesh),  // mesh of the instance
                           .mask                           = 0xFF,
                           .flags                          = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
                           .accelerationStructureReference = m_bottomAs[node.mesh].address});
    }

    VkCommandBuffer       cmd = m_app->createTempCmdBuffer();
    nvvk::StagingUploader uploader;
    uploader.init(&m_allocator);

    nvvk::Buffer instancesBuffer;
    NVVK_CHECK(m_allocator.createBuffer(instancesBuffer, std::span(instances).size_bytes(),
                                        VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT
                                            | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
    NVVK_CHECK(uploader.appendBuffer(instancesBuffer, 0, std::span(instances)));
    uploader.cmdUploadAppended(cmd);
    nvvk::accelerationStructureBarrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);

    nvvk::AccelerationStructureBuildData tlasData;
    tlasData.asType = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlasData.addGeometry(tlasData.makeInstanceGeometry(instances.size(), instancesBuffer.address));
    const VkAccelerationStructureBuildSizesInfoKHR sizeInfo =
        tlasData.finalizeGeometry(m_device, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    nvvk::Buffer scratchBuffer;
    NVVK_CHECK(m_allocator.createBuffer(scratchBuffer, sizeInfo.buildScratchSize,
                                        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
                                        VMA_MEMORY_USAGE_AUTO, {}, m_asProperties.minAccelerationStructureScratchOffsetAlignment));
    NVVK_CHECK(m_allocator.createAcceleration(m_topAs, tlasData.makeCreateInfo()));
    NVVK_DBG_NAME(m_topAs.accel);
    tlasData.cmdBuildAccelerationStructure(cmd, m_topAs.accel, scratchBuffer.address);
    nvvk::accelerationStructureBarrier(cmd, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

    m_app->submitAndWaitTempCmdBuffer(cmd);
    uploader.deinit();
    m_allocator.destroyBuffer(instancesBuffer);
    m_allocator.destroyBuffer(scratchBuffer);
  }

  //--------------------------------------------------------------------------------------------------
  // Path tracing compute pipeline, using push descriptors
  //
  void createCompPipeline()
  {
    m_descriptorBinding.addBinding(B_tlas, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_colorImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_albedoImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_normalImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_albedoDisplay, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_normalDisplay, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_cameraInfo, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL);
    m_descriptorBinding.addBinding(B_sceneDesc, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL);
    NVVK_CHECK(m_descriptorBinding.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                                             &m_descriptorSetLayout));
    NVVK_DBG_NAME(m_descriptorSetLayout);

    const VkPushConstantRange pushConstant{.stageFlags = VK_SHADER_STAGE_ALL, .offset = 0, .size = sizeof(shaderio::PushConstant)};
    NVVK_CHECK(nvvk::createPipelineLayout(m_device, &m_pipelineLayout, {m_descriptorSetLayout}, {pushConstant}));

    VkShaderModuleCreateInfo    moduleInfo = nvsamples::getShaderModuleCreateInfo(oidn_denoiser_slang);
    VkComputePipelineCreateInfo cpCreateInfo{
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .pNext = &moduleInfo,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .pName = "main"},
        .layout = m_pipelineLayout,
    };
    NVVK_CHECK(vkCreateComputePipelines(m_device, {}, 1, &cpCreateInfo, nullptr, &m_pipeline));
    NVVK_DBG_NAME(m_pipeline);
  }

  void pushDescriptorSet(VkCommandBuffer cmd)
  {
    nvvk::WriteSetContainer writes{};
    writes.append(m_descriptorBinding.getWriteSet(B_tlas), m_topAs);
    writes.append(m_descriptorBinding.getWriteSet(B_colorImage), m_renderTarget.getColorAttachmentView(eImgColor),
                  VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_descriptorBinding.getWriteSet(B_albedoImage), m_renderTarget.getColorAttachmentView(eImgAlbedo),
                  VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_descriptorBinding.getWriteSet(B_normalImage), m_renderTarget.getColorAttachmentView(eImgNormal),
                  VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_descriptorBinding.getWriteSet(B_albedoDisplay),
                  m_renderTarget.getColorAttachmentView(eImgAlbedoLdr), VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_descriptorBinding.getWriteSet(B_normalDisplay),
                  m_renderTarget.getColorAttachmentView(eImgNormalLdr), VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_descriptorBinding.getWriteSet(B_cameraInfo), m_bCameraInfo);
    writes.append(m_descriptorBinding.getWriteSet(B_sceneDesc), m_bSceneInfo);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, uint32_t(writes.size()), writes.data());
  }

  //--------------------------------------------------------------------------------------------------
  // Restarts the accumulation
  void resetFrame() { m_frame = -1; }

  // Restarts the accumulation when the camera changed, and advances the frame.
  // Returns false when all frames have been accumulated.
  bool updateFrame()
  {
    const glm::dmat4& viewMatrix = g_cameraManip->getViewMatrix();
    const double      fov        = g_cameraManip->getFov();
    if(m_refViewMatrix != viewMatrix || m_refFov != fov)
    {
      resetFrame();
      m_refViewMatrix = viewMatrix;
      m_refFov        = fov;
    }
    if(m_frame >= m_maxFrames - 1)
      return false;
    m_frame++;
    return true;
  }

  void destroyResources()
  {
    // #OIDN: release the denoiser and the context before the device
    m_denoiser.reset();
    m_oidnContext.reset();

    for(PrimitiveMeshVk& m : m_bMeshes)
    {
      m_allocator.destroyBuffer(m.vertices);
      m_allocator.destroyBuffer(m.indices);
    }
    m_allocator.destroyBuffer(m_bCameraInfo);
    m_allocator.destroyBuffer(m_bPrimInfo);
    m_allocator.destroyBuffer(m_bSceneInfo);
    m_allocator.destroyBuffer(m_bInstInfo);
    m_allocator.destroyBuffer(m_bMaterials);
    for(nvvk::AccelerationStructure& b : m_bottomAs)
      m_allocator.destroyAcceleration(b);
    m_allocator.destroyAcceleration(m_topAs);

    m_imColorLdr.deinit();
    m_imAlbedoLdr.deinit();
    m_imNormalLdr.deinit();
    m_imDenoisedLdr.deinit();
    m_renderTarget.deinit();

    vkDestroyPipeline(m_device, m_pipeline, nullptr);
    vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(m_device, m_descriptorSetLayout, nullptr);

    m_profilerGpuTimer.deinit();
    g_profilerManager.destroyTimeline(m_profilerTimeline);

    m_samplerPool.deinit();
    m_tonemapper.deinit();
    m_allocator.deinit();
  }

  //--------------------------------------------------------------------------------------------------
  nvapp::Application*      m_app{};
  VkDevice                 m_device{};
  nvvk::ResourceAllocator  m_allocator;
  nvshaders::Tonemapper    m_tonemapper{};
  shaderio::TonemapperData m_tonemapperData;
  nvvk::RenderTarget       m_renderTarget;
  VkSampler                m_linearSampler{};
  nvvk::SamplerPool        m_samplerPool{};

  // ImGui textures of the displayable images (viewport and thumbnails)
  nvapp::ImTexture m_imColorLdr;
  nvapp::ImTexture m_imAlbedoLdr;
  nvapp::ImTexture m_imNormalLdr;
  nvapp::ImTexture m_imDenoisedLdr;

  // #OIDN: denoiser objects and settings
  std::vector<const char*>          m_enabledExtensions;  // device extensions (tells vk_oidn what it can use)
  std::unique_ptr<vkoidn::Context>  m_oidnContext;
  std::unique_ptr<vkoidn::Denoiser> m_denoiser;
  int                               m_view{eViewDenoised};
  int                               m_quality{int(vkoidn::Quality::eHigh)};
  int                               m_guides{eGuidesAlbedoNormal};
  bool                              m_denoiseEnabled{true};
  bool                              m_denoiseDirty{true};  // denoise even if no new frame was traced
  double                            m_denoiseTimeMs{0.0};  // last measured GPU time of the denoiser

  // Scene
  struct PrimitiveMeshVk
  {
    nvvk::Buffer vertices;
    nvvk::Buffer indices;
  };
  std::vector<nvutils::PrimitiveMesh> m_meshes;
  std::vector<nvutils::Node>          m_nodes;
  std::vector<shaderio::Material>     m_materials;
  shaderio::Light                     m_light{};
  float                               m_lightIntensity{1.0f};
  std::vector<PrimitiveMeshVk>        m_bMeshes;
  nvvk::Buffer                        m_bCameraInfo;
  nvvk::Buffer                        m_bPrimInfo;
  nvvk::Buffer                        m_bSceneInfo;
  nvvk::Buffer                        m_bInstInfo;
  nvvk::Buffer                        m_bMaterials;

  std::vector<nvvk::AccelerationStructure> m_bottomAs;
  nvvk::AccelerationStructure              m_topAs;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR m_asProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};

  // Path tracing pipeline
  shaderio::PushConstant   m_pushConst{};
  nvvk::DescriptorBindings m_descriptorBinding{};
  VkDescriptorSetLayout    m_descriptorSetLayout{};
  VkPipelineLayout         m_pipelineLayout{};
  VkPipeline               m_pipeline{};

  // Accumulation
  int        m_frame{-1};
  int        m_maxFrames{100};
  glm::dmat4 m_refViewMatrix{0.0};
  double     m_refFov{0.0};

  // Profiler
  nvutils::ProfilerTimeline* m_profilerTimeline{};
  nvvk::ProfilerGpuTimer     m_profilerGpuTimer;
};

//////////////////////////////////////////////////////////////////////////
///
///
///
auto main(int argc, char** argv) -> int
{
  nvapp::ApplicationCreateInfo appInfo;
  Options                      options;

  nvutils::ParameterParser   cli(nvutils::getExecutablePath().stem().string());
  nvutils::ParameterRegistry reg;
  bool                       verbose = false;
  reg.add({"verbose", "Verbose output of the Vulkan context"}, &verbose);
  reg.add({"headless", "Run without window and save the displayed image"}, &appInfo.headless, true);
  reg.add({"frames", "Number of frames to run in headless mode"}, &appInfo.headlessFrameCount);
  reg.add({"view", "Displayed image: 0 noisy, 1 albedo, 2 normal, 3 denoised"}, &options.view);
  reg.add({"maxFrames", "Number of accumulated frames"}, &options.maxFrames);
  reg.add({"denoise", "Enable the denoiser"}, &options.denoise);
  reg.add({"quality", "Denoiser quality: 0 fast, 1 balanced, 2 high"}, &options.quality);
  reg.add({"guides", "Denoiser guides: 0 color only, 1 albedo, 2 albedo and normal"}, &options.guides);
  cli.add(reg);
  cli.parse(argc, argv);
  options.view      = std::clamp(options.view, 0, int(OidnDenoiser::eViewCount) - 1);
  options.maxFrames = std::max(options.maxFrames, 1);
  options.quality   = std::clamp(options.quality, 0, 2);
  options.guides    = std::clamp(options.guides, 0, 2);

  VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR rayqueryFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

  nvvk::ContextInitInfo vkSetup{
      .instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME},
      .deviceExtensions   = {{VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME},
                             {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME},
                             {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, &accelFeature},
                             {VK_KHR_RAY_QUERY_EXTENSION_NAME, &rayqueryFeature}},
  };
  if(!appInfo.headless)
  {
    nvvk::addSurfaceExtensions(vkSetup.instanceExtensions);
    vkSetup.deviceExtensions.emplace_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  }

  // #OIDN 1: add the device extensions used by vk_oidn (VK_KHR_cooperative_matrix for the tensor
  // cores when supported). The required core features (shaderFloat16, storageBuffer16BitAccess,
  // bufferDeviceAddress, vulkanMemoryModel, subgroupSizeControl, maintenance4, ...) are enabled
  // by nvvk::Context (enableAllFeatures); otherwise call vkoidn::enableRequiredFeatures().
  std::vector<const char*> oidnExtensions;
  vkSetup.postSelectPhysicalDeviceCallback =
      [&oidnExtensions, &coopMatFeature](VkInstance instance, VkPhysicalDevice physicalDevice, nvvk::ContextInitInfo& info) {
        vkoidn::getRequiredDeviceExtensions(instance, physicalDevice, vkGetInstanceProcAddr, oidnExtensions);
        for(const char* name : oidnExtensions)
        {
          bool present = false;
          for(size_t i = 0; i < info.deviceExtensions.size() && !present; i++)
            present = strcmp(info.deviceExtensions[i].extensionName, name) == 0;
          if(present)
            continue;
          if(strcmp(name, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0)
            info.deviceExtensions.push_back({.extensionName = name, .feature = &coopMatFeature});
          else
            info.deviceExtensions.push_back({.extensionName = name});
        }
        return true;
      };

  nvvk::Context vkContext;
  vkSetup.verbose |= verbose;
  if(vkContext.init(vkSetup) != VK_SUCCESS)
  {
    LOGE("Error in Vulkan context creation\n");
    return 1;
  }

  // Names of the enabled device extensions, given to the vk_oidn context
  std::vector<const char*> enabledExtensions;
  for(const nvvk::ExtensionInfo& ext : vkSetup.deviceExtensions)
    if(vkContext.hasExtensionEnabled(ext.extensionName))
      enabledExtensions.push_back(ext.extensionName);
  for(const char* name : oidnExtensions)
    if(vkContext.hasExtensionEnabled(name))
      enabledExtensions.push_back(name);

  appInfo.name           = nvutils::getExecutablePath().stem().string();
  appInfo.vSync          = false;
  appInfo.instance       = vkContext.getInstance();
  appInfo.device         = vkContext.getDevice();
  appInfo.physicalDevice = vkContext.getPhysicalDevice();
  appInfo.queues         = vkContext.getQueueInfos();

  // Settings on the right, profiler below
  appInfo.dockSetup = [](ImGuiID viewportID) {
    ImGuiID settingID = ImGui::DockBuilderSplitNode(viewportID, ImGuiDir_Right, 0.3F, nullptr, &viewportID);
    ImGui::DockBuilderDockWindow("Settings", settingID);
    ImGuiID profilerID = ImGui::DockBuilderSplitNode(settingID, ImGuiDir_Down, 0.25F, nullptr, &settingID);
    ImGui::DockBuilderDockWindow("Profiler", profilerID);
  };

  nvapp::Application app;
  app.init(appInfo);

  auto elemCamera = std::make_shared<nvapp::ElementCamera>();
  g_cameraManip   = std::make_shared<nvutils::CameraManipulator>();
  elemCamera->setCameraManipulator(g_cameraManip);

  nvapp::ElementProfiler::ViewSettings viewSettings{.name = "Profiler", .defaultTab = nvapp::ElementProfiler::TABLE};
  auto                                 elemProfiler = std::make_shared<nvapp::ElementProfiler>(
      &g_profilerManager, std::make_shared<nvapp::ElementProfiler::ViewSettings>(std::move(viewSettings)));

  app.addElement(elemCamera);
  app.addElement(std::make_shared<nvapp::ElementDefaultMenu>());
  app.addElement(std::make_shared<nvapp::ElementDefaultWindowTitle>());
  app.addElement(elemProfiler);
  app.addElement(std::make_shared<OidnDenoiser>(enabledExtensions, options));

  app.run();
  app.deinit();
  vkContext.deinit();

  return 0;
}
