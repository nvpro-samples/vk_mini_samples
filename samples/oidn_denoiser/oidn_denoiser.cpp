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

    Denoising path traced images with Open Image Denoise on Vulkan (vk_oidn)

    A small path tracer (ray queries in a compute shader) renders a Cornell box and the guide images of the
    denoiser. vk_oidn denoises the image, recorded in the same command buffer: there is no extra submission or
    synchronization with the host.

    Files:
      oidn_filter.hpp       all the code that uses vk_oidn: the place to start (search for #OIDN)
      oidn_denoiser.cpp     this file: the frame, and the user interface
      cornell_scene.hpp     the scene and its animation
      quality_compare.hpp   PSNR, and comparison of all filters
      shaders/              path tracer with the guides (oidn_denoiser.slang), display of the guides, PSNR

    Features that can be removed, with the CMake option of the same name (see CMakeLists.txt):
      USE_TEMPORAL          temporal filter with upscaling: jitter, motion vectors, depth, roughness, specular albedo
      USE_ANIMATION         rotating cube and moving camera
      USE_QUALITY_TOOLS     reference image, PSNR, image of the error, comparison of all filters
    Without them, what remains is a denoiser for a still image: the RT and the spatial filter, with albedo and normal.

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
#include <cmath>
#include <limits>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vulkan/vulkan_core.h>

#include "shaders/dh_bindings.h"
#include "shaders/shaderio.h"  // Shared between host and device

#include "_autogen/oidn_denoiser.slang.h"
#include "_autogen/tonemapper.slang.h"
#include "_autogen/visualize.slang.h"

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
#include <nvutils/profiler.hpp>
#include <nvutils/timers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/context.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvk/render_target.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/sampler_pool.hpp>

#include "compute_pass.hpp"
#include "cornell_scene.hpp"
#include "oidn_filter.hpp"
#if USE_QUALITY_TOOLS
#include "quality_compare.hpp"
#endif


// Global: shared by the camera element (input) and the sample (view matrix), created before both
std::shared_ptr<nvutils::CameraManipulator> g_cameraManip{};
// Global: the profiler element and the sample's GPU timeline must outlive the application elements
nvutils::ProfilerManager g_profilerManager;

// Images that can be displayed in the viewport
enum View
{
  // Inputs of the denoiser, with the size of the rendering
  eViewNoisy,
  eViewAlbedo,
  eViewNormal,
#if USE_TEMPORAL
  eViewRoughness,
  eViewSpecularAlbedo,
  eViewDepth,
  eViewMotion,
#endif
  eInputViewCount,

  // With the size of the output
  eViewDenoised = eInputViewCount,
  eViewAlpha,
#if USE_QUALITY_TOOLS
  eViewReference,
  eViewError,
#endif
  eViewCount
};

// Same order, also the names for the command line
static constexpr const char* s_filterNames[OidnFilter::eFilterCount] = {"RT (OIDN 2.x)", "Spatial (OIDN 3.0)",
#if USE_TEMPORAL
                                                                        "Temporal (OIDN 3.0)"
#endif
};

static constexpr const char* s_viewNames[eViewCount] = {
    "Noisy",     "Albedo",   "Normal",
#if USE_TEMPORAL
    "Roughness", "Specular", "Depth",  "Motion",
#endif
    "Denoised",  "Alpha",
#if USE_QUALITY_TOOLS
    "Reference", "Error",
#endif
};

enum Animation
{
  eAnimationStatic,     // nothing moves: the filters converge
  eAnimationTransient,  // the cube turns for one second, then stops for two: how fast do the filters recover?
  eAnimationAnimated,   // the cube always turns
};

enum DepthFormat
{
  eDepthLinear,
  eDepthHardware,
  eDepthHardwareReversed,
};

enum ExposureMode
{
  eExposureAutomatic,  // computed by vk_oidn
  eExposureManual,     // a value given by the application
  eExposureBuffer,     // a value in a buffer, e.g. computed by the application on the GPU
};

// Size of the output divided by the size of the rendering, for the temporal filter
static constexpr std::array<float, 4> s_upscaling{1.0f, 1.5f, 2.0f, 3.0f};
static constexpr std::array<const char*, 4> s_upscalingNames{"1x (same size)", "1.5x per axis", "2x per axis", "3x per axis"};

static constexpr float s_minLightIntensity = 0.001f;
static constexpr float s_maxLightIntensity = 1000.0f;
static constexpr int   s_maxPathDepth      = 8;  // number of hits of a path

// All settings, also on the command line
struct Settings
{
  int  view    = eViewDenoised;
  bool denoise = true;

  // Denoiser
  OidnFilter::Settings filter;
  int                  exposureMode = eExposureAutomatic;
  float                exposure     = 1.0f;

  // Temporal filter
  int  upscaling    = 0;
  int  depthFormat  = eDepthLinear;
  bool jitter       = true;
  bool objectMotion = true;

  // Path tracer
  int   maxFrames       = 100;  // accumulated by the RT and spatial filters
  int   samplesPerPixel = 1;    // per frame
  float fireflyClamp    = 100.0f;  // for a light intensity of 1

  // Scene
  float cubeRoughness  = 0.35f;  // 0: mirror
  float lightIntensity = 1.0f;
  bool  adaptDisplay   = false;  // same brightness on the screen for all light intensities

  // Animation
  int animation = USE_ANIMATION && USE_TEMPORAL ? eAnimationAnimated : eAnimationStatic;  // the other filters accumulate frames
  bool  orbit     = false;
  float cubeSpeed = 45.0f;  // degrees per second
  bool  fixedStep = false;  // 1/60 s per frame, whatever the time to render it

  // Quality tools
  bool splitView     = false;
  int  splitLeft     = eViewNoisy;
  int  referenceSpp  = 16384;
  bool compare       = false;  // run the comparison at the start, then exit if headless
  int  compareFrames = 60;
};


class OidnDenoiserSample : public nvapp::IAppElement
{
  // Images of m_inputs: noisy color and guides, with the size of the rendering. The first three are accumulated for the RT
  // and spatial filters, which needs 32 bits. Without accumulation, RGBA16F, RGBA8 and RGBA16F are enough for them.
  enum
  {
    eImgColor,   // RGBA32F: noisy color. Alpha: coverage
    eImgAlbedo,  // RGBA32F: albedo
    eImgNormal,  // RGBA32F: normal in [-1, 1], alpha: roughness
#if USE_TEMPORAL
    eImgSpecularAlbedo,  // RGBA8: specular albedo
    eImgDepth,           // R32F: depth. 16 bits are not precise enough for hardware depth
    eImgMotion,          // RGBA16F: motion in pixels (xy) and depth (z)
#endif
  };

  // Images of m_outputs, with the size of the output
  enum
  {
    eImgDenoised,  // RGBA16F: the viewport filters of OIDN 3.0 compute in this precision
#if USE_QUALITY_TOOLS
    eImgReference,  // RGBA32F
#endif
  };

public:
  OidnDenoiserSample(std::vector<const char*> enabledExtensions, const Settings& settings)
      : m_enabledExtensions(std::move(enabledExtensions))
      , m_settings(settings)
  {
  }
  ~OidnDenoiserSample() override = default;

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

    // Images, all in VK_IMAGE_LAYOUT_GENERAL with storage usage
    const std::vector<VkFormat> inputFormats{
        VK_FORMAT_R32G32B32A32_SFLOAT,  // eImgColor
        VK_FORMAT_R32G32B32A32_SFLOAT,  // eImgAlbedo
        VK_FORMAT_R32G32B32A32_SFLOAT,  // eImgNormal
#if USE_TEMPORAL
        VK_FORMAT_R8G8B8A8_UNORM,       // eImgSpecularAlbedo
        VK_FORMAT_R32_SFLOAT,           // eImgDepth
        VK_FORMAT_R16G16B16A16_SFLOAT,  // eImgMotion
#endif
    };
    const std::vector<VkFormat> outputFormats{
        VK_FORMAT_R16G16B16A16_SFLOAT,  // eImgDenoised
#if USE_QUALITY_TOOLS
        VK_FORMAT_R32G32B32A32_SFLOAT,  // eImgReference
#endif
    };
    NVVK_CHECK(m_inputs.init({.alloc = &m_allocator, .colorFormats = inputFormats, .debugName = "Inputs"}));
    NVVK_CHECK(m_outputs.init({.alloc = &m_allocator, .colorFormats = outputFormats, .debugName = "Outputs"}));
    // Displayable versions of the images (viewport and thumbnails)
    NVVK_CHECK(m_inputViews.init({.alloc        = &m_allocator,
                                  .colorFormats = std::vector<VkFormat>(eInputViewCount, VK_FORMAT_R8G8B8A8_UNORM),
                                  .debugName    = "InputViews"}));
    NVVK_CHECK(m_outputViews.init({.alloc = &m_allocator,
                                   .colorFormats = std::vector<VkFormat>(eViewCount - eInputViewCount, VK_FORMAT_R8G8B8A8_UNORM),
                                   .debugName = "OutputViews"}));

    m_tonemapper.init(&m_allocator, std::span<const uint32_t>(tonemapper_slang));
    m_tonemapperData.dither = 0;  // its noise would be measured by the quality tools

    // GPU timers, shown in the Profiler window and in the settings
    m_profilerTimeline = g_profilerManager.createTimeline({.name = "Primary Timeline"});
    m_profilerGpuTimer.init(m_profilerTimeline, m_device, m_app->getPhysicalDevice(), m_app->getQueue(0).familyIndex, false);

    m_scene.init(app, &m_allocator);
    const VkBufferUsageFlags2 updated = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT;
    NVVK_CHECK(m_allocator.createBuffer(m_bFrameInfo, sizeof(shaderio::FrameInfo), updated | VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT));
    NVVK_DBG_NAME(m_bFrameInfo.buffer);
    NVVK_CHECK(m_allocator.createBuffer(m_bExposure, sizeof(float),
                                        updated | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_bExposure.buffer);

    m_pathTracer.init(m_device,
                      {{B_tlas, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
                       {B_frameInfo, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                       {B_sceneDesc, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                       {B_colorImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                       {B_albedoImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                       {B_normalImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
#if USE_TEMPORAL
                       {B_specularAlbedoImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                       {B_depthImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                       { B_motionImage,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE }
#endif
                      },
                      0, oidn_denoiser_slang);
    m_visualizer.init(m_device, {{B_visualizeInput, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {B_visualizeOutput, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},
                      sizeof(shaderio::VisualizePush), visualize_slang);
#if USE_QUALITY_TOOLS
    m_quality.init(m_device, &m_allocator, m_app->getFrameCycleSize());
#endif

    // Camera in front of the open side
    g_cameraManip->setClipPlanes({0.01F, 100.0F});
    g_cameraManip->setFov(40.0);
    g_cameraManip->setLookat({0.0, 1.0, 3.75}, {0.0, 1.0, 0.0}, {0.0, 1.0, 0.0});

    // The denoiser is created in onResize(), once the size of the images is known
    m_oidn.init(m_app->getInstance(), m_app->getPhysicalDevice(), m_device, m_enabledExtensions);
  }

  void onDetach() override
  {
    vkDeviceWaitIdle(m_device);

    m_oidn.deinit();  // before the device
#if USE_QUALITY_TOOLS
    m_quality.deinit();
#endif
    m_pathTracer.deinit();
    m_visualizer.deinit();
    m_scene.deinit();
    m_allocator.destroyBuffer(m_bFrameInfo);
    m_allocator.destroyBuffer(m_bExposure);

    for(nvapp::ImTexture& texture : m_textures)
      texture.deinit();
    for(nvvk::RenderTarget* target : {&m_inputs, &m_outputs, &m_inputViews, &m_outputViews})
      target->deinit();

    m_profilerGpuTimer.deinit();
    g_profilerManager.destroyTimeline(m_profilerTimeline);
    m_samplerPool.deinit();
    m_tonemapper.deinit();
    m_allocator.deinit();
  }

  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) override
  {
    // The application waits for the GPU to be idle before calling onResize()
    m_outputSize = size;
#if USE_QUALITY_TOOLS
    if(m_comparison.isRunning())  // its results would be of different sizes
      cancelComparison();
    setFrozen(false);  // the reference is of the previous size
#endif
    createImagesAndDenoiser(cmd);
  }

  void onUIRender() override
  {
    // First, because the images can change
#if USE_QUALITY_TOOLS
    updateComparison();
#endif
    if(m_recreate)
    {
      vkDeviceWaitIdle(m_device);  // the previous denoiser may still be used by frames in flight
      VkCommandBuffer cmd = m_app->createTempCmdBuffer();
      createImagesAndDenoiser(cmd);
      m_app->submitAndWaitTempCmdBuffer(cmd);
    }
    if(m_app->isHeadless())
      return;

    ImGui::Begin("Settings");
#if USE_QUALITY_TOOLS
    ImGui::BeginDisabled(m_comparison.isRunning());
#endif
    sceneUI();
    denoiserUI();
    pathTracerUI();
#if USE_QUALITY_TOOLS
    ImGui::EndDisabled();
    qualityUI();
#endif
    if(ImGui::CollapsingHeader("Tonemapper"))
      nvgui::tonemapperWidget(m_tonemapperData);
    if(ImGui::CollapsingHeader("Camera"))
      nvgui::CameraWidget(g_cameraManip);
    ImGui::End();

    viewportUI();
  }

  //--------------------------------------------------------------------------------------------------
  // The frame: render, denoise, display
  //
  void onRender(VkCommandBuffer cmd) override
  {
    NVVK_DBG_SCOPE(cmd);
    m_profilerTimeline->frameAdvance();

    // Noisy color and guides
    const bool rendered = !m_frozen && renderInputs(cmd);

    // Denoise when the inputs or a setting of the denoiser changed. The temporal filter must get each frame only once: its
    // history already has the last one.
    if(isDenoising() && (rendered || (m_denoiseAgain && !isTemporal())))
    {
      const nvvk::ProfilerGpuTimer::FrameSection section = cmdTimedSection(cmd, "Denoise");
      denoise(cmd);
      m_denoiseAgain = false;
    }

#if USE_QUALITY_TOOLS
    if(m_frozen && m_referenceSamples < m_settings.referenceSpp)
      renderReference(cmd);
#endif

    {
      const nvvk::ProfilerGpuTimer::FrameSection section = cmdTimedSection(cmd, "Display");
      updateViews(cmd);
    }
  }

  void onLastHeadlessFrame() override
  {
    const int                 view   = getDisplayedView();
    const nvvk::RenderTarget& target = view < eInputViewCount ? m_inputViews : m_outputViews;
    m_app->saveImageToFile(target.getColorImage(getViewImage(view)), target.getSize(),
                           nvutils::getExecutablePath().replace_extension(".jpg").string());
  }

private:
  bool isDenoising() const { return m_settings.denoise && m_oidn.isValid(); }

#if USE_TEMPORAL
  bool isTemporal() const { return m_settings.denoise && m_settings.filter.filter == OidnFilter::eTemporal; }
#else
  bool isTemporal() const { return false; }
#endif

  //--------------------------------------------------------------------------------------------------
  // The images and the denoiser depend on the size of the output, the upscaling and the filter
  //
  void createImagesAndDenoiser(VkCommandBuffer cmd)
  {
    m_recreate = false;

    // #OIDN: only the temporal filter upscales, by at most 3
    m_inputSize = m_outputSize;
    if(isTemporal())
    {
      const float scale  = s_upscaling[m_settings.upscaling];
      m_inputSize.width  = std::max(uint32_t(float(m_outputSize.width) / scale), 1U);
      m_inputSize.height = std::max(uint32_t(float(m_outputSize.height) / scale), 1U);
    }

    // Images that already have the right size are kept, with their content
    NVVK_CHECK(m_inputs.update(cmd, m_inputSize));
    NVVK_CHECK(m_inputViews.update(cmd, m_inputSize));
    NVVK_CHECK(m_outputs.update(cmd, m_outputSize));
    NVVK_CHECK(m_outputViews.update(cmd, m_outputSize));
    for(int view = 0; view < eViewCount; view++)
      m_textures[view].update((view < eInputViewCount ? m_inputViews : m_outputViews).getUiImageView(getViewImage(view)));
#if USE_QUALITY_TOOLS
    m_quality.resize(m_outputSize.height);
#endif

    // Its upload of the weights is recorded in cmd. A new denoiser has no history.
    m_oidn.create(cmd, m_inputSize, m_outputSize, m_settings.filter);
    if(m_frozen)
      m_denoiseAgain = true;
    else
      m_accumulated = 0;
  }

  // After a change of the settings that need another denoiser
  void denoiserChanged()
  {
    m_recreate = true;
#if USE_QUALITY_TOOLS
    // The RT and the spatial filter can denoise the frozen frame again, and be compared with the same reference. The inputs of
    // the temporal filter are different, and it needs the previous frames.
    const bool temporalInputs = (m_frameInfo.flags & FLAG_TEMPORAL) != 0;
    if(m_frozen && (isTemporal() || temporalInputs))
      setFrozen(false);
#endif
  }

  //--------------------------------------------------------------------------------------------------
  // State of the scene at a time in seconds: only this function defines what moves
  //
  float getCubeAngle() const
  {
    const float speed = glm::radians(m_settings.cubeSpeed);
    const float start = glm::radians(18.0f);
    if(m_settings.animation == eAnimationAnimated)
      return start + speed * m_time;
    if(m_settings.animation == eAnimationTransient)
    {
      const float period = 3.0f;
      const float cycle  = std::floor(m_time / period);
      return start + speed * (cycle + std::min(m_time - cycle * period, 1.0f));
    }
    return start;
  }

  glm::mat4 getViewMatrix() const
  {
    glm::dmat4 view = g_cameraManip->getViewMatrix();
    if(m_settings.orbit)
    {
      const glm::dvec3 center{0.0, 1.0, 0.0};
      const double     angle = glm::radians(12.0) * std::sin(m_time * glm::two_pi<double>() / 6.0);
      view                   = glm::translate(view, center) * glm::rotate(glm::dmat4(1.0), angle, {0.0, 1.0, 0.0})
             * glm::translate(glm::dmat4(1.0), -center);
    }
    return glm::mat4(view);
  }

  void advanceTime()
  {
    const bool moving = m_settings.orbit || m_settings.animation != eAnimationStatic;
    if(moving && !m_paused)
      m_time += m_settings.fixedStep ? 1.0f / 60.0f : ImGui::GetIO().DeltaTime;
  }

  //--------------------------------------------------------------------------------------------------
  // Renders the noisy color and the guides of a frame. Returns false if nothing changes anymore.
  //
  bool renderInputs(VkCommandBuffer cmd)
  {
    const glm::mat4 view      = getViewMatrix();
    const glm::mat4 proj      = g_cameraManip->getPerspectiveMatrix();
    const glm::mat4 viewProj  = proj * view;
    const float     cubeAngle = getCubeAngle();

    if(isTemporal())
    {
      // The denoiser accumulates the frames
      m_accumulated = 0;
    }
    else
    {
      // The application accumulates the frames as long as nothing moves
      if(viewProj != m_prevViewProj || cubeAngle != m_prevCubeAngle)
        m_accumulated = 0;
      if(m_accumulated >= m_settings.maxFrames)
      {
        advanceTime();  // the cube may move again later
        return false;
      }
    }

    const nvvk::ProfilerGpuTimer::FrameSection section = cmdTimedSection(cmd, "Path trace");
    m_scene.cmdUpdate(cmd, cubeAngle, m_settings.cubeRoughness);

    m_frameInfo              = {};
    m_frameInfo.projInv      = glm::inverse(proj);
    m_frameInfo.viewInv      = glm::inverse(view);
    m_frameInfo.viewProj     = viewProj;
    m_frameInfo.prevViewProj = m_frameIndex > 0 ? m_prevViewProj : viewProj;
    m_frameInfo.accumulated  = m_accumulated;
    m_frameInfo.clipPlanes   = glm::vec2(g_cameraManip->getClipPlanes());

#if USE_TEMPORAL
    if(isTemporal())
    {
      // #OIDN: every frame needs another jitter, so that the frames together have more details than each of them.
      // The more pixels the output has per rendered pixel, the longer the sequence.
      if(m_settings.jitter)
      {
        const float    scale  = s_upscaling[m_settings.upscaling];
        const uint32_t length = uint32_t(8.0f * scale * scale);
        const uint32_t index  = m_frameIndex % length + 1;
        m_frameInfo.jitter    = glm::vec2(halton(index, 2), halton(index, 3)) - 0.5f;
      }
      m_frameInfo.flags = FLAG_TEMPORAL;
      m_frameInfo.flags |= m_settings.depthFormat != eDepthLinear ? FLAG_HARDWARE_DEPTH : 0;
      m_frameInfo.flags |= m_settings.depthFormat == eDepthHardwareReversed ? FLAG_REVERSED_DEPTH : 0;
      m_frameInfo.flags |= m_settings.objectMotion ? 0 : FLAG_NO_OBJECT_MOTION;
    }
#endif

    m_frameInfo.seed            = m_frameIndex;
    m_frameInfo.samplesPerPixel = m_settings.samplesPerPixel;
    cmdPathTrace(cmd, m_frameInfo, m_inputs, eImgColor);

    m_prevViewProj  = viewProj;
    m_prevCubeAngle = cubeAngle;
    m_accumulated++;
    m_frameIndex++;
    advanceTime();
    return true;
  }

  // Van der Corput sequence; two of them with different bases are a Halton sequence
  static float halton(uint32_t index, uint32_t base)
  {
    float result = 0.0f, fraction = 1.0f;
    for(; index > 0; index /= base)
    {
      fraction /= float(base);
      result += fraction * float(index % base);
    }
    return result;
  }

  void cmdPathTrace(VkCommandBuffer cmd, shaderio::FrameInfo info, const nvvk::RenderTarget& target, uint32_t colorImage)
  {
    info.light = m_scene.light();
    info.light.emission *= m_settings.lightIntensity;
    info.maxDepth     = s_maxPathDepth;
    info.fireflyClamp = m_settings.fireflyClamp * m_settings.lightIntensity;

    // The previous frame may still read the buffer
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    vkCmdUpdateBuffer(cmd, m_bFrameInfo.buffer, 0, sizeof(info), &info);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    nvvk::WriteSetContainer writes{};
    writes.append(m_pathTracer.binding(B_tlas), m_scene.topLevelAS());
    writes.append(m_pathTracer.binding(B_frameInfo), m_bFrameInfo);
    writes.append(m_pathTracer.binding(B_sceneDesc), m_scene.sceneInfo());
    writes.append(m_pathTracer.binding(B_colorImage), target.getColorAttachmentView(colorImage), VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pathTracer.binding(B_albedoImage), m_inputs.getColorAttachmentView(eImgAlbedo), VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pathTracer.binding(B_normalImage), m_inputs.getColorAttachmentView(eImgNormal), VK_IMAGE_LAYOUT_GENERAL);
#if USE_TEMPORAL
    writes.append(m_pathTracer.binding(B_specularAlbedoImage), m_inputs.getColorAttachmentView(eImgSpecularAlbedo),
                  VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pathTracer.binding(B_depthImage), m_inputs.getColorAttachmentView(eImgDepth), VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pathTracer.binding(B_motionImage), m_inputs.getColorAttachmentView(eImgMotion), VK_IMAGE_LAYOUT_GENERAL);
#endif
    m_pathTracer.cmdDispatch(cmd, writes, target.getSize());
  }

  //--------------------------------------------------------------------------------------------------
  // #OIDN: gives the images of the frame to the denoiser (see oidn_filter.hpp)
  //
  void denoise(VkCommandBuffer cmd)
  {
    const auto image = [](const nvvk::RenderTarget& target, uint32_t index) {
      return vkoidn::ImageViewImage{target.getColorAttachmentView(index), target.getColorFormat(index)};
    };

    OidnFilter::Frame frame;
    frame.color  = image(m_inputs, eImgColor);
    frame.albedo = image(m_inputs, eImgAlbedo);
    frame.normal = image(m_inputs, eImgNormal);
    frame.output = image(m_outputs, eImgDenoised);

    if(m_settings.exposureMode == eExposureManual)
    {
      frame.exposure = m_settings.exposure;
    }
    else if(m_settings.exposureMode == eExposureBuffer)
    {
      // An application would compute it with a shader, without knowing the value on the host
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
      vkCmdUpdateBuffer(cmd, m_bExposure.buffer, 0, sizeof(float), &m_settings.exposure);
      frame.exposureAddress = m_bExposure.address;  // OidnFilter::denoise() has the barrier
    }

#if USE_TEMPORAL
    frame.specularAlbedo = image(m_inputs, eImgSpecularAlbedo);
    frame.depth          = image(m_inputs, eImgDepth);
    frame.motion         = image(m_inputs, eImgMotion);
    frame.jitter         = m_frameInfo.jitter;
    frame.hardwareDepth  = (m_frameInfo.flags & FLAG_HARDWARE_DEPTH) != 0;  // of the rendered image
    frame.reversedDepth  = (m_frameInfo.flags & FLAG_REVERSED_DEPTH) != 0;
    frame.clipPlanes     = m_frameInfo.clipPlanes;
    frame.resetHistory   = m_resetHistory;
    m_resetHistory       = false;
#endif

    m_oidn.denoise(cmd, frame);
  }

  //--------------------------------------------------------------------------------------------------
  // Updates the images that can be displayed
  //
  void updateViews(VkCommandBuffer cmd)
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    shaderio::TonemapperData tonemapperData = m_tonemapperData;
    if(m_settings.adaptDisplay)
      tonemapperData.exposure /= m_settings.lightIntensity;

    const auto tonemap = [&](const nvvk::RenderTarget& source, uint32_t index, int view) {
      const nvvk::RenderTarget& target = view < eInputViewCount ? m_inputViews : m_outputViews;
      m_tonemapper.runCompute(cmd, target.getSize(), tonemapperData,
                              source.getColorSampleDescriptorImageInfo(index, m_linearSampler),
                              target.getColorSampleDescriptorImageInfo(getViewImage(view)));
    };
    const auto visualize = [&](const nvvk::RenderTarget& source, uint32_t index, int view, int mode, float scale = 1.0f) {
      const nvvk::RenderTarget& target = view < eInputViewCount ? m_inputViews : m_outputViews;
      nvvk::WriteSetContainer   writes{};
      writes.append(m_visualizer.binding(B_visualizeInput), source.getColorAttachmentView(index), VK_IMAGE_LAYOUT_GENERAL);
      writes.append(m_visualizer.binding(B_visualizeOutput), target.getColorAttachmentView(getViewImage(view)), VK_IMAGE_LAYOUT_GENERAL);
      m_visualizer.cmdPushConstants(
          cmd, shaderio::VisualizePush{.mode = mode, .flags = m_frameInfo.flags, .clipPlanes = m_frameInfo.clipPlanes, .scale = scale});
      m_visualizer.cmdDispatch(cmd, writes, target.getSize());
    };

    tonemap(m_inputs, eImgColor, eViewNoisy);
    visualize(m_inputs, eImgAlbedo, eViewAlbedo, VISUALIZE_COLOR);
    visualize(m_inputs, eImgNormal, eViewNormal, VISUALIZE_NORMAL);
#if USE_TEMPORAL
    visualize(m_inputs, eImgNormal, eViewRoughness, VISUALIZE_ALPHA);
    if(isTemporal())
    {
      visualize(m_inputs, eImgSpecularAlbedo, eViewSpecularAlbedo, VISUALIZE_COLOR);
      visualize(m_inputs, eImgDepth, eViewDepth, VISUALIZE_DEPTH, 0.4f);
      visualize(m_inputs, eImgMotion, eViewMotion, VISUALIZE_MOTION, 0.1f);
    }
#endif
    if(isDenoising())
    {
      tonemap(m_outputs, eImgDenoised, eViewDenoised);
      visualize(m_outputs, eImgDenoised, eViewAlpha, VISUALIZE_ALPHA);
    }
#if USE_QUALITY_TOOLS
    if(m_referenceSamples > 0)
    {
      tonemap(m_outputs, eImgReference, eViewReference);
      if(m_frozen && canCompare())
      {
        // The denoised image, or the noisy one if the denoiser is off
        nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        m_quality.cmdCompare(cmd, m_app->getFrameCycleIndex(), m_outputSize,
                             isDenoising() ? m_outputViews.getColorAttachmentView(getViewImage(eViewDenoised)) :
                                             m_inputViews.getColorAttachmentView(getViewImage(eViewNoisy)),
                             m_outputViews.getColorAttachmentView(getViewImage(eViewReference)),
                             m_outputViews.getColorAttachmentView(getViewImage(eViewError)), 4.0f);
      }
    }
#endif
    // For the user interface, and to save the image
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
  }

  // Index of the image of a view in m_inputViews or m_outputViews
  static uint32_t getViewImage(int view) { return uint32_t(view < eInputViewCount ? view : view - eInputViewCount); }

  // Images that do not exist with the current settings are not displayed
  bool isViewAvailable(int view) const
  {
    switch(view)
    {
      case eViewDenoised:
        return isDenoising();
      case eViewAlpha:
        return isDenoising() && m_settings.filter.alpha && m_settings.filter.filter != OidnFilter::eRT;
#if USE_TEMPORAL
      case eViewSpecularAlbedo:
      case eViewDepth:
      case eViewMotion:
        return isTemporal();
#endif
#if USE_QUALITY_TOOLS
      case eViewReference:
        return m_referenceSamples > 0;
      case eViewError:
        return m_referenceSamples > 0 && canCompare();
#endif
      default:
        return true;
    }
  }

  int getDisplayedView() const { return isViewAvailable(m_settings.view) ? m_settings.view : int(eViewNoisy); }

#if USE_QUALITY_TOOLS
  // The noisy image is smaller than the reference when the creation of an upscaling denoiser failed
  bool canCompare() const
  {
    return isDenoising() || (m_inputSize.width == m_outputSize.width && m_inputSize.height == m_outputSize.height);
  }

  //--------------------------------------------------------------------------------------------------
  // Adds samples to the reference: the same scene at the same moment, with the size of the output
  //
  void renderReference(VkCommandBuffer cmd)
  {
    const nvvk::ProfilerGpuTimer::FrameSection section = cmdTimedSection(cmd, "Reference");
    shaderio::FrameInfo                        info    = m_frameInfo;  // of the last rendered frame
    info.flags                                         = FLAG_REFERENCE;
    info.samplesPerPixel                               = 16;
    info.accumulated                                   = m_referenceSamples / info.samplesPerPixel;
    info.seed                                          = 0x80000000U + uint32_t(info.accumulated);
    cmdPathTrace(cmd, info, m_outputs, eImgReference);
    m_referenceSamples += info.samplesPerPixel;
  }

  // Stops the time, the rendering and the denoiser: the reference of the displayed frame is rendered instead
  void setFrozen(bool frozen)
  {
    if(m_frozen && !frozen && (m_settings.view == eViewReference || m_settings.view == eViewError))
      m_settings.view = eViewDenoised;
    m_frozen           = frozen;
    m_referenceSamples = 0;
    m_quality.invalidate();
  }

  //--------------------------------------------------------------------------------------------------
  // "Compare all filters"
  //
  void startComparison()
  {
    m_comparison       = {};
    const auto addCase = [&](const char* name, bool denoise, int filter, int quality, int scale) {
      m_comparison.cases.push_back({.name = name, .denoise = denoise, .filter = filter, .quality = quality, .scale = scale});
    };
    addCase("No denoiser", false, OidnFilter::eRT, 0, 0);
    addCase("RT, fast", true, OidnFilter::eRT, int(vkoidn::Quality::eFast), 0);
    addCase("RT, high", true, OidnFilter::eRT, int(vkoidn::Quality::eHigh), 0);
    addCase("Spatial", true, OidnFilter::eSpatial, 0, 0);
#if USE_TEMPORAL
    addCase("Temporal", true, OidnFilter::eTemporal, 0, 0);
    addCase("Temporal, 1.5x", true, OidnFilter::eTemporal, 0, 1);
    addCase("Temporal, 2x", true, OidnFilter::eTemporal, 0, 2);
    addCase("Temporal, 3x", true, OidnFilter::eTemporal, 0, 3);
#endif

    m_savedSettings      = m_settings;
    m_settings.fixedStep = true;
    m_settings.maxFrames = std::numeric_limits<int>::max();  // a still image must not stop
    m_paused             = false;

    m_comparison.phase = FilterComparison::Phase::eWarmUp;
    startCase(0);
  }

  void startComparisonReference()
  {
    // A single frame at the time of the last one of all cases, for the reference
    m_settings.denoise = false;
    m_comparison.phase = FilterComparison::Phase::eReference;
    m_comparison.frame = 0;
    restart(float(m_settings.compareFrames - 1) / 60.0f);
    setFrozen(false);
  }

  void cancelComparison()
  {
    m_settings   = m_savedSettings;
    m_comparison = {};
    m_recreate   = true;
  }

  // Same time, random numbers and jitter for all cases
  void restart(float time)
  {
    m_time         = time;
    m_frameIndex   = 0;
    m_accumulated  = 0;
    m_recreate     = true;
    m_resetHistory = true;
  }

  // Called before each frame
  void updateComparison()
  {
    using Phase = FilterComparison::Phase;
    if(m_settings.compare && m_comparison.cases.empty())
      startComparison();
    if(!m_comparison.isRunning())
      return;

    const int               frame   = m_comparison.frame++;
    const int               waiting = int(m_app->getFrameCycleSize()) + 1;  // to read the results of the GPU
    FilterComparison::Case& c       = m_comparison.cases[m_comparison.current];
    switch(m_comparison.phase)
    {
      case Phase::eWarmUp:
        if(frame < FilterComparison::kWarmUpFrames)
          break;
        if(m_comparison.current + 1 < m_comparison.cases.size())
          startCase(m_comparison.current + 1);
        else if(frame == FilterComparison::kWarmUpFrames)
          m_warmUpTimer.reset();
        else if(m_warmUpTimer.getSeconds() > FilterComparison::kWarmUpSeconds)
          startComparisonReference();
        break;

      case Phase::eReference:
        if(!m_frozen && m_frameIndex > 0)
          setFrozen(true);  // the frame was rendered
        if(m_referenceSamples >= m_settings.referenceSpp)
        {
          m_comparison.phase = Phase::eFrames;
          startCase(0);
        }
        break;

      case Phase::eFrames: {
        // Medians of the GPU times. Those of the first frames can still be of the previous case.
        if(frame > 2 * waiting)
        {
          m_comparison.renderTimes.push_back(getGpuTimeMs("Path trace"));
          m_comparison.denoiseTimes.push_back(c.denoise ? getGpuTimeMs("Denoise") : 0.0);
        }
        if(m_frameIndex == uint32_t(m_settings.compareFrames))
        {
          c.inputSize        = m_inputSize;
          c.renderMs         = FilterComparison::median(m_comparison.renderTimes);
          c.denoiseMs        = FilterComparison::median(m_comparison.denoiseTimes);
          c.steady           = FilterComparison::isSteady(m_comparison.denoiseTimes);
          c.memoryMB         = c.denoise ? m_oidn.memoryMB() : 0.0;
          m_comparison.phase = Phase::eMeasure;
          m_comparison.frame = 0;
          m_frozen           = true;  // keeps the reference
        }
        break;
      }

      case Phase::eMeasure:
        if(frame == waiting)
        {
          c.psnr = canCompare() ? m_quality.psnr() : 0.0;
          if(m_comparison.current + 1 < m_comparison.cases.size())
          {
            m_comparison.phase = Phase::eFrames;
            startCase(m_comparison.current + 1);
            break;
          }
          m_comparison.phase = Phase::eIdle;
          LOGI("Comparison of the last of %d frames with a reference of %d samples per pixel, %ux%u\n%s", m_settings.compareFrames,
               m_settings.referenceSpp, m_outputSize.width, m_outputSize.height, m_comparison.toString().c_str());
          if(m_app->isHeadless())
          {
            m_settings.view = m_savedSettings.view;  // of the last filter, e.g. its error
            m_app->close();
            break;
          }
          m_settings         = m_savedSettings;
          m_settings.compare = false;
          m_recreate         = true;
          setFrozen(false);
        }
        break;

      default:
        break;
    }
  }

  void startCase(size_t index)
  {
    const FilterComparison::Case& c = m_comparison.cases[index];
    m_comparison.current            = index;
    m_comparison.frame              = 0;
    m_comparison.renderTimes.clear();
    m_comparison.denoiseTimes.clear();
    m_settings.denoise        = c.denoise;
    m_settings.filter.filter  = c.filter;
    m_settings.filter.quality = c.quality;
    m_settings.upscaling      = c.scale;
    m_frozen                  = false;
    restart(0.0f);
  }
#endif

  // Measures the GPU time of the commands recorded during the lifetime of the returned object. The first timestamp does not
  // wait for the previous commands: without the barrier, their time would be counted as well.
  nvvk::ProfilerGpuTimer::FrameSection cmdTimedSection(VkCommandBuffer cmd, const char* name)
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    return m_profilerGpuTimer.cmdFrameSection(cmd, name);
  }

  // GPU time of the last measured frame
  double getGpuTimeMs(const char* section, bool average = false) const
  {
    nvutils::ProfilerTimeline::TimerInfo info;
    std::string                          apiName;
    if(!m_profilerTimeline->getFrameTimerInfo(section, info, apiName) || info.numAveraged == 0)
      return 0.0;
    return (average ? info.gpu.average : info.gpu.last) / 1000.0;
  }

  //--------------------------------------------------------------------------------------------------
  // User interface
  //
  void denoiserUI()
  {
    namespace PE = nvgui::PropertyEditor;
    if(!ImGui::CollapsingHeader("Denoiser", ImGuiTreeNodeFlags_DefaultOpen))
      return;

    OidnFilter::Settings& filter  = m_settings.filter;
    bool                  changed = false;  // needs a new denoiser
    PE::begin();
    changed |= PE::Checkbox("Enable", &m_settings.denoise, "Also with the N key over the viewport");
    changed |= PE::Combo("Filter", &filter.filter, s_filterNames, OidnFilter::eFilterCount, -1,
                         "RT: for final images\nSpatial: for interaction\nTemporal: for real-time rendering, uses all previous frames");
    if(filter.filter == OidnFilter::eRT)
    {
      changed |= PE::Combo("Quality", &filter.quality, "Fast\0Balanced\0High\0", -1,
                           "Fast: small neural network. Balanced: normal network. High: the largest network available, and more precise computations");
      changed |= PE::Combo("Guides", &filter.guides, "Color only\0Color + Albedo\0Color + Albedo + Normal\0", -1,
                           "Guide (auxiliary) images given to the denoiser");
    }
    else
    {
      changed |= PE::Checkbox("Denoise alpha", &filter.alpha, "To put the image over another background: also denoises the coverage of the pixels (see the Alpha image)");
    }
#if USE_TEMPORAL
    if(filter.filter == OidnFilter::eTemporal)
    {
      changed |= PE::Combo("Upscaling", &m_settings.upscaling, s_upscalingNames.data(), int(s_upscalingNames.size()), -1,
                           "Size of the output compared to the rendering. It makes the rendering faster, but not the denoiser");
      m_resetHistory |= PE::Combo("Depth", &m_settings.depthFormat, "Linear\0Hardware\0Hardware, reversed\0", -1,
                                  "Use the depth that the renderer already has: the distance to the camera plane, or a depth buffer.\nThe result is the same");
    }
#endif
    m_denoiseAgain |= PE::Combo("Exposure", &m_settings.exposureMode, "Automatic\0Manual\0From a buffer\0", -1,
                                "Scale of the color for the neural network. It does not change the brightness of the output");
    if(m_settings.exposureMode != eExposureAutomatic)
      m_denoiseAgain |= PE::SliderFloat("Value", &m_settings.exposure, 0.0001f, 10000.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
    PE::end();
    if(changed)
      denoiserChanged();

#if USE_TEMPORAL
    if(filter.filter == OidnFilter::eTemporal)
    {
      if(ImGui::Button("Reset the history"))
        m_resetHistory = true;
      ImGui::SetItemTooltip("Like a camera cut: the next frame does not use the previous ones");

      // What an application loses when it does not implement them
      ImGui::SeparatorText("What if an input is missing?");
      PE::begin();
      PE::Checkbox("Jitter", &m_settings.jitter,
                   "To implement: move the camera by a fraction of a pixel, differently in each frame.\n"
                   "Without: no additional details when upscaling (try 3x), and aliasing");
      PE::Checkbox("Motion of objects", &m_settings.objectMotion,
                   "To implement: keep the previous transform of each object, for the motion vectors.\n"
                   "Without: only the motion of the camera is known, and the cube is noisy or blurred while it turns");
      PE::end();
    }
#endif

    if(m_oidn.isValid())
    {
      ImGui::TextDisabled("Network: %s, %s", m_oidn.weightsName(), m_oidn.usesTensorCores() ? "tensor cores" : "no tensor cores");
      ImGui::TextDisabled("Input: %ux%u, output: %ux%u", m_inputSize.width, m_inputSize.height, m_outputSize.width,
                          m_outputSize.height);
      ImGui::TextDisabled("Memory: %.1f MB, tiles: %u", m_oidn.memoryMB(), m_oidn.tileCount());
      ImGui::TextDisabled("GPU time: render %.2f ms, denoise %.2f ms", getGpuTimeMs("Path trace", true),
                          getGpuTimeMs("Denoise", true));
    }
    else
    {
      ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Denoiser not available");
    }

    ImGui::Separator();
    ImGui::TextDisabled("Click an image to display it");
    imageThumbnails();
  }

  void sceneUI()
  {
    namespace PE = nvgui::PropertyEditor;
    if(!ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen))
      return;
    PE::begin();
    if(PE::SliderFloat("Cube roughness", &m_settings.cubeRoughness, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp, "0: mirror, 1: rough"))
      sceneChanged();
    if(PE::SliderFloat("Light intensity", &m_settings.lightIntensity, s_minLightIntensity, s_maxLightIntensity, "%.3f",
                       ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp,
                       "From a dark to a very bright scene, to test the exposure of the denoiser (automatic, or the one in \"Denoiser\")"))
      sceneChanged();
    PE::Checkbox("Adapt the display", &m_settings.adaptDisplay,
                 "Same brightness on the screen for all light intensities: what still changes is due to the denoiser");
#if USE_ANIMATION
    if(PE::Combo("Cube animation", &m_settings.animation, "Static\0Transient\0Animated\0", -1,
                 "Transient: turns for one second, then stops for two"))
      m_time = 0.0f;
    PE::SliderFloat("Cube speed", &m_settings.cubeSpeed, -360.0f, 360.0f, "%.0f deg/s");
    PE::Checkbox("Moving camera", &m_settings.orbit);
    PE::Checkbox("Pause", &m_paused, "Also with the space bar over the viewport");
#endif
    PE::end();
  }

  // The accumulated frames and the reference are of the previous scene
  void sceneChanged()
  {
    m_accumulated = 0;
#if USE_QUALITY_TOOLS
    setFrozen(false);
#endif
  }

  void pathTracerUI()
  {
    namespace PE = nvgui::PropertyEditor;
    if(!ImGui::CollapsingHeader("Path Tracer"))
      return;
    bool changed = false;
    PE::begin();
    if(!isTemporal())
      changed |= PE::SliderInt("Max frames", &m_settings.maxFrames, 1, 10000, "%d", ImGuiSliderFlags_Logarithmic,
                               "Number of frames accumulated while nothing moves");
    changed |= PE::SliderInt("Samples per frame", &m_settings.samplesPerPixel, 1, 16);
    changed |= PE::SliderFloat("Firefly clamp", &m_settings.fireflyClamp, 1.0f, 1000.0f, "%.1f", ImGuiSliderFlags_Logarithmic,
                               "Maximum luminance of a sample, for a light intensity of 1");
    PE::end();
    if(changed)
      sceneChanged();
  }

#if USE_QUALITY_TOOLS
  void qualityUI()
  {
    namespace PE = nvgui::PropertyEditor;
    if(!ImGui::CollapsingHeader("Quality and Performance", ImGuiTreeNodeFlags_DefaultOpen))
      return;

    ImGui::BeginDisabled(m_comparison.isRunning());
    PE::begin();
    PE::Checkbox("Split view", &m_settings.splitView, "Compares two images. Hold the S key to move the separation with the mouse");
    if(m_settings.splitView)
      PE::Combo("Left image", &m_settings.splitLeft, s_viewNames, eViewCount);
    PE::SliderFloat("Zoom", &m_zoom, 1.0f, 16.0f, "%.1f", ImGuiSliderFlags_Logarithmic);

    bool frozen = m_frozen;
    if(PE::Checkbox("Freeze and compare", &frozen,
                    "Also with the C key. Stops everything, and compares the displayed frame with a reference of it"))
      setFrozen(frozen);
    PE::InputInt("Reference samples", &m_settings.referenceSpp, 1024, 4096, 0,
                 "Per pixel. The noise that remains in the reference limits the PSNR");
    PE::InputInt("Frames per filter", &m_settings.compareFrames, 10, 100, 0, "Of \"Compare all filters\"");
    m_settings.referenceSpp  = std::clamp(m_settings.referenceSpp, 16, 1 << 20);
    m_settings.compareFrames = std::clamp(m_settings.compareFrames, 30, 10000);
    PE::end();
    ImGui::EndDisabled();

    if(m_frozen && !m_comparison.isRunning())
      ImGui::Text("PSNR: %.2f dB (reference: %d / %d samples)", m_quality.psnr(), m_referenceSamples, m_settings.referenceSpp);

    if(m_comparison.isRunning())
    {
      const float progress =
          m_comparison.isMeasuring() ? float(m_comparison.current + 1) / float(m_comparison.cases.size()) : 0.0f;
      ImGui::ProgressBar(progress, ImVec2(-FLT_MIN, 0),
                         m_comparison.phase == FilterComparison::Phase::eWarmUp ? "Warming up" : nullptr);
    }
    if(ImGui::Button(m_comparison.isRunning() ? "Cancel" : "Compare all filters"))
    {
      if(m_comparison.isRunning())
      {
        cancelComparison();
        m_settings.compare = false;
        setFrozen(false);
      }
      else
      {
        startComparison();
      }
    }
    ImGui::SetItemTooltip("Runs the same frames with all filters, with the current animation, and compares the last one with a reference");
    if(!m_comparison.cases.empty())
      m_comparison.onUI();
  }
#endif

  //--------------------------------------------------------------------------------------------------
  // Clickable thumbnails of all images. The selected one is highlighted and displayed in the viewport.
  //
  void imageThumbnails()
  {
    static constexpr int    columns        = 3;
    static constexpr ImVec4 highlightColor = ImVec4(118.f / 255.f, 185.f / 255.f, 0.f, 1.f);

    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float width = std::clamp((ImGui::GetContentRegionAvail().x - spacing * (columns - 1)) / columns - 8.0f, 32.0f, 160.0f);
    const ImVec2 thumbSize(width, width / std::max(m_outputs.getAspectRatio(), 0.01f));

    const int displayed = getDisplayedView();
    int       column    = 0;
    for(int view = 0; view < eViewCount; view++)
    {
      if(!isViewAvailable(view))
        continue;

      if(column++ % columns != 0)
        ImGui::SameLine();
      ImGui::BeginGroup();
      const ImVec4 color = (view == displayed) ? highlightColor : ImGui::GetStyleColorVec4(ImGuiCol_Button);
      ImGui::PushStyleColor(ImGuiCol_Button, color);
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(color.x * 1.2f, color.y * 1.2f, color.z * 1.2f, 1.f));
      ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3, 3));
      ImGui::PushID(view);
      if(ImGui::ImageButton("##thumb", m_textures[view], thumbSize))
        m_settings.view = view;
      ImGui::PopID();
      ImGui::PopStyleVar();
      ImGui::PopStyleColor(2);

      // Dimmed: not used by the denoiser
      const bool rt     = m_settings.filter.filter == OidnFilter::eRT;
      const bool unused = m_settings.denoise
                          && ((rt && view == eViewAlbedo && m_settings.filter.guides < OidnFilter::eGuidesAlbedo)
                              || (rt && view == eViewNormal && m_settings.filter.guides < OidnFilter::eGuidesAlbedoNormal)
#if USE_TEMPORAL
                              || (view == eViewRoughness && !isTemporal())
#endif
                          );
      if(unused)
        ImGui::TextDisabled("%s (unused)", s_viewNames[view]);
      else
        ImGui::TextUnformatted(s_viewNames[view]);
      ImGui::EndGroup();
    }
  }

  void viewportUI()
  {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
    ImGui::Begin("Viewport");

    const ImVec2 corner = ImGui::GetCursorScreenPos();
    const ImVec2 size   = ImGui::GetContentRegionAvail();
    const int    view   = getDisplayedView();

    // Part of the image that is visible: around the center
    const float  border = 0.5f - 0.5f / m_zoom;
    const ImVec2 uv0(border, border), uv1(1.0f - border, 1.0f - border);
    ImGui::Image(m_textures[view], size, uv0, uv1);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImU32 white    = IM_COL32(255, 255, 255, 220);
    std::string title    = s_viewNames[view];
    if(view == eViewDenoised && m_settings.denoise)
      title += std::string(": ") + s_filterNames[m_settings.filter.filter];
#if USE_QUALITY_TOOLS
    if(m_settings.splitView && isViewAvailable(m_settings.splitLeft))
    {
      if(ImGui::IsWindowHovered() && ImGui::IsKeyDown(ImGuiKey_S))
        m_split = std::clamp((ImGui::GetMousePos().x - corner.x) / std::max(size.x, 1.0f), 0.0f, 1.0f);
      const float x = corner.x + size.x * m_split;
      drawList->AddImage(m_textures[m_settings.splitLeft], corner, ImVec2(x, corner.y + size.y), uv0,
                         ImVec2(uv0.x + (uv1.x - uv0.x) * m_split, uv1.y));
      drawList->AddLine(ImVec2(x, corner.y), ImVec2(x, corner.y + size.y), white);
      title = std::string(s_viewNames[m_settings.splitLeft]) + " | " + title;
    }
#endif
    if(!isTemporal())
      title += " (frame " + std::to_string(m_accumulated) + ")";
    drawList->AddText(ImVec2(corner.x + 8, corner.y + 8), white, title.c_str());

    if(ImGui::IsWindowHovered())
    {
#if USE_QUALITY_TOOLS
      const bool enabled = !m_comparison.isRunning();
#else
      const bool enabled = true;
#endif
      if(enabled && ImGui::IsKeyPressed(ImGuiKey_N, false))
      {
        m_settings.denoise = !m_settings.denoise;
        denoiserChanged();
      }
      if(enabled && ImGui::IsKeyPressed(ImGuiKey_Space, false))
        m_paused = !m_paused;
#if USE_QUALITY_TOOLS
      if(enabled && ImGui::IsKeyPressed(ImGuiKey_C, false))
        setFrozen(!m_frozen);
#endif
    }
    ImGui::End();
    ImGui::PopStyleVar();
  }

  //--------------------------------------------------------------------------------------------------
  nvapp::Application*      m_app{};
  VkDevice                 m_device{};
  nvvk::ResourceAllocator  m_allocator;
  nvvk::SamplerPool        m_samplerPool{};
  VkSampler                m_linearSampler{};
  nvshaders::Tonemapper    m_tonemapper{};
  shaderio::TonemapperData m_tonemapperData;

  // Images
  VkExtent2D                               m_inputSize{};
  VkExtent2D                               m_outputSize{};
  nvvk::RenderTarget                       m_inputs;
  nvvk::RenderTarget                       m_outputs;
  nvvk::RenderTarget                       m_inputViews;
  nvvk::RenderTarget                       m_outputViews;
  std::array<nvapp::ImTexture, eViewCount> m_textures;

  // #OIDN: the denoiser
  std::vector<const char*> m_enabledExtensions;  // device extensions (tells vk_oidn what it can use)
  OidnFilter               m_oidn;
  nvvk::Buffer             m_bExposure;            // eExposureBuffer
  bool                     m_recreate{false};      // the images and the denoiser, before the next frame
  bool                     m_denoiseAgain{false};  // even if no new frame was rendered
  bool                     m_resetHistory{false};  // temporal filter: ignore the previous frames

  // Rendering
  Settings            m_settings;
  CornellScene        m_scene;
  ComputePass         m_pathTracer;
  ComputePass         m_visualizer;
  nvvk::Buffer        m_bFrameInfo;
  shaderio::FrameInfo m_frameInfo{};     // of the last rendered frame
  uint32_t            m_frameIndex{0};   // number of rendered frames
  int                 m_accumulated{0};  // frames in the images
  float               m_time{0.0f};      // of the animation, in seconds
  bool                m_paused{false};   // the animation
  bool                m_frozen{false};   // the rendering and the denoiser, to compare with the reference
  glm::mat4           m_prevViewProj{0.0f};
  float               m_prevCubeAngle{0.0f};

  // Quality tools
  float m_zoom{1.0f};
#if USE_QUALITY_TOOLS
  float                     m_split{0.5f};
  int                       m_referenceSamples{0};
  QualityMeter              m_quality;
  FilterComparison          m_comparison;
  nvutils::PerformanceTimer m_warmUpTimer;
  Settings                  m_savedSettings;  // during the comparison
#endif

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
  Settings                     settings;

  nvutils::ParameterParser   cli(nvutils::getExecutablePath().stem().string());
  nvutils::ParameterRegistry reg;
  bool                       verbose = false;
  std::string                view    = s_viewNames[settings.view];
  reg.add({"verbose", "Verbose output of the Vulkan context"}, &verbose);
  reg.add({"headless", "Run without window and save the displayed image"}, &appInfo.headless, true);
  reg.add({"frames", "Number of frames to run in headless mode"}, &appInfo.headlessFrameCount);
  reg.addVector({"size", "Size of the window, or of the image in headless mode"}, &appInfo.windowSize);
  reg.add({"view", "Displayed image: noisy, albedo, normal, denoised, ... (the names in the user interface)"}, &view);
  reg.add({"denoise", "Enable the denoiser"}, &settings.denoise);
  reg.add({"filter", "Filter: 0 RT, 1 spatial, 2 temporal"}, &settings.filter.filter);
  reg.add({"quality", "RT filter: 0 fast, 1 balanced, 2 high"}, &settings.filter.quality);
  reg.add({"guides", "RT filter: 0 color only, 1 albedo, 2 albedo and normal"}, &settings.filter.guides);
  reg.add({"alpha", "Spatial and temporal filters: denoise the alpha channel"}, &settings.filter.alpha);
  reg.add({"exposureMode", "Exposure for the denoiser: 0 automatic, 1 manual, 2 from a buffer"}, &settings.exposureMode);
  reg.add({"exposure", "Value of the exposure for the denoiser"}, &settings.exposure);
  reg.add({"maxFrames", "Number of accumulated frames (RT and spatial filters)"}, &settings.maxFrames);
#if USE_TEMPORAL
  reg.add({"upscaling", "Temporal filter: 0 none, 1 1.5x, 2 2x, 3 3x"}, &settings.upscaling);
  reg.add({"depthFormat", "Temporal filter: 0 linear, 1 hardware, 2 hardware reversed"}, &settings.depthFormat);
  reg.add({"jitter", "Temporal filter: jitter the samples"}, &settings.jitter);
  reg.add({"objectMotion", "Temporal filter: motion vectors of moving objects"}, &settings.objectMotion);
#endif
  reg.add({"cubeRoughness", "Roughness of the cube: 0 mirror, 1 rough"}, &settings.cubeRoughness);
  reg.add({"lightIntensity", "Intensity of the light, from 0.001 to 1000"}, &settings.lightIntensity);
  reg.add({"adaptDisplay", "Same brightness of the displayed images for all light intensities"}, &settings.adaptDisplay);
#if USE_ANIMATION
  reg.add({"animation", "Cube: 0 static, 1 transient, 2 animated"}, &settings.animation);
  reg.add({"orbit", "Move the camera"}, &settings.orbit);
  reg.add({"cubeSpeed", "Speed of the cube, in degrees per second"}, &settings.cubeSpeed);
#endif
#if USE_QUALITY_TOOLS
  reg.add({"compare", "Compare all filters. In headless mode, exits when it is done"}, &settings.compare, true);
  reg.add({"compareFrames", "Number of frames of each filter in the comparison"}, &settings.compareFrames);
  reg.add({"referenceSpp", "Samples per pixel of the reference"}, &settings.referenceSpp);
#endif
  cli.add(reg);
  cli.parse(argc, argv);

  for(int i = 0; i < eViewCount; i++)
  {
    std::string name = s_viewNames[i];
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    std::transform(view.begin(), view.end(), view.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if(view == name)
      settings.view = i;
  }
  settings.filter.filter  = std::clamp(settings.filter.filter, 0, int(OidnFilter::eFilterCount) - 1);
  settings.filter.quality = std::clamp(settings.filter.quality, 0, 2);
  settings.filter.guides  = std::clamp(settings.filter.guides, 0, 2);
  settings.lightIntensity = std::clamp(settings.lightIntensity, s_minLightIntensity, s_maxLightIntensity);
  settings.upscaling      = std::clamp(settings.upscaling, 0, int(s_upscaling.size()) - 1);
  settings.maxFrames      = std::max(settings.maxFrames, 1);
  settings.compareFrames  = std::max(settings.compareFrames, 30);
  if(appInfo.headless)
    settings.fixedStep = true;  // always the same images
  if(settings.compare)
    appInfo.headlessFrameCount = 0;  // until the comparison closes the application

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

  // #OIDN: add the device extensions used by vk_oidn
  vkSetup.postSelectPhysicalDeviceCallback = [&](VkInstance instance, VkPhysicalDevice physicalDevice, nvvk::ContextInitInfo& info) {
    OidnFilter::addDeviceExtensions(instance, physicalDevice, info, coopMatFeature);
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
  for(const nvvk::ExtensionInfo& extension : vkContext.contextInfo.deviceExtensions)
    if(vkContext.hasExtensionEnabled(extension.extensionName))
      enabledExtensions.push_back(extension.extensionName);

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
    ImGuiID profilerID = ImGui::DockBuilderSplitNode(settingID, ImGuiDir_Down, 0.2F, nullptr, &settingID);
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
  app.addElement(std::make_shared<OidnDenoiserSample>(enabledExtensions, settings));

  app.run();
  app.deinit();
  vkContext.deinit();

  return 0;
}
