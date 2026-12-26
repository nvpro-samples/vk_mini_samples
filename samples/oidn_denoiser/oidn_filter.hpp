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

#pragma once

//////////////////////////////////////////////////////////////////////////
/*
    Everything that an application needs to use vk_oidn, without the rest of the sample

    1. OidnFilter::addDeviceExtensions()  before the VkDevice is created: extensions that vk_oidn uses
    2. OidnFilter::init()                 once: creates the vkoidn::Context, with the compute pipelines
    3. OidnFilter::create()               when the size or a setting changes: creates the vkoidn::Denoiser and
                                          uploads the weights of the network
    4. OidnFilter::denoise()              every frame: barrier, vkoidn::Denoiser::cmdDenoise(), barrier

    There are three filters:

                       eRT                     eSpatial (3.0)        eTemporal (3.0)
      OIDN             RT, 2.x                 RTViewportSpatial-    RTViewportTemporal-
                                               Denoise               DenoiseUpscale
      made for         final images            interaction           real-time rendering
      uses             one image               one image             all previous frames
      guides           albedo and normal,      albedo, normal        albedo, normal, roughness, specular albedo,
                       both optional                                 depth, motion
      upscaling        no                      no                    up to 3x per axis
      quality levels   3                       1                     1
*/
//////////////////////////////////////////////////////////////////////////

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <glm/glm.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/context.hpp>
#include <vk_oidn/vk_oidn.h>

#if !defined(VK_OIDN_HAS_VIEWPORT_FILTER) || !defined(VK_OIDN_HAS_TEMPORAL_FILTER)
#error "This sample needs a version of vk_oidn with the filters of Open Image Denoise 3.0"
#endif

class OidnFilter
{
public:
  enum Filter
  {
    eRT,
    eSpatial,
#if USE_TEMPORAL
    eTemporal,
#endif
    eFilterCount
  };

  // Guide images of the RT filter. The other filters need all of theirs.
  enum Guides
  {
    eGuidesNone,
    eGuidesAlbedo,
    eGuidesAlbedoNormal,
  };

  // Changing one of these needs a new denoiser
  struct Settings
  {
    int  filter  = eFilterCount - 1;
    int  quality = int(vkoidn::Quality::eHigh);  // RT filter
    int  guides  = eGuidesAlbedoNormal;          // RT filter
    bool alpha   = false;                        // eSpatial, eTemporal: denoise the alpha channel too
  };

  // Images and parameters of a frame. All images are storage images in VK_IMAGE_LAYOUT_GENERAL.
  struct Frame
  {
    vkoidn::ImageViewImage color;
    vkoidn::ImageViewImage albedo;
    vkoidn::ImageViewImage normal;  // eTemporal: with the roughness in the alpha (or use DenoiseInputs::roughnessView)
    vkoidn::ImageViewImage output;

    // Exposure of the color for the network. It does not change the brightness of the output.
    float           exposure        = std::numeric_limits<float>::quiet_NaN();  // NaN: automatic
    VkDeviceAddress exposureAddress = 0;                                        // or a float in a buffer

#if USE_TEMPORAL
    vkoidn::ImageViewImage specularAlbedo;
    vkoidn::ImageViewImage depth;
    vkoidn::ImageViewImage motion;
    glm::vec2              jitter{0.0F};  // pixel center - sample position, in pixels of the input
    bool                   hardwareDepth = false;
    bool                   reversedDepth = false;
    glm::vec2              clipPlanes{0.0F};      // for hardware depth
    bool                   resetHistory = false;  // the previous frame shows something else (camera cut)
#endif
  };

  //--------------------------------------------------------------------------------------------------
  // #OIDN 1: adds the device extensions that vk_oidn can use (VK_KHR_cooperative_matrix for the tensor cores, when
  // supported, and VK_KHR_push_descriptor). Call it from nvvk::ContextInitInfo::postSelectPhysicalDeviceCallback.
  // The features of the core (shaderFloat16, shaderInt8, storageBuffer16BitAccess, bufferDeviceAddress,
  // vulkanMemoryModel, subgroupSizeControl, maintenance4, ...) are enabled by nvvk::Context, which enables all of
  // them; other applications can call vkoidn::enableRequiredFeatures().
  //
  static void addDeviceExtensions(VkInstance                                    instance,
                                  VkPhysicalDevice                              physicalDevice,
                                  nvvk::ContextInitInfo&                        info,
                                  VkPhysicalDeviceCooperativeMatrixFeaturesKHR& coopMatFeature)
  {
    std::vector<const char*> names;
    vkoidn::getRequiredDeviceExtensions(instance, physicalDevice, vkGetInstanceProcAddr, names);
    for(const char* name : names)
    {
      bool present = false;
      for(const nvvk::ExtensionInfo& extension : info.deviceExtensions)
        present |= strcmp(extension.extensionName, name) == 0;
      if(present)
        continue;
      const bool isCoopMat = strcmp(name, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
      info.deviceExtensions.push_back({.extensionName = name, .feature = isCoopMat ? &coopMatFeature : nullptr});
    }
  }

  //--------------------------------------------------------------------------------------------------
  // #OIDN 2: the context holds the compute pipelines of all filters (once per device). vk_oidn does not link the
  // Vulkan loader: it gets the functions from vkGet*ProcAddr. It must know which extensions are enabled.
  //
  void init(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device, const std::vector<const char*>& enabledExtensions)
  {
    const vkoidn::ContextCreateInfo contextInfo{
        .instance              = instance,
        .physicalDevice        = physicalDevice,
        .device                = device,
        .getInstanceProcAddr   = vkGetInstanceProcAddr,
        .getDeviceProcAddr     = vkGetDeviceProcAddr,
        .enabledExtensions     = enabledExtensions.data(),
        .enabledExtensionCount = uint32_t(enabledExtensions.size()),
    };
    if(check(vkoidn::Context::create(contextInfo, m_context), "creation of the context"))
      LOGI("vk_oidn: %s, tensor cores (VK_KHR_cooperative_matrix): %s\n", m_context->getDeviceName(),
           usesTensorCores() ? "yes" : "no");
  }

  // The GPU must have finished all command buffers that use the denoiser. Call it before the device is destroyed.
  void deinit()
  {
    m_denoiser.reset();
    m_context.reset();
  }

  //--------------------------------------------------------------------------------------------------
  // #OIDN 3: a denoiser is created for a size and a filter. This records the upload of its weights into cmd, which
  // must be executed before the first denoise(). The GPU must have finished using the previous denoiser.
  //
  bool create(VkCommandBuffer cmd, VkExtent2D inputSize, VkExtent2D outputSize, const Settings& settings)
  {
    m_denoiser.reset();
    m_settings = settings;
    if(!m_context)
      return false;

    vkoidn::DenoiserCreateInfo info{.width = outputSize.width, .height = outputSize.height};
    switch(settings.filter)
    {
      case eRT:
        info.filter  = vkoidn::Filter::eRT;
        info.hdr     = true;
        info.albedo  = settings.guides >= eGuidesAlbedo;
        info.normal  = settings.guides >= eGuidesAlbedoNormal;
        info.quality = vkoidn::Quality(settings.quality);
        break;
      case eSpatial:
        info.filter = vkoidn::Filter::eViewportSpatial;
        info.albedo = true;  // both are required
        info.normal = true;
        info.alpha  = settings.alpha;
        break;
#if USE_TEMPORAL
      case eTemporal:  // all guides are required
        info.filter      = vkoidn::Filter::eViewportTemporal;
        info.inputWidth  = inputSize.width;  // the output can be up to 3 times larger per axis
        info.inputHeight = inputSize.height;
        info.alpha       = settings.alpha;
        break;
#endif
    }
    return check(vkoidn::Denoiser::create(*m_context, cmd, info, m_denoiser), "creation of the denoiser");
  }

  //--------------------------------------------------------------------------------------------------
  // #OIDN 4: records the denoising of a frame. There is no submission and no wait on the host.
  //
  bool denoise(VkCommandBuffer cmd, const Frame& frame)
  {
    if(!m_denoiser)
      return false;

    // The images written by the renderer must be visible to compute shaders. The output, too: unless the alpha is
    // denoised, vk_oidn reads it to preserve its alpha.
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkoidn::DenoiseInputs inputs;
    inputs.colorView         = frame.color;
    inputs.outputView        = frame.output;
    inputs.inputScale        = frame.exposure;
    inputs.inputScaleAddress = frame.exposureAddress;

    const int guides = m_settings.filter == eRT ? m_settings.guides : int(eGuidesAlbedoNormal);
    if(guides >= eGuidesAlbedo)
      inputs.albedoView = frame.albedo;
    if(guides >= eGuidesAlbedoNormal)
      inputs.normalView = frame.normal;

#if USE_TEMPORAL
    if(m_settings.filter == eTemporal)
    {
      inputs.specularAlbedoView = frame.specularAlbedo;
      inputs.depthView          = frame.depth;
      inputs.motionView         = frame.motion;
      inputs.jitterOffset[0]    = frame.jitter.x;
      inputs.jitterOffset[1]    = frame.jitter.y;
      inputs.hardwareDepth      = frame.hardwareDepth;
      if(frame.hardwareDepth)
      {
        inputs.invertedDepth = frame.reversedDepth;
        inputs.cameraNear    = frame.clipPlanes.x;
        inputs.cameraFar     = frame.clipPlanes.y;
      }
      inputs.resetHistory = frame.resetHistory;
    }
#endif

    const bool success = check(m_denoiser->cmdDenoise(cmd, inputs), "denoising");

    // The output is written by compute shaders
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
    return success;
  }

  bool        isValid() const { return m_denoiser != nullptr; }
  bool        usesTensorCores() const { return m_context && m_context->isCooperativeMatrixEnabled(); }
  double      memoryMB() const { return m_denoiser ? double(m_denoiser->getMemoryUsage()) / (1024.0 * 1024.0) : 0.0; }
  uint32_t    tileCount() const { return m_denoiser ? m_denoiser->getTileCount() : 0; }
  const char* weightsName() const { return m_denoiser ? m_denoiser->getWeightsName() : ""; }

private:
  static bool check(vkoidn::Result result, const char* what)
  {
    if(result != vkoidn::Result::eSuccess)
      LOGE("vk_oidn: %s failed: %s\n", what, vkoidn::getResultString(result));
    return result == vkoidn::Result::eSuccess;
  }

  Settings                          m_settings;
  std::unique_ptr<vkoidn::Context>  m_context;  // must outlive the denoiser
  std::unique_ptr<vkoidn::Denoiser> m_denoiser;
};
