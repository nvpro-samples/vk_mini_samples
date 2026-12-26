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
    Tools to measure the quality and the performance of the denoiser (USE_QUALITY_TOOLS). An application that only
    uses vk_oidn does not need them.

    - QualityMeter: compares two displayed images on the GPU: PSNR, and an image of the error
    - FilterComparison: list of the configurations that "Compare all filters" runs, and their results
*/
//////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <imgui.h>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/resource_allocator.hpp>

#include "compute_pass.hpp"
#include "shaders/dh_bindings.h"
#include "shaders/shaderio.h"

#include "_autogen/quality.slang.h"

class QualityMeter
{
public:
  void init(VkDevice device, nvvk::ResourceAllocator* allocator, uint32_t frameCycles)
  {
    m_allocator = allocator;
    m_readbacks.resize(frameCycles);

    m_pass.init(device,
                {{B_qualityImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                 {B_qualityReference, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                 {B_qualityError, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                 {B_qualityRowSums, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}},
                sizeof(shaderio::QualityPush), quality_slang);
  }

  void deinit()
  {
    resize(0);
    m_pass.deinit();
  }

  // The GPU must be idle
  void resize(uint32_t height)
  {
    m_allocator->destroyBuffer(m_rowSums);
    for(Readback& readback : m_readbacks)
    {
      m_allocator->destroyBuffer(readback.buffer);
      readback.pixels = 0;
    }
    m_psnr = 0.0;
    if(height == 0)
      return;
    const VkDeviceSize size = height * sizeof(uint32_t);
    NVVK_CHECK(m_allocator->createBuffer(m_rowSums, size,
                                         VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_rowSums.buffer);
    for(Readback& readback : m_readbacks)
    {
      NVVK_CHECK(m_allocator->createBuffer(readback.buffer, size, VK_BUFFER_USAGE_2_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                           VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT));
      NVVK_DBG_NAME(readback.buffer.buffer);
    }
  }

  // Reads the result of the last frame with the same cycle index, which the GPU has finished, then records the
  // comparison of this frame. The images are RGBA8.
  void cmdCompare(VkCommandBuffer cmd, uint32_t cycle, VkExtent2D size, VkImageView image, VkImageView reference, VkImageView error, float errorScale)
  {
    Readback& readback = m_readbacks[cycle];
    readResult(readback);
    readback.pixels = size.width * size.height;

    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    vkCmdFillBuffer(cmd, m_rowSums.buffer, 0, VK_WHOLE_SIZE, 0);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    nvvk::WriteSetContainer writes{};
    writes.append(m_pass.binding(B_qualityImage), image, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pass.binding(B_qualityReference), reference, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pass.binding(B_qualityError), error, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_pass.binding(B_qualityRowSums), m_rowSums);
    m_pass.cmdPushConstants(cmd, shaderio::QualityPush{.errorScale = errorScale});
    m_pass.cmdDispatch(cmd, writes, size);

    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    const VkBufferCopy region{.size = size.height * sizeof(uint32_t)};
    vkCmdCopyBuffer(cmd, m_rowSums.buffer, readback.buffer.buffer, 1, &region);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT);
  }

  // Forgets the results of the comparisons that are still running
  void invalidate()
  {
    for(Readback& readback : m_readbacks)
      readback.pixels = 0;
    m_psnr = 0.0;
  }

  // Peak signal-to-noise ratio of the displayed colors in dB, higher is better. 0: not known yet
  double psnr() const { return m_psnr; }

private:
  struct Readback
  {
    nvvk::Buffer buffer;
    uint32_t     pixels = 0;  // 0: nothing to read
  };

  void readResult(const Readback& readback)
  {
    if(readback.pixels == 0)
      return;
    NVVK_CHECK(vmaInvalidateAllocation(*m_allocator, readback.buffer.allocation, 0, VK_WHOLE_SIZE));
    const uint32_t* rows = reinterpret_cast<const uint32_t*>(readback.buffer.mapping);
    double          sum  = 0.0;
    for(size_t i = 0; i < readback.buffer.bufferSize / sizeof(uint32_t); i++)
      sum += rows[i];
    const double meanSquaredError = std::max(sum / (3.0 * readback.pixels), 1e-6);
    m_psnr                        = 10.0 * std::log10(255.0 * 255.0 / meanSquaredError);
  }

  nvvk::ResourceAllocator* m_allocator{};
  ComputePass              m_pass;
  nvvk::Buffer             m_rowSums;
  std::vector<Readback>    m_readbacks;  // one per frame in flight
  double                   m_psnr = 0.0;
};

//--------------------------------------------------------------------------------------------------
// Runs the same frames with each configuration, and compares the last one with a reference image of that moment.
// All configurations get the same number of samples per pixel of their input.
//
struct FilterComparison
{
  struct Case
  {
    std::string name;
    bool        denoise = true;
    int         filter  = 0;  // OidnFilter::Filter
    int         quality = 0;  // vkoidn::Quality
    int         scale   = 0;  // index of the render scale

    // Results
    VkExtent2D inputSize{};
    double     renderMs  = 0.0;  // medians of the GPU times
    double     denoiseMs = 0.0;
    bool       steady    = true;  // false: the time of the denoiser varied, it isn't reliable
    double     memoryMB  = 0.0;
    double     psnr      = 0.0;
  };

  enum class Phase
  {
    eIdle,
    eWarmUp,     // running each configuration, until the driver has finished optimizing the shaders
    eReference,  // rendering the reference of the last frame
    eFrames,     // rendering the frames of a configuration
    eMeasure,    // waiting for the comparison of the last frame
  };

  std::vector<Case>   cases;
  Phase               phase   = Phase::eIdle;
  size_t              current = 0;  // case
  int                 frame   = 0;  // of the phase
  std::vector<double> renderTimes;
  std::vector<double> denoiseTimes;

  // Drivers can compile the shaders again in the background, with more optimizations. On NVIDIA GPUs, this happened once, about
  // five seconds after their first use, and the frames took up to ten times longer for two seconds: measure after that.
  static constexpr int    kWarmUpFrames  = 10;   // of each configuration
  static constexpr double kWarmUpSeconds = 8.0;  // with the last one

  bool isMeasuring() const { return phase == Phase::eFrames || phase == Phase::eMeasure; }
  bool isRunning() const { return phase != Phase::eIdle; }
  bool hasResults() const { return !cases.empty() && !isRunning(); }

  static double median(std::vector<double> values)
  {
    if(values.empty())
      return 0.0;
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    return values[values.size() / 2];
  }

  // At least 90% of the values are within 20% of the median
  static bool isSteady(const std::vector<double>& values)
  {
    const double  mid      = median(values);
    const int64_t outliers = std::ranges::count_if(values, [&](double v) { return std::abs(v - mid) > 0.2 * mid; });
    return outliers * 10 <= int64_t(values.size());
  }

  static std::string denoiseTime(const Case& c) { return fmt::format("{:.2f}{}", c.denoiseMs, c.steady ? "" : "*"); }

  // Table with the results, as text
  std::string toString() const
  {
    std::string text = fmt::format("{:<24} {:>10} {:>10} {:>11} {:>10} {:>10}\n", "Filter", "Input", "Render ms",
                                   "Denoise ms", "Memory MB", "PSNR dB");
    for(const Case& c : cases)
      text += fmt::format("{:<24} {:>10} {:>10.2f} {:>11} {:>10.1f} {:>10.2f}\n", c.name,
                          fmt::format("{}x{}", c.inputSize.width, c.inputSize.height), c.renderMs, denoiseTime(c),
                          c.memoryMB, c.psnr);
    if(std::ranges::any_of(cases, [](const Case& c) { return !c.steady; }))
      text += "* The time varied during the measurement: it is not reliable. Is the GPU used by another application?\n";
    return text;
  }

  void onUI() const
  {
    if(!ImGui::BeginTable("Comparison", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit))
      return;
    for(const char* header : {"Filter", "Render ms", "Denoise ms", "MB", "PSNR dB"})
      ImGui::TableSetupColumn(header, header[0] == 'F' ? ImGuiTableColumnFlags_WidthStretch : 0);
    ImGui::TableHeadersRow();
    for(size_t i = 0; i < cases.size(); i++)
    {
      const Case& c = cases[i];
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(c.name.c_str());
      if(isRunning() && (!isMeasuring() || i >= current))
      {
        ImGui::TableNextRow();
        continue;
      }
      for(const std::string& value : {fmt::format("{:.2f}", c.renderMs), denoiseTime(c),
                                      fmt::format("{:.0f}", c.memoryMB), fmt::format("{:.2f}", c.psnr)})
      {
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(value.c_str());
      }
    }
    ImGui::EndTable();
  }
};
