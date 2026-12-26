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

// A compute shader with one set of push descriptors and push constants

#include <initializer_list>
#include <span>
#include <utility>

#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/descriptors.hpp>
#include <nvvk/pipeline.hpp>

#include "common/utils.hpp"
#include "shaders/shaderio.h"

class ComputePass
{
public:
  void init(VkDevice                                                     device,
            std::initializer_list<std::pair<uint32_t, VkDescriptorType>> bindings,
            uint32_t                                                     pushSize,
            std::span<const uint32_t>                                    spirv)
  {
    m_device = device;
    for(const auto& [binding, type] : bindings)
      m_bindings.addBinding(binding, type, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    NVVK_CHECK(m_bindings.createDescriptorSetLayout(device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_setLayout));
    NVVK_DBG_NAME(m_setLayout);

    std::vector<VkPushConstantRange> ranges;
    if(pushSize > 0)
      ranges.push_back({.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = pushSize});
    NVVK_CHECK(nvvk::createPipelineLayout(device, &m_layout, std::span(&m_setLayout, 1), ranges));
    NVVK_DBG_NAME(m_layout);

    VkShaderModuleCreateInfo          moduleInfo = nvsamples::getShaderModuleCreateInfo(spirv);
    const VkComputePipelineCreateInfo createInfo{
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .pNext = &moduleInfo,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .pName = "main"},
        .layout = m_layout,
    };
    NVVK_CHECK(vkCreateComputePipelines(device, {}, 1, &createInfo, nullptr, &m_pipeline));
    NVVK_DBG_NAME(m_pipeline);
  }

  void deinit()
  {
    vkDestroyPipeline(m_device, m_pipeline, nullptr);
    vkDestroyPipelineLayout(m_device, m_layout, nullptr);
    vkDestroyDescriptorSetLayout(m_device, m_setLayout, nullptr);
  }

  VkWriteDescriptorSet binding(uint32_t index) const { return m_bindings.getWriteSet(index); }

  void cmdPushConstants(VkCommandBuffer cmd, const auto& constants) const
  {
    vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
  }

  // One invocation per pixel
  void cmdDispatch(VkCommandBuffer cmd, nvvk::WriteSetContainer& writes, VkExtent2D size) const
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, uint32_t(writes.size()), writes.data());
    vkCmdDispatch(cmd, (size.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, (size.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, 1);
  }

private:
  VkDevice                 m_device{};
  nvvk::DescriptorBindings m_bindings;
  VkDescriptorSetLayout    m_setLayout{};
  VkPipelineLayout         m_layout{};
  VkPipeline               m_pipeline{};
};
