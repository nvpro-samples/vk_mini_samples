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
    The scene: a Cornell box with a glass sphere and a glossy metal cube, which can rotate (USE_ANIMATION)

    For the motion vectors of the temporal filter, each instance also has its transformation in the previous frame.
*/
//////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <span>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nvapp/application.hpp>
#include <nvutils/primitives.hpp>
#include <nvvk/acceleration_structures.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/staging.hpp>

#include "shaders/shaderio.h"

class CornellScene
{
public:
  void init(nvapp::Application* app, nvvk::ResourceAllocator* allocator)
  {
    m_app       = app;
    m_device    = app->getDevice();
    m_allocator = allocator;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m_asProperties};
    vkGetPhysicalDeviceProperties2(app->getPhysicalDevice(), &properties);

    createGeometry();
    createBuffers();
    createBottomLevelAS();
    createTopLevelAS();
  }

  void deinit()
  {
    for(PrimitiveMeshVk& mesh : m_bMeshes)
    {
      m_allocator->destroyBuffer(mesh.vertices);
      m_allocator->destroyBuffer(mesh.indices);
    }
    for(nvvk::Buffer* buffer : {&m_bPrimInfo, &m_bSceneInfo, &m_bInstInfo, &m_bMaterials, &m_bTlasInstances, &m_bTlasScratch})
      m_allocator->destroyBuffer(*buffer);
    for(nvvk::AccelerationStructure& blas : m_bottomAs)
      m_allocator->destroyAcceleration(blas);
    m_allocator->destroyAcceleration(m_topAs);
  }

  //--------------------------------------------------------------------------------------------------
  // Moves the scene to its state of this frame: records the update of the transformations and, if something moved, of
  // the TLAS. Must be called once per rendered frame, also when nothing moves: the previous transformations change
  // in the frame after the last movement, too.
  //
  void cmdUpdate(VkCommandBuffer cmd, float cubeAngle, float cubeRoughness)
  {
    if(m_materials[eMatMetal].roughness != cubeRoughness)
    {
      m_materials[eMatMetal].roughness = cubeRoughness;
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);
      vkCmdUpdateBuffer(cmd, m_bMaterials.buffer, 0, std::span(m_materials).size_bytes(), m_materials.data());
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

    m_nodes[m_cubeNode].rotation = glm::angleAxis(cubeAngle, glm::vec3(0, 1, 0));

    std::vector<shaderio::InstanceInfo> instances = m_instances;  // of the previous frame
    bool                                moved     = false;
    for(size_t i = 0; i < m_nodes.size(); i++)
    {
      instances[i].prevTransform = m_instances[i].transform;
      instances[i].transform     = m_nodes[i].localMatrix();
      moved |= instances[i].transform != instances[i].prevTransform;
    }
    const bool changed = moved || m_moved;
    m_instances        = instances;
    m_moved            = moved;
    if(!changed)
      return;

    // The previous frame may still read the buffers and the TLAS
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);
    vkCmdUpdateBuffer(cmd, m_bInstInfo.buffer, 0, std::span(m_instances).size_bytes(), m_instances.data());
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    if(moved)
      cmdBuildTopLevelAS(cmd);
  }

  const nvvk::AccelerationStructure& topLevelAS() const { return m_topAs; }
  const nvvk::Buffer&                sceneInfo() const { return m_bSceneInfo; }
  const shaderio::Light&             light() const { return m_light; }

private:
  enum
  {
    eMatWhite,
    eMatRed,
    eMatGreen,
    eMatLight,
    eMatGlass,
    eMatMetal
  };

  struct PrimitiveMeshVk
  {
    nvvk::Buffer vertices;
    nvvk::Buffer indices;
  };

  //--------------------------------------------------------------------------------------------------
  // Cornell box: 2 x 2 x 2 units, open on +Z, with an area light below the ceiling
  //
  void createGeometry()
  {
    m_materials = {
        {.albedo = {0.73f, 0.73f, 0.73f}, .roughness = 1.0f},
        {.albedo = {0.65f, 0.05f, 0.05f}, .roughness = 1.0f},
        {.albedo = {0.12f, 0.45f, 0.15f}, .roughness = 1.0f},
        {.albedo = {0.78f, 0.78f, 0.78f}, .roughness = 1.0f, .emission = {17.0f, 12.0f, 4.0f}},
        {.albedo = {1.0f, 1.0f, 1.0f}, .ior = 1.5f},
        {.albedo = {0.95f, 0.76f, 0.52f}, .roughness = 0.35f, .metallic = 1.0f},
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
    const glm::vec3 xAxis = {1, 0, 0}, zAxis = {0, 0, 1};
    const glm::quat noRotation = glm::quat(1, 0, 0, 0);

    addNode(eMeshPlane, eMatWhite, {0, 0, 0}, noRotation, wallScale);                                     // floor
    addNode(eMeshPlane, eMatWhite, {0, 2, 0}, glm::angleAxis(glm::pi<float>(), xAxis), wallScale);        // ceiling
    addNode(eMeshPlane, eMatWhite, {0, 1, -1}, glm::angleAxis(glm::half_pi<float>(), xAxis), wallScale);  // back
    addNode(eMeshPlane, eMatRed, {-1, 1, 0}, glm::angleAxis(-glm::half_pi<float>(), zAxis), wallScale);   // left
    addNode(eMeshPlane, eMatGreen, {1, 1, 0}, glm::angleAxis(glm::half_pi<float>(), zAxis), wallScale);   // right
    addNode(eMeshSphere, eMatGlass, {0.34f, 0.35f, 0.36f}, noRotation, {0.7f, 0.7f, 0.7f});
    m_cubeNode = m_nodes.size();
    addNode(eMeshCube, eMatMetal, {-0.33f, 0.6f, -0.28f}, noRotation, {0.6f, 1.2f, 0.6f});  // rotation: cmdUpdate()

    // Area light, slightly below the ceiling and facing down
    const glm::vec2 lightSize = {0.47f, 0.38f};
    const float     lightY    = 1.999f;
    addNode(eMeshPlane, eMatLight, {0, lightY, 0}, glm::angleAxis(glm::pi<float>(), xAxis),
            {lightSize.x, 1.0f, lightSize.y});
    m_light.corner   = {-0.5f * lightSize.x, lightY, -0.5f * lightSize.y};
    m_light.edgeU    = {lightSize.x, 0, 0};
    m_light.edgeV    = {0, 0, lightSize.y};  // cross(edgeU, edgeV) points down
    m_light.emission = m_materials[eMatLight].emission;
  }

  //--------------------------------------------------------------------------------------------------
  // Geometry, instances and materials
  //
  void createBuffers()
  {
    VkCommandBuffer       cmd = m_app->createTempCmdBuffer();
    nvvk::StagingUploader uploader;
    uploader.init(m_allocator, true);

    const VkBufferUsageFlags2 usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
    const VkBufferUsageFlags2 rtUsage = usage | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    std::vector<shaderio::PrimMeshInfo> primInfo;
    for(const nvutils::PrimitiveMesh& mesh : m_meshes)
    {
      PrimitiveMeshVk& m = m_bMeshes.emplace_back();
      NVVK_CHECK(m_allocator->createBuffer(m.vertices, std::span(mesh.vertices).size_bytes(), rtUsage));
      NVVK_CHECK(m_allocator->createBuffer(m.indices, std::span(mesh.triangles).size_bytes(), rtUsage));
      NVVK_CHECK(uploader.appendBuffer(m.vertices, 0, std::span(mesh.vertices)));
      NVVK_CHECK(uploader.appendBuffer(m.indices, 0, std::span(mesh.triangles)));
      NVVK_DBG_NAME(m.vertices.buffer);
      NVVK_DBG_NAME(m.indices.buffer);
      primInfo.push_back({.vertexAddress = m.vertices.address, .indexAddress = m.indices.address});
    }
    NVVK_CHECK(m_allocator->createBuffer(m_bPrimInfo, std::span(primInfo).size_bytes(), usage));
    NVVK_CHECK(uploader.appendBuffer(m_bPrimInfo, 0, std::span(primInfo)));
    NVVK_DBG_NAME(m_bPrimInfo.buffer);

    for(const nvutils::Node& node : m_nodes)
      m_instances.push_back({.transform = node.localMatrix(), .prevTransform = node.localMatrix(), .materialID = node.material});
    NVVK_CHECK(m_allocator->createBuffer(m_bInstInfo, std::span(m_instances).size_bytes(), usage | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    NVVK_CHECK(uploader.appendBuffer(m_bInstInfo, 0, std::span(m_instances)));
    NVVK_DBG_NAME(m_bInstInfo.buffer);

    NVVK_CHECK(m_allocator->createBuffer(m_bMaterials, std::span(m_materials).size_bytes(), usage | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    NVVK_CHECK(uploader.appendBuffer(m_bMaterials, 0, std::span(m_materials)));
    NVVK_DBG_NAME(m_bMaterials.buffer);

    const shaderio::SceneInfo sceneInfo{
        .materialAddress = m_bMaterials.address,
        .instInfoAddress = m_bInstInfo.address,
        .primInfoAddress = m_bPrimInfo.address,
    };
    NVVK_CHECK(m_allocator->createBuffer(m_bSceneInfo, sizeof(shaderio::SceneInfo), VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT));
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
    NVVK_CHECK(m_allocator->createBuffer(scratchBuffer, maxScratchSize,
                                         VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_AUTO, {}, m_asProperties.minAccelerationStructureScratchOffsetAlignment));

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();
    for(size_t i = 0; i < m_bottomAs.size(); i++)
    {
      NVVK_CHECK(m_allocator->createAcceleration(m_bottomAs[i], blasData[i].makeCreateInfo()));
      NVVK_DBG_NAME(m_bottomAs[i].accel);
      blasData[i].cmdBuildAccelerationStructure(cmd, m_bottomAs[i].accel, scratchBuffer.address);
    }
    m_app->submitAndWaitTempCmdBuffer(cmd);
    m_allocator->destroyBuffer(scratchBuffer);
  }

  //--------------------------------------------------------------------------------------------------
  // TLAS with one instance per node. It is small, so it is built again when something moves.
  //
  void createTopLevelAS()
  {
    const VkBufferUsageFlags2 usage = VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
    NVVK_CHECK(m_allocator->createBuffer(m_bTlasInstances, m_nodes.size() * sizeof(VkAccelerationStructureInstanceKHR),
                                         usage | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_bTlasInstances.buffer);

    m_tlasData.asType = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    m_tlasData.addGeometry(m_tlasData.makeInstanceGeometry(m_nodes.size(), m_bTlasInstances.address));
    const VkAccelerationStructureBuildSizesInfoKHR sizeInfo =
        m_tlasData.finalizeGeometry(m_device, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
    NVVK_CHECK(m_allocator->createBuffer(m_bTlasScratch, sizeInfo.buildScratchSize, usage | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_AUTO, {}, m_asProperties.minAccelerationStructureScratchOffsetAlignment));
    NVVK_DBG_NAME(m_bTlasScratch.buffer);
    NVVK_CHECK(m_allocator->createAcceleration(m_topAs, m_tlasData.makeCreateInfo()));
    NVVK_DBG_NAME(m_topAs.accel);

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();
    cmdBuildTopLevelAS(cmd);
    m_app->submitAndWaitTempCmdBuffer(cmd);
  }

  void cmdBuildTopLevelAS(VkCommandBuffer cmd)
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
    // The scratch buffer may still be used by the build of the previous frame
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    vkCmdUpdateBuffer(cmd, m_bTlasInstances.buffer, 0, std::span(instances).size_bytes(), instances.data());
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    m_tlasData.cmdBuildAccelerationStructure(cmd, m_topAs.accel, m_bTlasScratch.address);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  }

  nvapp::Application*      m_app{};
  VkDevice                 m_device{};
  nvvk::ResourceAllocator* m_allocator{};

  std::vector<nvutils::PrimitiveMesh> m_meshes;
  std::vector<nvutils::Node>          m_nodes;
  std::vector<shaderio::Material>     m_materials;
  shaderio::Light                     m_light{};
  size_t                              m_cubeNode{};

  std::vector<shaderio::InstanceInfo> m_instances;  // of the last rendered frame
  bool                                m_moved{};    // something moved in the last frame

  std::vector<PrimitiveMeshVk> m_bMeshes;
  nvvk::Buffer                 m_bPrimInfo;
  nvvk::Buffer                 m_bSceneInfo;
  nvvk::Buffer                 m_bInstInfo;
  nvvk::Buffer                 m_bMaterials;
  nvvk::Buffer                 m_bTlasInstances;
  nvvk::Buffer                 m_bTlasScratch;

  std::vector<nvvk::AccelerationStructure> m_bottomAs;
  nvvk::AccelerationStructure              m_topAs;
  nvvk::AccelerationStructureBuildData     m_tlasData;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR m_asProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
};
