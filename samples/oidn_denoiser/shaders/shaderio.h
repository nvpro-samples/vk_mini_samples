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

#ifndef HOST_DEVICE_H
#define HOST_DEVICE_H

#define WORKGROUP_SIZE 16

#include "nvshaders/slang_types.h"

NAMESPACE_SHADERIO_BEGIN()

// Rectangular area light: corner + s * edgeU + t * edgeV, s and t in [0, 1].
// It emits on the side of cross(edgeU, edgeV).
struct Light
{
  float3 corner;
  float  _pad0;
  float3 edgeU;
  float  _pad1;
  float3 edgeV;
  float  _pad2;
  float3 emission;  // emitted radiance
  float  _pad3;
};

struct PushConstant
{
  int   frame;            // accumulation frame index (0 = restart)
  int   maxDepth;         // maximum path length
  int   samplesPerPixel;  // samples per pixel and per frame
  float fireflyClamp;     // maximum luminance of a sample
  Light light;
};

struct CameraInfo
{
  float4x4 projInv;
  float4x4 viewInv;
};

// Simple material: diffuse when ior is 0, otherwise smooth glass (dielectric) tinted by albedo
struct Material
{
  float3 albedo;
  float  ior;  // index of refraction, 0 for a diffuse surface
  float3 emission;
  float  _pad1;
};

// From primitive
struct Vertex
{
  float3 position;
  float3 normal;
  float2 t;
};

struct PrimMeshInfo
{
  uint64_t vertexAddress;
  uint64_t indexAddress;
};

struct InstanceInfo
{
  float4x4 transform;
  int      materialID;
  int      _pad0;
  int      _pad1;
  int      _pad2;
};

struct SceneInfo
{
  uint64_t materialAddress;
  uint64_t instInfoAddress;
  uint64_t primInfoAddress;
};

NAMESPACE_SHADERIO_END()

#endif  // HOST_DEVICE_H
