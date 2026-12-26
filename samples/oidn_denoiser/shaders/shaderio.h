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

// Bits of FrameInfo::flags
#define FLAG_TEMPORAL 1   // render for the temporal filter: one jitter for the whole image, no accumulation, all guides
#define FLAG_REFERENCE 2  // render the converged reference: only the color, always accumulated
#define FLAG_HARDWARE_DEPTH 4     // write the depth like a depth buffer, instead of the distance to the camera plane
#define FLAG_REVERSED_DEPTH 8     // reverse-Z: 1 at the near plane
#define FLAG_NO_OBJECT_MOTION 16  // to see the effect of this mistake: motion of the camera only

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

// Everything that changes per frame
struct FrameInfo
{
  float4x4 projInv;
  float4x4 viewInv;
  float4x4 viewProj;      // without jitter
  float4x4 prevViewProj;  // of the previous frame
  Light    light;
  float2   jitter;           // FLAG_TEMPORAL: pixel center - sample position, in pixels, in [-0.5, 0.5]
  int      accumulated;      // frames already accumulated in the images (0 = restart)
  uint     seed;             // different for each frame
  int      maxDepth;         // maximum path length
  int      samplesPerPixel;  // samples per pixel and per frame
  float    fireflyClamp;     // maximum luminance of a sample
  int      flags;            // FLAG_*
  float2   clipPlanes;       // near, far
  float2   _pad;
};

// Metals with a lower roughness are perfect mirrors
#define MIRROR_ROUGHNESS 0.02f

// Material: rough dielectric or metal; smooth glass, tinted by the albedo, when ior is not 0
struct Material
{
  float3 albedo;
  float  roughness;
  float3 emission;
  float  metallic;
  float  ior;
  float  _pad0;
  float  _pad1;
  float  _pad2;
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
  float4x4 prevTransform;  // of the previous frame, for the motion vectors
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

// visualize.slang
#define VISUALIZE_COLOR 0   // reflectance
#define VISUALIZE_NORMAL 1  // * 0.5 + 0.5
#define VISUALIZE_ALPHA 2   // roughness, coverage
#define VISUALIZE_DEPTH 3
#define VISUALIZE_MOTION 4

struct VisualizePush
{
  int    mode;
  int    flags;       // FLAG_* of the frame
  float2 clipPlanes;  // near, far
  float  scale;       // of the depth and the motion
};

struct QualityPush
{
  float errorScale;  // of the error image
};

NAMESPACE_SHADERIO_END()

#endif  // HOST_DEVICE_H
