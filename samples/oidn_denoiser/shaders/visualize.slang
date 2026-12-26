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

// Converts a guide image to a color that can be displayed

#include "dh_bindings.h"
#include "shaderio.h"

[[vk::push_constant]]
ConstantBuffer<VisualizePush> pushConst;
[[vk::binding(B_visualizeInput)]]
RWTexture2D<float4> inputImage;
[[vk::binding(B_visualizeOutput)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> outputImage;

[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void main(uint3 threadIdx: SV_DispatchThreadID)
{
  uint2 imageSize;
  outputImage.GetDimensions(imageSize.x, imageSize.y);
  const uint2 pixel = threadIdx.xy;
  if(any(pixel >= imageSize))
    return;

  const float4 value = inputImage[pixel];
  float3       color;
  switch(pushConst.mode)
  {
    case VISUALIZE_COLOR:
      color = pow(saturate(value.xyz), float3(1.0 / 2.2));
      break;
    case VISUALIZE_NORMAL:
      color = value.xyz * 0.5 + 0.5;
      break;
    case VISUALIZE_ALPHA:
      color = float3(value.w);
      break;
    case VISUALIZE_DEPTH: {
      // The same image for all kinds of depth: near surfaces are bright, the background is black
      float depth = value.x;
      if((pushConst.flags & FLAG_HARDWARE_DEPTH) != 0)
      {
        const float n = pushConst.clipPlanes.x;
        const float f = pushConst.clipPlanes.y;
        const float d = (pushConst.flags & FLAG_REVERSED_DEPTH) != 0 ? 1.0 - depth : depth;
        depth         = d >= 1.0 ? 0.0 : n * f / (f - d * (f - n));
      }
      color = float3(depth > 0.0 ? exp2(-depth * pushConst.scale) : 0.0);
      break;
    }
    default:  // VISUALIZE_MOTION: gray where nothing moves; red: x, green: y, blue: depth
      color = 0.5 + value.xyz * float3(1.0, 1.0, 100.0) * pushConst.scale;
      break;
  }
  outputImage[pixel] = float4(saturate(color), 1.0);
}
