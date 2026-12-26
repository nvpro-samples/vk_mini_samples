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

// Compares a displayed (tone mapped) image with the reference: writes an image of the error, and the sum of the
// squared errors of each row, in units of the 8-bit colors. The application adds the rows to get the PSNR.

#include "dh_bindings.h"
#include "shaderio.h"

[[vk::push_constant]]
ConstantBuffer<QualityPush> pushConst;
[[vk::binding(B_qualityImage)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> image;
[[vk::binding(B_qualityReference)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> reference;
[[vk::binding(B_qualityError)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> errorImage;
[[vk::binding(B_qualityRowSums)]]
RWStructuredBuffer<uint> rowSums;  // must be cleared before. A row of 20,000 pixels cannot overflow.

[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void main(uint3 threadIdx: SV_DispatchThreadID)
{
  uint2 imageSize;
  image.GetDimensions(imageSize.x, imageSize.y);
  const uint2 pixel = threadIdx.xy;
  if(any(pixel >= imageSize))
    return;

  const float3 difference = abs(image[pixel].xyz - reference[pixel].xyz);
  const uint3  codes      = uint3(round(difference * 255.0));
  InterlockedAdd(rowSums[pixel.y], dot(codes, codes));

  // Black, red, yellow, white
  const float error = max(difference.x, max(difference.y, difference.z)) * pushConst.errorScale * 3.0;
  errorImage[pixel] = float4(saturate(float3(error, error - 1.0, error - 2.0)), 1.0);
}
