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

// Path tracer of a Cornell box using ray queries in a compute shader.
//
// Besides the noisy radiance, it writes the two guide (auxiliary) images used by the denoiser:
//   - albedo: the reflectance of the first visible surface
//   - normal: the world-space shading normal of the first visible surface
// All three images are averaged over the accumulated frames, with the same sub-pixel jitter, so
// the guides are anti-aliased exactly like the color.

#include "dh_bindings.h"
#include "nvshaders/constants.h.slang"
#include "nvshaders/functions.h.slang"
#include "nvshaders/random.h.slang"
#include "nvshaders/ray_utils.h.slang"
#include "shaderio.h"


struct PrimMeshInfoSlang
{
  Vertex* vertexAddress;
  uint3*  indexAddress;
};

struct SceneDescriptionSlang
{
  Material*          materialAddress;
  InstanceInfo*      instInfoAddress;
  PrimMeshInfoSlang* primInfoAddress;
};

// Bindings
[[vk::push_constant]]
ConstantBuffer<PushConstant> pushConst;
[[vk::binding(B_tlas)]]
RaytracingAccelerationStructure topLevelAS;
[[vk::binding(B_colorImage)]]
RWTexture2D<float4> colorImage;
[[vk::binding(B_albedoImage)]]
RWTexture2D<float4> albedoImage;
[[vk::binding(B_normalImage)]]
RWTexture2D<float4> normalImage;
[[vk::binding(B_albedoDisplay)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> albedoDisplay;
[[vk::binding(B_normalDisplay)]]
[[vk::image_format("rgba8")]]
RWTexture2D<float4> normalDisplay;
[[vk::binding(B_cameraInfo)]]
ConstantBuffer<CameraInfo> cameraInfo;
[[vk::binding(B_sceneDesc)]]
ConstantBuffer<SceneDescriptionSlang> sceneDesc;


//-----------------------------------------------------------------------
// Closest hit information
struct HitPayload
{
  float  hitT;
  int    instanceIndex;
  float3 pos;
  float3 nrm;        // shading normal, facing the ray origin
  float3 geonrm;     // geometric normal, facing the ray origin
  bool   frontFace;  // true when the ray hits the outside of the surface
};

//-----------------------------------------------------------------------
// Fills the hit position and normals in world space
void getHitState(inout HitPayload payload,
                 float2           barycentricCoords,
                 float4x3         worldToObject,
                 float4x3         objectToWorld,
                 int              meshID,
                 int              primitiveID,
                 float3           rayDirection)
{
  const float3 bary = float3(1.0 - barycentricCoords.x - barycentricCoords.y, barycentricCoords.x, barycentricCoords.y);

  PrimMeshInfoSlang primInfo = sceneDesc.primInfoAddress[meshID];
  uint3             tri      = primInfo.indexAddress[primitiveID];
  Vertex            v0       = primInfo.vertexAddress[tri.x];
  Vertex            v1       = primInfo.vertexAddress[tri.y];
  Vertex            v2       = primInfo.vertexAddress[tri.z];

  const float3 position = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
  payload.pos           = mul(float4(position, 1.0), objectToWorld);

  const float3 normal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;
  const float3 geonrm = cross(v1.position - v0.position, v2.position - v0.position);
  payload.nrm         = normalize(mul(worldToObject, normal).xyz);
  payload.geonrm      = normalize(mul(worldToObject, geonrm).xyz);

  // The walls are seen from both sides, and the glass from the inside: make the normals face the ray origin
  payload.frontFace = dot(payload.geonrm, rayDirection) < 0;
  if(!payload.frontFace)
    payload.geonrm = -payload.geonrm;
  if(dot(payload.geonrm, payload.nrm) < 0)
    payload.nrm = -payload.nrm;
}

//-----------------------------------------------------------------------
// Closest hit of a ray
void traceRay(RayDesc ray, inout HitPayload payload)
{
  RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
  q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);
  while(q.Proceed())
  {
  }

  if(q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
  {
    payload.hitT          = q.CommittedRayT();
    payload.instanceIndex = q.CommittedInstanceIndex();
    getHitState(payload, q.CommittedTriangleBarycentrics(), q.CommittedWorldToObject4x3(), q.CommittedObjectToWorld4x3(),
                q.CommittedInstanceID(), q.CommittedPrimitiveIndex(), ray.Direction);
  }
  else
  {
    payload.hitT = INFINITE;
  }
}

//-----------------------------------------------------------------------
// Returns true if anything is hit along the ray
bool traceShadow(RayDesc ray)
{
  RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
  q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);
  while(q.Proceed())
  {
  }
  return q.CommittedStatus() != COMMITTED_NOTHING;
}

//-----------------------------------------------------------------------
// Cosine-weighted direction in the hemisphere around n
float3 sampleCosineHemisphere(float3 n, float2 xi)
{
  float3 t, b;
  orthonormalBasis(n, t, b);
  const float r   = sqrt(xi.x);
  const float phi = M_TWO_PI * xi.y;
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - xi.x)));
}

//-----------------------------------------------------------------------
// Fresnel reflectance of a smooth dielectric, for unpolarized light.
// eta is the ratio of the indices of refraction (incident / transmitted).
float fresnelDielectric(float cosI, float eta)
{
  const float sin2T = eta * eta * (1.0 - cosI * cosI);
  if(sin2T >= 1.0)
    return 1.0;  // total internal reflection
  const float cosT = sqrt(1.0 - sin2T);
  const float rs   = (eta * cosI - cosT) / (eta * cosI + cosT);
  const float rp   = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

//-----------------------------------------------------------------------
// One path: direct lighting of the area light at each bounce (next event estimation) and
// cosine-weighted diffuse bounces. Glass reflects or refracts, chosen with the Fresnel reflectance.
// Also returns the guides of the first visible non-glass surface.
float3 pathTrace(RayDesc ray, inout uint seed, out float3 albedo, out float3 normal)
{
  const Light  light       = pushConst.light;
  const float3 lightCross  = cross(light.edgeU, light.edgeV);
  const float  lightArea   = length(lightCross);
  const float3 lightNormal = lightCross / lightArea;

  float3 radiance     = float3(0.0);
  float3 throughput   = float3(1.0);
  bool   lastSpecular = true;   // camera ray or glass bounce: the light was not sampled explicitly
  bool   guidesDone   = false;
  albedo              = float3(0.0);  // background (nothing hit): black guides
  normal              = float3(0.0);

  HitPayload payload;
  for(int depth = 0; depth < pushConst.maxDepth; depth++)
  {
    traceRay(ray, payload);
    if(payload.hitT == INFINITE)
      break;  // black background

    const InstanceInfo instInfo = sceneDesc.instInfoAddress[payload.instanceIndex];
    const Material     mat      = sceneDesc.materialAddress[instInfo.materialID];
    const bool         emissive = any(mat.emission > 0.0);

    const bool         glass    = mat.ior > 0.0;

    // Guides: albedo and normal of the first hit. For a light source, the albedo guide is the
    // normalized emitted color. Glass is a perfect specular surface: as recommended by Open Image
    // Denoise, the guides are taken at the next hit seen through it (reflected or refracted), so
    // the denoiser keeps what is visible in the sphere sharp.
    if(!guidesDone && !glass)
    {
      const float3 hitAlbedo =
          emissive ? saturate(mat.emission / max(mat.emission.x, max(mat.emission.y, mat.emission.z))) : mat.albedo;
      albedo     = throughput * hitAlbedo;  // tinted by the glass, if seen through it
      normal     = payload.nrm;
      guidesDone = true;
    }

    if(emissive)
    {
      // The light is sampled explicitly at each diffuse bounce, so it only adds when seen directly
      // or through glass
      if(lastSpecular && dot(ray.Direction, lightNormal) < 0.0)
        radiance += throughput * light.emission;  // scaled by the light intensity
      break;
    }

    if(glass)
    {
      // Smooth dielectric: reflect or refract, chosen with the Fresnel reflectance (its own pdf)
      const float  eta  = payload.frontFace ? 1.0 / mat.ior : mat.ior;
      const float  cosI = dot(-ray.Direction, payload.nrm);
      const float  F    = fresnelDielectric(cosI, eta);
      const bool   refl = rand(seed) < F;
      const float3 dir  = refl ? reflect(ray.Direction, payload.nrm) : refract(ray.Direction, payload.nrm, eta);

      // Continue on the side of the new direction
      const bool sameSide = dot(dir, payload.geonrm) > 0.0;
      ray.Origin          = offsetRay(payload.pos, sameSide ? payload.geonrm : -payload.geonrm);
      ray.Direction       = normalize(dir);
      ray.TMin            = 0.0;
      ray.TMax            = INFINITE;
      if(!refl)
        throughput *= mat.albedo;
      lastSpecular = true;
      continue;
    }

    const float3 origin = offsetRay(payload.pos, payload.geonrm);

    // Direct lighting from a random point of the area light
    {
      const float3 lightPos = light.corner + rand(seed) * light.edgeU + rand(seed) * light.edgeV;
      float3       L        = lightPos - payload.pos;
      const float  dist2    = dot(L, L);
      const float  dist     = sqrt(dist2);
      L /= dist;
      const float cosSurface = dot(payload.nrm, L);
      const float cosLight   = -dot(lightNormal, L);
      if(cosSurface > 0.0 && cosLight > 0.0 && dot(payload.geonrm, L) > 0.0)
      {
        RayDesc shadowRay;
        shadowRay.Origin    = origin;
        shadowRay.Direction = L;
        shadowRay.TMin      = 0.0;
        shadowRay.TMax      = dist * 0.999;  // stop before the light quad itself
        if(!traceShadow(shadowRay))
        {
          // Lambert BRDF (albedo / pi) * emission * geometry term / pdf (1 / area)
          radiance += throughput * mat.albedo * M_1_OVER_PI * light.emission * (cosSurface * cosLight * lightArea / dist2);
        }
      }
    }

    // Diffuse bounce: with cosine sampling, BRDF * cos / pdf = albedo
    ray.Origin    = origin;
    ray.Direction = sampleCosineHemisphere(payload.nrm, float2(rand(seed), rand(seed)));
    ray.TMin      = 0.0;
    ray.TMax      = INFINITE;
    if(dot(ray.Direction, payload.geonrm) <= 0.0)
      break;
    throughput *= mat.albedo;
    lastSpecular = false;

    // Russian roulette
    if(depth >= 2)
    {
      const float pContinue = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
      if(rand(seed) >= pContinue)
        break;
      throughput /= pContinue;
    }
  }

  return radiance;
}

//-----------------------------------------------------------------------
// One sample of a pixel
float3 samplePixel(inout uint seed, float2 pixel, float2 imageSize, out float3 albedo, out float3 normal)
{
  // Sub-pixel jitter for anti-aliasing (pixel center for the first frame)
  const float2 jitter     = pushConst.frame == 0 ? float2(0.5) : float2(rand(seed), rand(seed));
  const float2 clipCoords = (pixel + jitter) / imageSize * 2.0 - 1.0;
  float4       viewCoords = mul(float4(clipCoords, -1.0, 1.0), cameraInfo.projInv);
  viewCoords /= viewCoords.w;

  RayDesc ray;
  ray.Origin    = cameraInfo.viewInv[3].xyz;
  ray.Direction = normalize(mul(viewCoords, cameraInfo.viewInv).xyz - ray.Origin);
  ray.TMin      = 0.0;
  ray.TMax      = INFINITE;

  float3 radiance = pathTrace(ray, seed, albedo, normal);

  // Clamp fireflies
  const float lum = dot(radiance, float3(0.212671, 0.715160, 0.072169));
  if(lum > pushConst.fireflyClamp)
    radiance *= pushConst.fireflyClamp / lum;

  return radiance;
}

//-----------------------------------------------------------------------
[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void main(uint3 threadIdx: SV_DispatchThreadID)
{
  uint2 imageSize;
  colorImage.GetDimensions(imageSize.x, imageSize.y);
  const int2 pixel = int2(threadIdx.xy);
  if(any(pixel >= int2(imageSize)))
    return;

  uint seed = xxhash32(uint3(uint2(pixel), pushConst.frame));

  float3 color  = float3(0.0);
  float3 albedo = float3(0.0);
  float3 normal = float3(0.0);
  for(int s = 0; s < pushConst.samplesPerPixel; s++)
  {
    float3 a, n;
    color += samplePixel(seed, float2(pixel), float2(imageSize), a, n);
    albedo += a;
    normal += n;
  }
  color /= pushConst.samplesPerPixel;
  albedo /= pushConst.samplesPerPixel;
  normal /= pushConst.samplesPerPixel;

  // Progressive accumulation (running average) of the three images
  if(pushConst.frame > 0)
  {
    const float w = 1.0 / float(pushConst.frame + 1);
    color         = lerp(colorImage[pixel].xyz, color, w);
    albedo        = lerp(albedoImage[pixel].xyz, albedo, w);
    normal        = lerp(normalImage[pixel].xyz, normal, w);
  }
  colorImage[pixel]  = float4(color, 1.0);
  albedoImage[pixel] = float4(albedo, 1.0);
  normalImage[pixel] = float4(normal, 1.0);

  // Displayable versions of the guides (thumbnails and viewport)
  albedoDisplay[pixel] = float4(pow(albedo, float3(1.0 / 2.2)), 1.0);
  normalDisplay[pixel] = float4(normal * 0.5 + 0.5, 1.0);
}
