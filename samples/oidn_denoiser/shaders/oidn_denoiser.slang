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
// Besides the noisy radiance, it writes the guide (auxiliary) images used by the denoiser.
//
// For all filters, of the first visible surface:
//   - albedo: its reflectance (without the specular part, for the temporal filter)
//   - normal: its world-space shading normal
//
// For the temporal filter (USE_TEMPORAL), which must know where each surface was in the previous frame:
//   - specular albedo: the reflectance of its specular part
//   - roughness, in the alpha of the normal
//   - depth: distance to the camera plane, or the value of a depth buffer
//   - motion: position in the previous frame minus position in this frame, in pixels (xy) and depth (z)
//
// Two ways to use the samples of successive frames:
//   - RT and spatial filters: the images are averaged while nothing moves, and each sample has its own random
//     position in the pixel. The guides are anti-aliased exactly like the color.
//   - temporal filter: it accumulates the frames itself. Each frame has one sample position for all pixels
//     (the jitter), which the denoiser must know.

#include "dh_bindings.h"
#include "nvshaders/bsdf_functions.h.slang"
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
[[vk::binding(B_tlas)]]
RaytracingAccelerationStructure topLevelAS;
[[vk::binding(B_frameInfo)]]
ConstantBuffer<FrameInfo> frameInfo;
[[vk::binding(B_sceneDesc)]]
ConstantBuffer<SceneDescriptionSlang> sceneDesc;
[[vk::binding(B_colorImage)]]
RWTexture2D<float4> colorImage;
[[vk::binding(B_albedoImage)]]
RWTexture2D<float4> albedoImage;
[[vk::binding(B_normalImage)]]
RWTexture2D<float4> normalImage;
#if USE_TEMPORAL
[[vk::binding(B_specularAlbedoImage)]]
RWTexture2D<float4> specularAlbedoImage;
[[vk::binding(B_depthImage)]]
RWTexture2D<float> depthImage;
[[vk::binding(B_motionImage)]]
RWTexture2D<float4> motionImage;
#endif

bool hasFlag(int flag)
{
  return (frameInfo.flags & flag) != 0;
}

//-----------------------------------------------------------------------
// Guides of a sample
struct Guides
{
  float3 albedo;
  float3 normal;
  float  roughness;
  float  coverage;  // 0 where nothing is hit
#if USE_TEMPORAL
  float3 specularAlbedo;
  float  depth;    // distance to the camera plane, 0 where nothing is hit
  float3 motion;
#endif
};

//-----------------------------------------------------------------------
// Closest hit information
struct HitPayload
{
  float  hitT;
  int    instanceIndex;
  float3 pos;
  float3 objectPos;  // in the space of the instance, to find it in the previous frame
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
  payload.objectPos     = position;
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

#if USE_TEMPORAL
//-----------------------------------------------------------------------
// #OIDN: specular albedo, the fraction of the light reflected by the GGX lobe. Approximation of the integral of
// the BRDF by Brian Karis, "Physically Based Shading on Mobile".
float3 specularReflectance(float3 f0, float roughness, float NdotV)
{
  const float4 r    = roughness * float4(-1.0, -0.0275, -0.572, 0.022) + float4(1.0, 0.0425, 1.04, -0.04);
  const float  a004 = min(r.x * r.x, exp2(-9.28 * saturate(NdotV))) * r.x + r.y;
  const float2 ab   = float2(-1.04, 1.04) * a004 + r.zw;
  return saturate(f0 * ab.x + ab.y);
}

//-----------------------------------------------------------------------
// #OIDN: motion vector of a surface, in pixels (xy, y down) and distance to the camera plane (z):
// where it was in the previous frame minus where it is now, both without the jitter.
// w = 1 for a position, 0 for a direction (background).
float3 motionVector(float4 position, float4 prevPosition, float2 imageSize)
{
  const float4 clip     = mul(position, frameInfo.viewProj);
  const float4 prevClip = mul(prevPosition, frameInfo.prevViewProj);
  const float2 pixels   = (prevClip.xy / prevClip.w - clip.xy / clip.w) * 0.5 * imageSize;
  // The w of a perspective projection is the distance to the camera plane
  return float3(pixels, position.w == 0.0 ? 0.0 : prevClip.w - clip.w);
}

//-----------------------------------------------------------------------
// #OIDN: value that a rasterizer would write in the depth buffer
float hardwareDepth(float linearDepth)
{
  const float n = frameInfo.clipPlanes.x;
  const float f = frameInfo.clipPlanes.y;
  const float d = linearDepth <= 0.0 ? 1.0 : saturate(f * (linearDepth - n) / (linearDepth * (f - n)));
  return hasFlag(FLAG_REVERSED_DEPTH) ? 1.0 - d : d;
}
#endif

//-----------------------------------------------------------------------
// One path: at each bounce, direct lighting from the area light and a bounce in a direction of the BSDF, combined
// with multiple importance sampling. Glass reflects or refracts, chosen with the Fresnel reflectance.
float3 pathTrace(RayDesc ray, inout uint seed, float2 imageSize, out Guides guides)
{
  const Light  light       = frameInfo.light;
  const float3 lightCross  = cross(light.edgeU, light.edgeV);
  const float  lightArea   = length(lightCross);
  const float3 lightNormal = lightCross / lightArea;

  float3 radiance   = float3(0.0);
  float3 throughput = float3(1.0);
  float  bsdfPdf    = 0.0;  // of the direction of the ray; 0: camera ray or glass bounce
  bool   guidesDone = false;
  guides            = {};  // background (nothing hit): black guides
#if USE_TEMPORAL
  guides.motion = motionVector(float4(ray.Direction, 0.0), float4(ray.Direction, 0.0), imageSize);
#endif

  HitPayload payload;
  for(int depth = 0; depth < frameInfo.maxDepth; depth++)
  {
    traceRay(ray, payload);
    if(payload.hitT == INFINITE)
      break;  // black background

    const InstanceInfo instInfo = sceneDesc.instInfoAddress[payload.instanceIndex];
    const Material     mat      = sceneDesc.materialAddress[instInfo.materialID];
    const bool         emissive = any(mat.emission > 0.0);
    const bool         glass    = mat.ior > 0.0;
    const bool         mirror   = mat.metallic == 1.0 && mat.roughness < MIRROR_ROUGHNESS;
    const float3       toViewer = -ray.Direction;
    PbrMaterial        pbr = defaultPbrMaterial(mat.albedo, mat.metallic, mat.roughness, payload.nrm, payload.geonrm);

    // Guides of the first surface, also if it is glass
    if(depth == 0)
    {
      guides.coverage  = 1.0;
      guides.roughness = glass ? 0.0 : mat.roughness;
#if USE_TEMPORAL
      const float4 position     = float4(payload.pos, 1.0);
      const float4 prevPosition = float4(mul(float4(payload.objectPos, 1.0), instInfo.prevTransform).xyz, 1.0);
      guides.motion = motionVector(position, hasFlag(FLAG_NO_OBJECT_MOTION) ? position : prevPosition, imageSize);
      guides.depth  = mul(position, frameInfo.viewProj).w;
      if(glass)
        guides.specularAlbedo = float3(fresnelDielectric(dot(toViewer, payload.nrm), 1.0 / mat.ior));
      else if(!emissive)
      {
        const float3 f0       = lerp(float3(0.04), mat.albedo, mat.metallic);
        guides.specularAlbedo = specularReflectance(f0, mat.roughness, dot(toViewer, payload.nrm));
      }
#endif
    }

    // Albedo and normal of the first hit. For a light source, the albedo guide is the normalized
    // emitted color. Glass and mirrors are perfect specular surfaces: as recommended by Open Image
    // Denoise, these guides are taken at the next hit seen through them (reflected or refracted), so
    // the denoiser keeps what is visible in them sharp.
    if(!guidesDone && !glass && !mirror)
    {
      float3 hitAlbedo = emissive ? mat.emission / max3(mat.emission) : mat.albedo;
      if(hasFlag(FLAG_TEMPORAL))
        hitAlbedo *= 1.0 - mat.metallic;  // the rest is in the specular albedo
      guides.albedo = throughput * hitAlbedo;  // tinted by the glass or the mirror it is seen through
      guides.normal = payload.nrm;
      guidesDone    = true;
    }

    if(emissive)
    {
      const float cosLight = -dot(ray.Direction, lightNormal);
      if(cosLight > 0.0)
      {
        // Probability of the same direction with the sampling of the light
        const float lightPdf = payload.hitT * payload.hitT / (cosLight * lightArea);
        radiance += throughput * light.emission * (bsdfPdf > 0.0 ? powerHeuristic(bsdfPdf, lightPdf) : 1.0);
      }
      break;
    }

    if(glass)
    {
      // Smooth dielectric: reflect or refract, chosen with the Fresnel reflectance (its own pdf)
      const float  eta  = payload.frontFace ? 1.0 / mat.ior : mat.ior;
      const float  F    = fresnelDielectric(dot(toViewer, payload.nrm), eta);
      const bool   refl = rand(seed) < F;
      const float3 dir  = refl ? reflect(ray.Direction, payload.nrm) : refract(ray.Direction, payload.nrm, eta);

      // Continue on the side of the new direction
      const bool sameSide = dot(dir, payload.geonrm) > 0.0;
      ray.Origin          = offsetRay(payload.pos, sameSide ? payload.geonrm : -payload.geonrm);
      ray.Direction       = normalize(dir);
      if(!refl)
        throughput *= mat.albedo;
      bsdfPdf = 0.0;
      continue;
    }

    ray.Origin = offsetRay(payload.pos, payload.geonrm);

    if(mirror)
    {
      // Perfect reflection, with the Fresnel reflectance of a metal (Schlick)
      ray.Direction = reflect(ray.Direction, payload.nrm);
      throughput *= lerp(mat.albedo, float3(1.0), pow(1.0 - saturate(dot(toViewer, payload.nrm)), 5.0));
      bsdfPdf = 0.0;
      continue;
    }

    // Direct lighting from a random point of the area light
    {
      const float3 lightPos = light.corner + rand(seed) * light.edgeU + rand(seed) * light.edgeV;
      const float3 toLight  = lightPos - payload.pos;
      const float  dist2    = dot(toLight, toLight);
      const float  dist     = sqrt(dist2);
      const float3 L        = toLight / dist;
      const float  cosLight = -dot(lightNormal, L);
      if(cosLight > 0.0 && dot(payload.geonrm, L) > 0.0)
      {
        BsdfEvaluateData eval;
        eval.k1 = toViewer;
        eval.k2 = L;
        bsdfEvaluateSimple(eval, pbr);  // includes the cosine

        RayDesc shadowRay = {ray.Origin, 0.0, L, dist * 0.999};  // stops before the light itself
        if(eval.pdf > 0.0 && !traceShadow(shadowRay))
        {
          const float lightPdf  = dist2 / (cosLight * lightArea);
          const bool  lastHit   = depth + 1 >= frameInfo.maxDepth;  // the bounce, which has the rest of the weight, is not traced
          const float misWeight = lastHit ? 1.0 : powerHeuristic(lightPdf, eval.pdf);
          radiance += throughput * (eval.bsdf_diffuse + eval.bsdf_glossy) * light.emission * misWeight / lightPdf;
        }
      }
    }

    // Bounce
    BsdfSampleData bounce;
    bounce.k1 = toViewer;
    bounce.xi = float3(rand(seed), rand(seed), rand(seed));
    bsdfSampleSimple(bounce, pbr);
    if(bounce.event_type == BSDF_EVENT_ABSORB || dot(bounce.k2, payload.geonrm) <= 0.0)
      break;
    ray.Direction = bounce.k2;
    throughput *= bounce.bsdf_over_pdf;
    bsdfPdf = bounce.pdf;

    // Russian roulette
    if(depth >= 2)
    {
      const float pContinue = min(max3(throughput), 0.95);
      if(rand(seed) >= pContinue)
        break;
      throughput /= pContinue;
    }
  }

  return radiance;
}

//-----------------------------------------------------------------------
// One sample of a pixel
float3 samplePixel(inout uint seed, float2 pixel, float2 imageSize, out Guides guides)
{
  // #OIDN: position of the sample in the pixel. The temporal filter needs the same one for all pixels.
  const float2 subpixel   = hasFlag(FLAG_TEMPORAL) ? 0.5 - frameInfo.jitter : float2(rand(seed), rand(seed));
  const float2 clipCoords = (pixel + subpixel) / imageSize * 2.0 - 1.0;
  float4       viewCoords = mul(float4(clipCoords, -1.0, 1.0), frameInfo.projInv);
  viewCoords /= viewCoords.w;

  RayDesc ray;
  ray.Origin    = frameInfo.viewInv[3].xyz;
  ray.Direction = normalize(mul(viewCoords, frameInfo.viewInv).xyz - ray.Origin);
  ray.TMin      = 0.0;
  ray.TMax      = INFINITE;

  float3 radiance = pathTrace(ray, seed, imageSize, guides);

  // Clamp fireflies
  const float lum = luminance(radiance);
  if(lum > frameInfo.fireflyClamp)
    radiance *= frameInfo.fireflyClamp / lum;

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

  uint seed = xxhash32(uint3(uint2(pixel), frameInfo.seed));

  float4 color  = float4(0.0);
  float4 albedo = float4(0.0);
  float4 normal = float4(0.0);
  Guides guides;
  for(int s = 0; s < frameInfo.samplesPerPixel; s++)
  {
    const float3 radiance = samplePixel(seed, float2(pixel), float2(imageSize), guides);
    color += float4(radiance, guides.coverage);
    albedo += float4(guides.albedo, 1.0);
    normal += float4(guides.normal, guides.roughness);
  }
  color /= frameInfo.samplesPerPixel;
  albedo /= frameInfo.samplesPerPixel;
  normal /= frameInfo.samplesPerPixel;

  // Progressive accumulation (running average)
  const float weight = 1.0 / float(frameInfo.accumulated + 1);
  colorImage[pixel]  = frameInfo.accumulated > 0 ? lerp(colorImage[pixel], color, weight) : color;
  if(hasFlag(FLAG_REFERENCE))
    return;  // the guides of the denoiser are not changed
  albedoImage[pixel] = frameInfo.accumulated > 0 ? lerp(albedoImage[pixel], albedo, weight) : albedo;
  normalImage[pixel] = frameInfo.accumulated > 0 ? lerp(normalImage[pixel], normal, weight) : normal;

#if USE_TEMPORAL
  // These guides are the same for all samples of the pixel, because they have the same position
  if(hasFlag(FLAG_TEMPORAL))
  {
    specularAlbedoImage[pixel] = float4(guides.specularAlbedo, 1.0);
    depthImage[pixel]          = hasFlag(FLAG_HARDWARE_DEPTH) ? hardwareDepth(guides.depth) : guides.depth;
    motionImage[pixel]         = float4(guides.motion, 0.0);
  }
#endif
}
