# Denoising with Open Image Denoise on Vulkan (vk_oidn)

![Denoiser sample](docs/oidn_denoiser.jpg)

## Overview

This sample shows how to denoise a path traced image with [vk_oidn](https://github.com/nvpro-samples/vk_oidn).
vk_oidn runs the neural networks of [Intel Open Image Denoise](https://github.com/RenderKit/oidn) with
Vulkan compute shaders written in Slang. It uses the tensor cores through `VK_KHR_cooperative_matrix`
when they are available.

The scene is a Cornell box with a glass sphere, rendered by a small path tracer using ray queries. The ray tracing is kept
simple: the focus is the denoiser, its inputs, and how it fits in a Vulkan frame.

![1 sample per pixel: noisy vs denoised](docs/noisy_vs_denoised_1spp.jpg)
*1 sample per pixel: noisy input (left) and denoised result (right)*

## The three input images

The denoiser takes the noisy color and two optional **guide** (auxiliary) images. The path tracer
writes all three at every frame and averages them over the accumulated frames. Because the guides
use the same sub-pixel jitter as the color, their edges are anti-aliased the same way.

| Image  | Content | Why it helps |
|--------|---------|--------------|
| Color  | HDR radiance (noisy) | The image to denoise |
| Albedo | Reflectance of the first visible surface. For the light, it is the normalized emitted color. Through the glass, it is the surface seen in reflection or refraction | Keeps textures and color edges; lets the network separate lighting from material |
| Normal | World-space shading normal of the first visible surface (through the glass, like the albedo) | Keeps geometric edges and creases sharp |

Use the **Guides** setting to compare the results with only the color, color and albedo, or all three.

## Frame pipeline

Everything is recorded in the frame's command buffer. vk_oidn never submits work or waits on the host.

```mermaid
flowchart LR
    PT["Path tracer<br/>(ray query compute)"] --> C["Color<br/>RGBA32F"]
    PT --> A["Albedo<br/>RGBA32F"]
    PT --> N["Normal<br/>RGBA32F"]
    C --> B1{{"Barrier<br/>compute write → read"}}
    A --> B1
    N --> B1
    B1 --> D["vkoidn::Denoiser::cmdDenoise"]
    D --> O["Denoised<br/>RGBA32F"]
    O --> B2{{"Barrier<br/>compute write → read"}}
    B2 --> T["Tonemapper"] --> V["Viewport and thumbnails"]
```

## Using vk_oidn (search for `#OIDN` in the code)

1. **Device creation**: `vkoidn::getRequiredDeviceExtensions()` returns the device extensions it can use,
   such as `VK_KHR_cooperative_matrix` and `VK_KHR_push_descriptor`. The sample adds them in the
   `postSelectPhysicalDeviceCallback` of `nvvk::ContextInitInfo`. The required core features
   (`shaderFloat16`, `storageBuffer16BitAccess`, `bufferDeviceAddress`, `vulkanMemoryModel`,
   `subgroupSizeControl`, `maintenance4`, ...) are enabled by `nvvk::Context` (`enableAllFeatures`).
   Other applications can call `vkoidn::enableRequiredFeatures()` instead.
2. **Context**: `vkoidn::Context::create()` is called once for the device. It creates the compute
   pipelines. vk_oidn does not link the Vulkan loader: the application gives it `vkGetInstanceProcAddr`
   and `vkGetDeviceProcAddr`.
3. **Denoiser**: `vkoidn::Denoiser::create()` takes the resolution, the guides and the quality, and
   records the upload of the network weights into a command buffer. The sample recreates it in
   `onResize()` and when a denoiser setting changes. Large images are processed in tiles automatically.
4. **Every frame**: add a barrier so the inputs are visible to compute shader reads, call
   `cmdDenoise()` with the storage image views (`VK_IMAGE_LAYOUT_GENERAL`), then add a barrier before
   using the output. Inputs can also be buffers given by device address.

```cpp
vkoidn::DenoiseInputs inputs;
inputs.colorView  = {colorView, VK_FORMAT_R32G32B32A32_SFLOAT};
inputs.albedoView = {albedoView, VK_FORMAT_R32G32B32A32_SFLOAT};
inputs.normalView = {normalView, VK_FORMAT_R32G32B32A32_SFLOAT};
inputs.outputView = {denoisedView, VK_FORMAT_R32G32B32A32_SFLOAT};
denoiser->cmdDenoise(cmd, inputs);  // HDR exposure is computed on the GPU
```

## User interface

- **Enable** (or the **D** key over the viewport): turns the denoiser on and off. When it is off,
  the viewport shows the noisy image.
- **Quality**: *Fast*, *Balanced* or *High* network. *Fast* is almost twice as fast as *High*.
- **Guides**: which guide images the denoiser uses. Unused guides are dimmed in the thumbnails.
- **Thumbnails**: noisy color, albedo, normal and denoised result. Click one to show it in the viewport.
- **Path Tracer**: number of accumulated frames, samples per frame, path depth and light intensity.
  A small number of frames shows how much the denoiser recovers from very noisy inputs.
- The **Profiler** window shows the GPU time of the path tracer, the denoiser and the tonemapper.

## Building

CMake downloads vk_oidn (version set by `VK_OIDN_VERSION` in [CMakeLists.txt](CMakeLists.txt)) in
one of two ways, both providing the `vk_oidn::vk_oidn` target:

| Option | What is downloaded | Requirements |
|--------|--------------------|--------------|
| default | the prebuilt SDK package of the [release](https://github.com/nvpro-samples/vk_oidn/releases) for the platform: header and static libraries with the compiled kernels and weights (checked with its SHA-256) | none |
| `-DVK_OIDN_FROM_SOURCE=ON` | the vk_oidn sources at the release tag, built with the sample: the library, the Slang kernels and the weight packing can be read, modified and debugged | Python 3 and `slangc` (Vulkan SDK) |

With `VK_OIDN_FROM_SOURCE=ON`, a local checkout can be used instead of the download:

```
cmake -DVK_OIDN_FROM_SOURCE=ON -DFETCHCONTENT_SOURCE_DIR_VK_OIDN=<path to vk_oidn> ...
```

## Command line

```
oidn_denoiser --headless --frames 1 --maxFrames 1 --view 3   # saves oidn_denoiser.jpg
```

`--view`: 0 noisy, 1 albedo, 2 normal, 3 denoised. `--denoise 0` disables the denoiser.
