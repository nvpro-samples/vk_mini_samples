# Denoising with Open Image Denoise 3.0 on Vulkan (vk_oidn)

![Denoiser sample](docs/oidn_denoiser.jpg)

## Overview

This sample shows how to denoise and upscale path traced images with [vk_oidn](https://github.com/nvpro-samples/vk_oidn).
vk_oidn runs the neural networks of [Intel Open Image Denoise](https://github.com/RenderKit/oidn) (OIDN) with
Vulkan compute shaders written in Slang. It uses the tensor cores through `VK_KHR_cooperative_matrix`
when they are available.

It has all the filters of vk_oidn, and everything a renderer must provide to use them:

| Filter | Made for | Uses | Guides | Upscaling |
|--------|----------|------|--------|-----------|
| RT (OIDN 2.x) | final images | one image | albedo and normal, both optional | no |
| Spatial (OIDN 3.0) | interaction | one image | albedo, normal | no |
| Temporal (OIDN 3.0) | real-time rendering | all previous frames | albedo, normal, roughness, specular albedo, depth, motion | up to 3x per axis |

The scene is a Cornell box with a metal cube, which can rotate and be anything from a mirror to rough, and a glass sphere. It is rendered by a small path tracer
with ray queries. The path tracer is kept simple: the focus is the denoiser, its inputs, and how it fits in a Vulkan frame.

> The filters of OIDN 3.0 are based on its pre-release version. The networks can still change.

![1 sample per pixel: noisy vs denoised](docs/noisy_vs_denoised_1spp.jpg)
*Rotating cube, 1 sample per pixel: noisy input (left) and result of the temporal filter (right)*

## Where to look

| File | Content |
|------|---------|
| [oidn_filter.hpp](oidn_filter.hpp) | **All the code that uses vk_oidn**, in four steps (search for `#OIDN`). Start here |
| [shaders/oidn_denoiser.slang](shaders/oidn_denoiser.slang) | Path tracer that writes the noisy color and all guides |
| [oidn_denoiser.cpp](oidn_denoiser.cpp) | The frame (`onRender`, `renderInputs`, `denoise`) and the user interface |
| [cornell_scene.hpp](cornell_scene.hpp) | The scene, and the transforms of the current and of the previous frame |
| [quality_compare.hpp](quality_compare.hpp) | PSNR on the GPU, comparison of all filters |

Three CMake options remove features from the C++ and the Slang code, to see what each of them needs. They are all on by default:

| CMake option | Define | What it adds |
|--------------|--------|--------------|
| `OIDN_SAMPLE_USE_TEMPORAL` | `USE_TEMPORAL` | Temporal filter with upscaling: jitter, motion, depth, roughness, specular albedo |
| `OIDN_SAMPLE_USE_ANIMATION` | `USE_ANIMATION` | Rotating cube, moving camera |
| `OIDN_SAMPLE_USE_QUALITY_TOOLS` | `USE_QUALITY_TOOLS` | Reference image, PSNR, image of the error, comparison of all filters |

With all of them off, what remains is a denoiser for still images: color, albedo and normal.

## Using vk_oidn

1. **Device creation** (`addDeviceExtensions`): `vkoidn::getRequiredDeviceExtensions()` returns the device extensions it can use,
   `VK_KHR_cooperative_matrix` and `VK_KHR_push_descriptor`. The required features are enabled by `nvvk::Context`, which
   enables all of them. Other applications can call `vkoidn::enableRequiredFeatures()`.
2. **Context** (`init`): `vkoidn::Context::create()`, once per device. It has the compute pipelines. vk_oidn
   does not link the Vulkan loader: the application gives it `vkGetInstanceProcAddr` and `vkGetDeviceProcAddr`.
3. **Denoiser** (`create`): `vkoidn::Denoiser::create()` with the filter and the sizes of the input and of the output. It records the
   upload of the network weights in a command buffer. A new denoiser is needed when the size or a setting changes.
4. **Every frame** (`denoise`): a barrier, `vkoidn::Denoiser::cmdDenoise()` with the storage image views
   (`VK_IMAGE_LAYOUT_GENERAL`), and a barrier. Everything is recorded in the command buffer of the frame: vk_oidn never
   submits work and never waits on the host. The images can also be buffers.

```mermaid
flowchart LR
    PT["Path tracer<br/>(ray query compute)"] --> C["Noisy color"]
    PT --> G["Guides"]
    C --> B1{{"Barrier"}}
    G --> B1
    B1 --> D["cmdDenoise"]
    H[("History<br/>(temporal filter)")] <--> D
    D --> B2{{"Barrier"}}
    B2 --> T["Tonemapper"] --> V["Display"]
```

## Inputs of the filters

All inputs have the size of the rendering. The color is linear and HDR.

| Input | Filters | Smallest format | Content |
|-------|---------|-----------------|---------|
| Color | all | RGBA16F | Radiance. For the RT and the spatial filter, several samples or frames can be accumulated |
| Albedo | all | RGBA8 | RT, spatial: total reflectance. **Temporal: only the diffuse reflectance**, black for a metal. Emitters: normalized emitted color |
| Normal | all | RGBA16F | World-space shading normal, in [-1, 1] |
| Roughness | temporal | - | Linear roughness, here in the alpha of the normal. It can also be a separate image |
| Specular albedo | temporal | RGBA8 | Specular reflectance for the view direction (split-sum approximation) |
| Depth | temporal | R32F | Distance to the camera plane, **or** the values of a depth buffer with its near and far planes, optionally reversed |
| Motion | temporal | RGBA16F | xy: position in the *previous* frame minus the current one, in pixels of the input (y down), without the jitter. z: previous depth minus the current one |
| Jitter | temporal | - | Center of the pixel minus the position of the sample, in pixels, in [-0.5, 0.5] |
| Reset | temporal | - | True when the frame does not continue the previous one, such as a camera cut |

### What to implement first for the temporal filter

The filter requires all images of the table. The other parts can be added one after the other. This is what each of them brings:

| Step | To implement | Without it | Try it |
|------|--------------|------------|--------|
| 1. Motion of the camera | Keep the view and projection matrices of the previous frame | The history cannot be used as soon as the camera moves | |
| 2. Jitter | Move the camera by a fraction of a pixel, differently in each frame | -1.4 dB, -2.0 dB with 3x upscaling | *Jitter* |
| 3. Reset of the history | Detect camera cuts and large changes of the light | -2.0 dB, 16 frames after the light became 100 times darker | *Light intensity*, *Reset the history* |
| 4. Motion of objects | Keep the previous transform of each object | -0.5 dB, for a single turning cube | *Motion of objects* |

There is nothing to implement for the **exposure**, which is automatic, nor for the **depth**: the filter takes the one that the renderer
already has. The change of the depth in the motion (z) is a by-product of the motion vectors: provide it, even if this scene is too
simple to show its effect. The values are the PSNR of the whole image, measured like the [results](#results) with the cube
rotating (step 3: 960x540).

### What to know when writing them

- **Formats:** the smallest ones that do not reduce the quality. But **images in which frames are accumulated need 32 bits per
  channel**, the guides too: with fewer bits, the average stops improving after some time. This sample accumulates the color, the
  albedo and the normal for the RT and the spatial filter, so these three are RGBA32F. Linear depth can be R16F, hardware depth cannot.
- **Jitter:** the temporal filter needs the *same* sample position in all pixels of a frame, and another one in each frame. The
  sample uses a Halton sequence with `8 * scale * scale` positions. The two other filters work best with a random position per sample.
- **Do not accumulate** frames for the temporal filter: it has its own history.
- **Motion of objects:** the shader keeps the transform of each instance in the previous frame (`InstanceInfo::prevTransform`). The hit
  point is transformed to its previous position, and then projected with the matrices of the previous camera.
- **Glass and mirrors:** the albedo and the normal are those of the surface seen through them, and the depth, motion, roughness and
  specular albedo those of the glass or the mirror. The motion is the one of the surface, not of the reflection: OIDN 3.0 has no input
  for the motion of reflections.
- **Exposure:** computed by vk_oidn by default. It can also be a value, or a value in a buffer that a shader has computed.
  It only scales the color for the network: the brightness of the output does not change. With the automatic exposure, the quality is the
  same for a light intensity from 0.001 to 1000. With a wrong fixed value, it is worse.
- **Sudden change of the light:** the history of the temporal filter has the previous brightness, and needs some frames to adapt, longer
  when it becomes darker. After a large change, resetting the history gives a better image, already in the first frame.

## User interface

- **Denoiser**: filter, quality and guides (RT filter), upscaling, format of the depth, exposure. *What if an input is missing?* shows
  what an application loses without jitter, or without the motion of objects.
- **Images**: click a thumbnail to display it: all inputs, the output, the reference and the error.
- **Scene**: roughness of the cube, from 0 (mirror) to 1. Intensity of the light, to test the exposure: with *Adapt the display*, the
  brightness on the screen stays the same, and only the effect on the denoiser is visible. The cube is *Static* (the filters converge), *Transient* (it turns for one second, then stops for two: how fast does the image recover?)
  or *Animated* (it always turns, the default). The camera can move, too. While something moves, the RT and the spatial filter only have the
  samples of a single frame; the temporal filter also has its history.
- **Quality and Performance**
  - *Split view*: two images side by side; hold **S** and move the mouse to move the separation. *Zoom* enlarges the center.
  - *Freeze and compare* (**C**): stops everything and renders a reference of the displayed frame, for the PSNR and the image of the error.
  - *Compare all filters*: runs the same frames with each filter, and shows the GPU times, the memory and the PSNR.
- The **Profiler** window has the GPU time of the path tracer, the denoiser and the display.

Keys over the viewport: **N** denoiser on/off, **Space** pause, **C** freeze and compare.

## Results

Measured with `--headless --compare --size 1920 1080 --compareFrames 120`, and `--animation 2` (cube always rotating) or `0` (static).
NVIDIA RTX PRO 4500 Blackwell, driver 621.14, Windows 11. The output is 1920x1080, with 1 sample per pixel and per frame. The
times are the median GPU times (of three runs with `--animation 2`), and the PSNR is the one of the last of 120 frames, with a
reference of 16384 samples per pixel.

| Filter | Input | Path tracer | Denoiser | Memory | PSNR, animated | PSNR, static |
|--------|-------|------------:|---------:|-------:|---------------:|-------------:|
| No denoiser | 1920x1080 | 0.79 ms | - | - | 20.22 dB | 30.43 dB |
| RT, fast | 1920x1080 | 0.80 ms | 3.22 ms | 256.2 MB | 37.71 dB | 46.53 dB |
| RT, high | 1920x1080 | 0.81 ms | 5.62 ms | 385.6 MB | 38.88 dB | 46.66 dB |
| Spatial | 1920x1080 | 0.80 ms | 3.36 ms | 183.8 MB | 38.79 dB | 47.34 dB |
| Temporal | 1920x1080 | 0.81 ms | 3.34 ms | 236.8 MB | 41.42 dB | 42.94 dB |
| Temporal, 1.5x | 1280x720 | 0.39 ms | 3.17 ms | 228.0 MB | 40.66 dB | 42.12 dB |
| Temporal, 2x | 960x540 | 0.24 ms | 3.13 ms | 224.9 MB | 39.53 dB | 41.07 dB |
| Temporal, 3x | 640x360 | 0.14 ms | 3.10 ms | 222.7 MB | 38.02 dB | 39.50 dB |

- **Something moves:** the temporal filter is the best one, also when it renders 2.25 times fewer pixels (1.5x) or 4 times fewer (2x).
- **Nothing moves:** the RT and the spatial filter get the average of all 120 frames, while the temporal filter always gets a single
  frame and its history. Applications can use the temporal filter during interaction, and then switch to the RT filter.
- **Upscaling** makes the rendering faster, not the denoiser: its network runs at the size of the output. This path tracer is so simple
  that this does not matter here, but it does when the rendering takes most of the frame.
- These numbers are for this scene, which is simple. Use your own images to choose a filter.

With this driver, some frames take up to ten times longer for about two seconds, once, about five seconds after the first use of a
filter: the driver seems to optimize the shaders in the background. The comparison starts to measure after that. It marks a time
with `*` when it was not steady.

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

All settings are also options of the command line (`--help`). Without a window, the displayed image is saved to `oidn_denoiser.jpg`:

```
oidn_denoiser --headless --frames 60 --filter 2 --upscaling 2 --animation 2 --view denoised
```

This compares all filters, prints the results and exits:

```
oidn_denoiser --headless --size 1920 1080 --animation 2 --compare
```
