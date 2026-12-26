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

#ifndef BINDINGS_H
#define BINDINGS_H

// Path tracer (oidn_denoiser.slang)
#define B_tlas 0
#define B_frameInfo 1
#define B_sceneDesc 2
#define B_colorImage 3   // noisy radiance, alpha: coverage
#define B_albedoImage 4  // guide: (diffuse) albedo
#define B_normalImage 5  // guide: normal, alpha: roughness
// Guides of the temporal filter
#define B_specularAlbedoImage 6
#define B_depthImage 7
#define B_motionImage 8

// Display of the guides (visualize.slang)
#define B_visualizeInput 0
#define B_visualizeOutput 1

// Comparison with the reference (quality.slang)
#define B_qualityImage 0
#define B_qualityReference 1
#define B_qualityError 2
#define B_qualityRowSums 3

#endif  // !BINDINGS_H
