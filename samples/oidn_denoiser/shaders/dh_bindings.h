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

#define B_tlas 0
#define B_colorImage 1     // accumulated noisy radiance (denoiser input)
#define B_albedoImage 2    // accumulated albedo (denoiser guide)
#define B_normalImage 3    // accumulated normal (denoiser guide)
#define B_albedoDisplay 4  // albedo for display (thumbnail)
#define B_normalDisplay 5  // normal for display (thumbnail)
#define B_cameraInfo 6
#define B_sceneDesc 7

#endif  // !BINDINGS_H
