# Get the name of the current directory
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
project(${PROJECT_NAME})
message(STATUS "Processing: ${PROJECT_NAME}")

#------------------------------------------------------------------------------------------------------------------------------
# Features of the sample. Each one is a define with the same name (0 or 1) in the C++ and Slang code: disable them to see the
# minimum that an application needs.
set(OIDN_SAMPLE_FEATURES USE_TEMPORAL USE_ANIMATION USE_QUALITY_TOOLS)
option(OIDN_SAMPLE_USE_TEMPORAL "oidn_denoiser: temporal filter with upscaling (jitter, motion, depth, roughness, specular albedo)" ON)
option(OIDN_SAMPLE_USE_ANIMATION "oidn_denoiser: rotating cube and moving camera" ON)
option(OIDN_SAMPLE_USE_QUALITY_TOOLS "oidn_denoiser: reference image, PSNR, comparison of all filters" ON)
set(OIDN_SAMPLE_DEFINITIONS)
foreach(feature ${OIDN_SAMPLE_FEATURES})
  if(OIDN_SAMPLE_${feature})
    list(APPEND OIDN_SAMPLE_DEFINITIONS "${feature}=1")
  else()
    list(APPEND OIDN_SAMPLE_DEFINITIONS "${feature}=0")
  endif()
endforeach()
message(STATUS "Features: ${OIDN_SAMPLE_DEFINITIONS}")

#------------------------------------------------------------------------------------------------------------------------------
# vk_oidn: Open Image Denoise on Vulkan (https://github.com/nvpro-samples/vk_oidn)
# Two ways to get the same release:
#   - Prebuilt SDK package (default): header and static libraries with the compiled Slang kernels
#     and network weights. Nothing of vk_oidn is built.
#   - Sources (-DVK_OIDN_FROM_SOURCE=ON): the library and its Slang kernels are built with the sample,
#     to read, modify or debug them. Requires Python 3 and slangc (Vulkan SDK). A local checkout can
#     be used with -DFETCHCONTENT_SOURCE_DIR_VK_OIDN=<path to vk_oidn>.
# Both provide the vk_oidn::vk_oidn target.
set(VK_OIDN_VERSION 0.3.0)
option(VK_OIDN_FROM_SOURCE "Build vk_oidn from its sources instead of using the prebuilt SDK package" OFF)
include(FetchContent)
if(VK_OIDN_FROM_SOURCE)
  FetchContent_Declare(vk_oidn
    GIT_REPOSITORY https://github.com/nvpro-samples/vk_oidn.git
    GIT_TAG        v${VK_OIDN_VERSION}
    GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(vk_oidn)
  set_property(TARGET vk_oidn PROPERTY FOLDER "ThirdParty")
  message(STATUS "vk_oidn ${VK_OIDN_VERSION}: built from the sources in ${vk_oidn_SOURCE_DIR}")
else()
  # SHA-256 of the release packages (SHA256SUMS.txt of the release)
  if(WIN32)
    set(VK_OIDN_PACKAGE vk_oidn-${VK_OIDN_VERSION}-windows-x64.zip)
    set(VK_OIDN_PACKAGE_SHA256 bb8bd6a729ba4e4e2095cd392024e5daee6bde1803bdf16278bd7b6c92155202)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(VK_OIDN_PACKAGE vk_oidn-${VK_OIDN_VERSION}-linux-x64.tar.gz)
    set(VK_OIDN_PACKAGE_SHA256 59a868ba334572edd7208dc62ddd5c8375ec2cd0e2a2e4d3d166c81ce169e7e7)
  else()
    message(FATAL_ERROR "No prebuilt vk_oidn package for this platform: configure with -DVK_OIDN_FROM_SOURCE=ON")
  endif()
  FetchContent_Declare(vk_oidn_sdk
    URL      https://github.com/nvpro-samples/vk_oidn/releases/download/v${VK_OIDN_VERSION}/${VK_OIDN_PACKAGE}
    URL_HASH SHA256=${VK_OIDN_PACKAGE_SHA256}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(vk_oidn_sdk)
  find_package(vk_oidn ${VK_OIDN_VERSION} EXACT CONFIG REQUIRED PATHS ${vk_oidn_sdk_SOURCE_DIR} NO_DEFAULT_PATH)
  message(STATUS "vk_oidn ${VK_OIDN_VERSION}: prebuilt SDK package in ${vk_oidn_sdk_SOURCE_DIR}")
endif()

# Add the executable
file(GLOB EXE_SOURCES "*.cpp" "*.hpp")
source_group("Source Files" FILES ${EXE_SOURCES})
add_executable(${PROJECT_NAME} ${EXE_SOURCES})

# Link libraries and include directories
target_link_libraries(${PROJECT_NAME} PRIVATE
  nvpro2::nvapp
  nvpro2::nvgui
  nvpro2::nvslang
  nvpro2::nvshaders_host
  nvpro2::nvutils
  nvpro2::nvvk
  vk_mini_samples_common
  vk_oidn::vk_oidn
)

add_project_definitions(${PROJECT_NAME})
target_compile_definitions(${PROJECT_NAME} PRIVATE ${OIDN_SAMPLE_DEFINITIONS})

# Include directory for generated files
target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_BINARY_DIR})

#------------------------------------------------------------------------------------------------------------------------------
# Compile shaders
file(GLOB SHADER_SLANG_FILES "shaders/*.slang")
file(GLOB SHADER_H_FILES "shaders/*.h")

set(SHADER_OUTPUT_DIR "${CMAKE_CURRENT_LIST_DIR}/_autogen")

# Adding local pre-compiled version of the tonemapper
list(APPEND SHADER_SLANG_FILES ${NVSHADERS_DIR}/nvshaders/tonemapper.slang)

set(SHADER_CAPABILITIES
  spvRayQueryKHR                      # Ray query operations
  spvGroupNonUniform                  # Tonemapper uses subgroup operations
  spvGroupNonUniformArithmetic
)

set(SHADER_FLAGS "-I${NVSHADERS_DIR}" "-I${COMMON_DIR}")
foreach(definition ${OIDN_SAMPLE_DEFINITIONS})
  list(APPEND SHADER_FLAGS "-D${definition}")
endforeach()

compile_slang(
    "${SHADER_SLANG_FILES}"
    "${SHADER_OUTPUT_DIR}"
    HEADERS_VAR GENERATED_SHADER_SLANG_HEADERS
    CAPABILITIES ${SHADER_CAPABILITIES}
    EXTRA_FLAGS "${SHADER_FLAGS}"
)

# Add shader files to the project
source_group("Shaders" FILES ${SHADER_SLANG_FILES} ${SHADER_H_FILES})
source_group("Shaders/Compiled" FILES ${GENERATED_SHADER_SLANG_HEADERS})

# Add the output shader headers (target) directly to the executable
# This allows to compile the shaders when the executable is built
target_sources(${PROJECT_NAME} PRIVATE ${GENERATED_SHADER_SLANG_HEADERS} ${SHADER_H_FILES})

#------------------------------------------------------------------------------------------------------------------------------
# Installation, copy files

copy_to_runtime_and_install( ${PROJECT_NAME}
    LOCAL_DIRS "${CMAKE_CURRENT_LIST_DIR}/shaders"
    AUTO
)
