# Get the name of the current directory
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
project(${PROJECT_NAME})
message(STATUS "Processing: ${PROJECT_NAME}")

#------------------------------------------------------------------------------------------------------------------------------
# vk_oidn: Open Image Denoise on Vulkan (https://github.com/nvpro-samples/vk_oidn)
# Two ways to get the same release:
#   - Prebuilt SDK package (default): header and static libraries with the compiled Slang kernels
#     and network weights. Nothing of vk_oidn is built.
#   - Sources (-DVK_OIDN_FROM_SOURCE=ON): the library and its Slang kernels are built with the sample,
#     to read, modify or debug them. Requires Python 3 and slangc (Vulkan SDK). A local checkout can
#     be used with -DFETCHCONTENT_SOURCE_DIR_VK_OIDN=<path to vk_oidn>.
# Both provide the vk_oidn::vk_oidn target.
set(VK_OIDN_VERSION 0.2.0)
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
    set(VK_OIDN_PACKAGE_SHA256 5077a0fce672f0e4933b5bf2241a4e31192401c996a9a803f3b012a75836f0c7)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(VK_OIDN_PACKAGE vk_oidn-${VK_OIDN_VERSION}-linux-x64.tar.gz)
    set(VK_OIDN_PACKAGE_SHA256 e16453a334b904a1483910d51769d7ae4d9de6066148ce606f7aa858327e7c44)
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

compile_slang(
    "${SHADER_SLANG_FILES}"
    "${SHADER_OUTPUT_DIR}"
    HEADERS_VAR GENERATED_SHADER_SLANG_HEADERS
    CAPABILITIES ${SHADER_CAPABILITIES}
    EXTRA_FLAGS "-I${NVSHADERS_DIR};-I${COMMON_DIR}"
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
