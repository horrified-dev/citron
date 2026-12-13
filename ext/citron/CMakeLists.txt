cmake_minimum_required(VERSION 3.18)
project(citron_native LANGUAGES C CXX)

# Honor the running Ruby's configured include paths and cache explicit overrides.
find_path(RUBY_HEADER_DIR ruby.h HINTS "${RUBY_HEADER_HINT}" NO_DEFAULT_PATH REQUIRED)
find_path(RUBY_ARCH_HEADER_DIR ruby/config.h HINTS "${RUBY_ARCH_HEADER_HINT}" NO_DEFAULT_PATH REQUIRED)

get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(llama_src "${root}/deps/llama.cpp")
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BACKEND_DL OFF)
# llama.cpp's Vulkan backend lets the image encoder run on the board
# (citron --mmproj-gpu). Citron's own inference does not use it.
option(CITRON_GPU_VISION "Build llama.cpp's Vulkan backend for the image encoder" ON)
set(GGML_VULKAN ${CITRON_GPU_VISION} CACHE BOOL "" FORCE)
add_subdirectory("${llama_src}" llama EXCLUDE_FROM_ALL)
# The image encoder of llama.cpp, for citron --mmproj.
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
add_subdirectory("${llama_src}/tools/mtmd" mtmd EXCLUDE_FROM_ALL)
find_package(Vulkan REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)

add_library(citron_native MODULE bindings.c compute.c weights.c vocab.c vision.cpp
    "${root}/src/compute.c" "${root}/src/compact.c" "${root}/src/weights.c")
set_target_properties(citron_native PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(citron_native PRIVATE "${root}/src" "${llama_src}/ggml/src" "${llama_src}/tools/mtmd"
    "${RUBY_HEADER_DIR}" "${RUBY_ARCH_HEADER_DIR}")
target_link_libraries(citron_native PRIVATE mtmd llama ggml Vulkan::Vulkan OpenMP::OpenMP_C)
set_target_properties(citron_native PROPERTIES PREFIX "" SUFFIX ".${RUBY_DLEXT}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(citron_native PRIVATE "LINKER:--exclude-libs,ALL")
endif()
