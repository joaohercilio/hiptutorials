cmake_minimum_required(VERSION 3.21)

if (EXISTS /dev/kfd)
    set(GPU_LANG HIP)
else ()
    set(GPU_LANG CUDA)
endif ()

project(app LANGUAGES CXX ${GPU_LANG})

# Without this an unset build type means no -O at all: the device code spills
# ~8 KB/lane to scratch and runs roughly 60x slower.
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif ()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_${GPU_LANG}_STANDARD 20)
set(CMAKE_${GPU_LANG}_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/bin)

include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/include)

set_source_files_properties(main.cpp PROPERTIES LANGUAGE ${GPU_LANG})

add_executable(mrlbm main.cpp)

set_target_properties(mrlbm PROPERTIES ${GPU_LANG}_ARCHITECTURES native)

# Lets the two 1/(rho_0 + drho) divisions use the fast reciprocal instead of the
# IEEE division expansion. The flags are per-language: clang/HIP and nvcc spell
# this differently, and passing the clang form to nvcc fails the build.
# -fno-finite-math-only keeps NaNs observable, so a blow-up still shows up in
# the diagnostics.
target_compile_options(mrlbm PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-ffast-math$<SEMICOLON>-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
