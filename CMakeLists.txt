cmake_minimum_required(VERSION 3.21)

if (EXISTS /dev/kfd)
    set(GPU_LANG HIP)
else ()
    set(GPU_LANG CUDA)
endif ()

project(app LANGUAGES CXX ${GPU_LANG})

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
