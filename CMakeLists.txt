cmake_minimum_required(VERSION 3.21)

# O codigo e HIP puro, mas a linguagem usada para compilar depende da GPU.
# Em NVIDIA o HIP e so uma camada de headers sobre o CUDA, entao quem compila e o nvcc,
# pela linguagem CUDA. Usar LANGUAGES HIP aqui nao funciona: o Compiler/NVIDIA-HIP.cmake
# do CMake passa "-isystem ${ROCM_ROOT}/include", que no Arch e /usr/include -- isso joga
# /usr/include para a frente da cadeia de includes e quebra o "#include_next <math.h>"
# do <cmath> que o nvcc puxa via cuda_runtime.h.
if (EXISTS /dev/kfd)  # driver ROCm presente => GPU AMD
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

set_source_files_properties(main.cpp PROPERTIES LANGUAGE ${GPU_LANG})

add_executable(app main.cpp)

set_target_properties(app PROPERTIES ${GPU_LANG}_ARCHITECTURES native)
