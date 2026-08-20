cmake_minimum_required(VERSION 3.21)

project(app LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/bin)

set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)

add_executable(app main.cpp)

set_target_properties(app PROPERTIES HIP_ARCHITECTURES native)