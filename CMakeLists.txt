cmake_minimum_required(VERSION 3.21)
project(rocmfpx_engine LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH "/opt/rocm/lib")
set(CMAKE_INSTALL_RPATH "/opt/rocm/lib")

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1201")
endif()

list(APPEND CMAKE_PREFIX_PATH "/opt/rocm" "/opt/rocm/lib/cmake")

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

find_path(RCCL_INCLUDE_DIR NAMES rccl/rccl.h nccl.h PATHS /opt/rocm/include)
find_library(RCCL_LIBRARY NAMES rccl PATHS /opt/rocm/lib)

if(RCCL_INCLUDE_DIR AND RCCL_LIBRARY)
    message(STATUS "ROCmFPX Engine: RCCL enabled (${RCCL_LIBRARY})")
    set(ROCMFPX_HAS_RCCL 1)
else()
    message(STATUS "ROCmFPX Engine: RCCL not found, single-GPU mode only")
    set(ROCMFPX_HAS_RCCL 0)
endif()

add_library(rocmfpx_core STATIC
    src/gguf.cpp
    src/memory.cpp
    src/comm.cpp
    src/kernels.hip
    src/speculative.cpp
    src/engine.cpp
    src/server.cpp
)

set_source_files_properties(src/kernels.hip PROPERTIES LANGUAGE HIP)

target_include_directories(rocmfpx_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/rocm/include
    ${RCCL_INCLUDE_DIR}
)

target_compile_definitions(rocmfpx_core PUBLIC
    __HIP_PLATFORM_AMD__
    ROCMFPX_HAS_RCCL=${ROCMFPX_HAS_RCCL}
)

target_compile_options(rocmfpx_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter -march=native>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -Wno-unused-parameter>
)

target_link_libraries(rocmfpx_core PUBLIC
    hip::host
    roc::rocblas
    pthread
)

if(ROCMFPX_HAS_RCCL)
    target_link_libraries(rocmfpx_core PUBLIC ${RCCL_LIBRARY})
endif()

add_executable(rocmfpx-engine src/cli.cpp)
target_link_libraries(rocmfpx-engine PRIVATE rocmfpx_core)

add_executable(test-rocmfpx-engine src/tests.cpp)
target_link_libraries(test-rocmfpx-engine PRIVATE rocmfpx_core)
