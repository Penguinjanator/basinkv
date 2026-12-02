cmake_minimum_required(VERSION 3.21)

# -DOASISKV_USE_HIP=ON builds the same sources for AMD ROCm/HIP (ROCm >= 6.3) instead of CUDA.
option(OASISKV_USE_HIP "Build the OasisKV core and test suite with ROCm/HIP instead of CUDA" OFF)

if(OASISKV_USE_HIP)
    project(oasiskv_llamacpp LANGUAGES CXX HIP)
    set(OASISKV_GPU_LANG HIP)
else()
    project(oasiskv_llamacpp LANGUAGES CXX CUDA)
    set(OASISKV_GPU_LANG CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(OASISKV_USE_HIP)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        # CDNA3 MI300X (wave64) + RDNA3 RX 7900 XTX (wave32). Others: gfx90a (MI250X),
        # gfx1151 (Strix Halo), gfx1201 (RX 9070). Validate on BOTH wave64 and wave32 hardware.
        set(CMAKE_HIP_ARCHITECTURES gfx942 gfx1100)
    endif()
    set_source_files_properties(oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu PROPERTIES LANGUAGE HIP)
    set(OASISKV_GPU_FLAGS -O3 -Wall -Wextra)
else()
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Default to Ampere (A100/3090), Ada (4090/L4), Hopper (H100); override with
        # -DCMAKE_CUDA_ARCHITECTURES=native or 89/120 for RTX 4090 / RTX 5090.
        set(CMAKE_CUDA_ARCHITECTURES 80 86 89)
    endif()
    set(OASISKV_GPU_FLAGS -O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra)
endif()

add_library(oasiskv_ggml STATIC
    oasiskv_ggml_cuda.cu
)
target_include_directories(oasiskv_ggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(oasiskv_ggml PRIVATE
    $<$<COMPILE_LANGUAGE:${OASISKV_GPU_LANG}>:${OASISKV_GPU_FLAGS}>
)

add_executable(test_oasiskv_ggml
    test_oasiskv_ggml.cu
)
target_link_libraries(test_oasiskv_ggml PRIVATE oasiskv_ggml)
target_compile_options(test_oasiskv_ggml PRIVATE
    $<$<COMPILE_LANGUAGE:${OASISKV_GPU_LANG}>:${OASISKV_GPU_FLAGS}>
)

enable_testing()
add_test(NAME oasiskv_ggml_suite COMMAND test_oasiskv_ggml)
