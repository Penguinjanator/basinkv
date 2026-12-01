cmake_minimum_required(VERSION 3.20)
project(oasiskv_llamacpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Default to Ampere (A100/3090), Ada (4090/L4), Hopper (H100); override with
    # -DCMAKE_CUDA_ARCHITECTURES=native or 89/120 for RTX 4090 / RTX 5090.
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89)
endif()

add_library(oasiskv_ggml STATIC
    oasiskv_ggml_cuda.cu
)
target_include_directories(oasiskv_ggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(oasiskv_ggml PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

add_executable(test_oasiskv_ggml
    test_oasiskv_ggml.cu
)
target_link_libraries(test_oasiskv_ggml PRIVATE oasiskv_ggml)
target_compile_options(test_oasiskv_ggml PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

enable_testing()
add_test(NAME oasiskv_ggml_suite COMMAND test_oasiskv_ggml)
