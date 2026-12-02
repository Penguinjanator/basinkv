# Standalone Makefile for OasisKV llama.cpp CUDA / ROCm-HIP Core
# Examples:
#   make                        # Build test_oasiskv_ggml for sm_80 (A100)
#   make ARCH=sm_89             # RTX 4090 / L4
#   make ARCH=sm_120            # RTX 5090 (CUDA 12.8+)
#   make test                   # Build and run full verification + microbenchmarks
#   make hip                    # Build test_oasiskv_ggml_hip for gfx942 (MI300X, wave64)
#   make hip HIP_ARCH=gfx1100   # RX 7900 XTX (wave32); gfx90a = MI250X, gfx1151 = Strix Halo, gfx1201 = RX 9070
#   make hip-test               # Build and run the suite on an AMD GPU (validate wave64 AND wave32)
#   make host-check             # Verify pure C++17 host header without nvcc/hipcc

NVCC      ?= nvcc
HIPCC     ?= hipcc
CXX       ?= g++
ARCH      ?= sm_80
HIP_ARCH  ?= gfx942
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler="-Wall -Wextra"
HIPFLAGS  := -O3 -std=c++17 --offload-arch=$(HIP_ARCH) -x hip -Wall -Wextra
TARGET    := test_oasiskv_ggml
HIP_TARGET := test_oasiskv_ggml_hip
SOURCES   := oasiskv_ggml.h oasiskv_gpu_compat.cuh oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu

.PHONY: all test hip hip-test host-check clean

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(NVCC) $(NVCCFLAGS) oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu -o $(TARGET)

test: $(TARGET)
	./$(TARGET)

hip: $(HIP_TARGET)

$(HIP_TARGET): $(SOURCES)
	$(HIPCC) $(HIPFLAGS) oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu -o $(HIP_TARGET)

hip-test: $(HIP_TARGET)
	./$(HIP_TARGET)

# Host-only C++17 strict header check (works on machines without CUDA/nvcc)
host-check: oasiskv_ggml.h
	printf '#include "oasiskv_ggml.h"\n' | $(CXX) -std=c++17 -Wall -Wextra -Werror -pedantic -fsyntax-only -I. -x c++ -

clean:
	rm -f $(TARGET) $(HIP_TARGET) *.o
