# Standalone Makefile for OasisKV llama.cpp CUDA Core
# Examples:
#   make                        # Build test_oasiskv_ggml for sm_80 (A100)
#   make ARCH=sm_89             # RTX 4090 / L4
#   make ARCH=sm_120            # RTX 5090 (CUDA 12.8+)
#   make test                   # Build and run full verification + microbenchmarks
#   make host-check             # Verify pure C++17 host header without nvcc

NVCC      ?= nvcc
CXX       ?= g++
ARCH      ?= sm_80
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler="-Wall -Wextra"
TARGET    := test_oasiskv_ggml

.PHONY: all test host-check clean

all: $(TARGET)

$(TARGET): oasiskv_ggml.h oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu
	$(NVCC) $(NVCCFLAGS) oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu -o $(TARGET)

test: $(TARGET)
	./$(TARGET)

# Host-only C++17 strict header check (works on machines without CUDA/nvcc)
host-check: oasiskv_ggml.h
	printf '#include "oasiskv_ggml.h"\n' | $(CXX) -std=c++17 -Wall -Wextra -Werror -pedantic -fsyntax-only -I. -x c++ -

clean:
	rm -f $(TARGET) *.o
