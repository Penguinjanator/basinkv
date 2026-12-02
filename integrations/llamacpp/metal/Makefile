# OasisKV Metal standalone core
#
#   make host-check   header compiles as strict C++17 on any host (0 warnings)
#   make test         macOS: build metallib + ObjC++ host + tests, run on the Metal device
#   make emu-test     Linux/any: run the same tests against the CPU MSL emulator
#   make tg-budget    print static threadgroup memory per kernel (from the emulator TU)
#   make clean

SRC_DIR     := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
HDR         := oasiskv_ggml_metal.h
IMPL        := oasiskv_ggml_metal.mm
TEST        := test_oasiskv_metal.mm
SHADER      := oasiskv_metal.metal
AIR         := oasiskv_metal.air
METALLIB    := oasiskv_metal.metallib

CXX_HOST    ?= g++
CXX_MAC     ?= clang++
CXX_EMU     ?= g++

HOST_FLAGS  := -std=c++17 -Wall -Wextra -Werror -pedantic -fsyntax-only
MAC_FLAGS   := -O3 -std=c++17 -fobjc-arc -Wall -Wextra \
               -DOASIS_METALLIB_DEFAULT_PATH='"$(SRC_DIR)/$(METALLIB)"' \
               -DOASIS_METAL_SRC_DEFAULT_PATH='"$(SRC_DIR)/$(SHADER)"'
MAC_LIBS    := -framework Metal -framework Foundation
EMU_FLAGS   := -std=c++20 -O2 -Wall -Wextra -DOASIS_METAL_EMULATE=1
METAL_FLAGS := -std=macos-metal2.4 -O2 -fno-fast-math -Wall

.PHONY: all host-check metallib test test-mrc emu-test tg-budget clean

all: host-check

host-check:
	cd $(SRC_DIR) && $(CXX_HOST) $(HOST_FLAGS) -x c++ $(HDR)
	@echo "host-check: OK ($(HDR) is clean strict C++17)"

# Metal shader library. If the offline `metal` compiler is missing (Command Line Tools only),
# the host falls back to compiling oasiskv_metal.metal at runtime (MSL 2.4, safe math).
metallib:
	@cd $(SRC_DIR) && if xcrun -sdk macosx -f metal >/dev/null 2>&1; then \
		xcrun -sdk macosx metal $(METAL_FLAGS) -c $(SHADER) -o $(AIR) && \
		xcrun -sdk macosx metallib $(AIR) -o $(METALLIB) && \
		echo "metallib: built $(METALLIB)"; \
	else \
		rm -f $(METALLIB); \
		echo "metallib: xcrun metal not found; runtime source compilation will be used"; \
	fi

test_oasiskv_metal: $(IMPL) $(TEST) $(HDR) $(SHADER)
	cd $(SRC_DIR) && $(CXX_MAC) $(MAC_FLAGS) $(IMPL) $(TEST) $(MAC_LIBS) -o test_oasiskv_metal

test: metallib test_oasiskv_metal
	cd $(SRC_DIR) && ./test_oasiskv_metal

# Same host built without ARC (manual retain/release path).
test-mrc: metallib
	cd $(SRC_DIR) && $(CXX_MAC) $(subst -fobjc-arc,-fno-objc-arc,$(MAC_FLAGS)) $(IMPL) $(TEST) $(MAC_LIBS) -o test_oasiskv_metal_mrc
	cd $(SRC_DIR) && ./test_oasiskv_metal_mrc

test_oasiskv_metal_emu: $(IMPL) $(TEST) $(HDR) $(SHADER) oasiskv_metal_emu.h
	cd $(SRC_DIR) && $(CXX_EMU) $(EMU_FLAGS) -x c++ $(IMPL) -x c++ $(TEST) -lpthread -o test_oasiskv_metal_emu

emu-test: test_oasiskv_metal_emu
	cd $(SRC_DIR) && ./test_oasiskv_metal_emu $(TEST_ARGS)

# Threadgroup budget audit: sums `OASIS_TG` declarations per kernel in the shader source.
tg-budget:
	@cd $(SRC_DIR) && python3 tools_tg_budget.py $(SHADER)

clean:
	cd $(SRC_DIR) && rm -f $(AIR) $(METALLIB) test_oasiskv_metal test_oasiskv_metal_mrc test_oasiskv_metal_emu
