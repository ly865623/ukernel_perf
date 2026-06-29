# Q-load+UTCCP stage ukernel. Standalone (nvcc only, no torch).
#
# Platform select via ARCH:
#   B200        : make            (ARCH=sm_100a, __CUDA_ARCH__=1000)
#   Jetson Thor : make ARCH=sm_110a            (__CUDA_ARCH__=1100)
#   b200-like   : make ARCH=sm_10Xa / sm_11Xa  (any [1000,1200) -> tcgen05 cta_group::2 path)
NVCC      ?= nvcc
ARCH      ?= sm_100a
CUDA_HOME ?= /usr/local/cuda

# repo root = this Makefile's dir + ../../../../..  (qk_mma/small_topk/prefill/flashmla/stages/<root>)
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../../../../..)
FM   := $(ROOT)/3rdparty/FlashMLA/csrc

COMPUTE := $(patsubst sm_%,compute_%,$(ARCH))
INCLUDES := -I$(FM) -I$(FM)/kerutils/include -I$(FM)/sm90 \
            -I$(FM)/cutlass/include -I$(FM)/cutlass/tools/util/include \
            -I$(CUDA_HOME)/include/cccl
NVCCFLAGS := -O3 -std=c++20 -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda \
             -U__CUDA_NO_BFLOAT16_CONVERSIONS__ \
             -gencode arch=$(COMPUTE),code=$(ARCH)

TARGET := qload_utccp_stage.out

all: $(TARGET)

$(TARGET): qload_utccp_stage.cu ../common/stage_harness.cuh
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $<

run: $(TARGET)
	./$(TARGET)

ptx: qload_utccp_stage.cu
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -ptx -o qload_utccp_stage.ptx $<

clean:
	rm -f *.out *.ptx

.PHONY: all run ptx clean
