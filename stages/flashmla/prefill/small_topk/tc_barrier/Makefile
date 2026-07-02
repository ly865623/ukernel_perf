# TC barrier primitive stage ukernel. Standalone (nvcc only, no torch).
NVCC      ?= nvcc
ARCH      ?= sm_100a
CUDA_HOME ?= /usr/local/cuda

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../../../../..)
FM   := $(ROOT)/3rdparty/FlashMLA/csrc

COMPUTE := $(patsubst sm_%,compute_%,$(ARCH))
INCLUDES := -I$(FM) -I$(FM)/kerutils/include -I$(FM)/sm90 \
            -I$(FM)/cutlass/include -I$(FM)/cutlass/tools/util/include \
            -I$(CUDA_HOME)/include/cccl
NVCCFLAGS := -O3 -std=c++20 -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda \
             -U__CUDA_NO_BFLOAT16_CONVERSIONS__ \
             -gencode arch=$(COMPUTE),code=$(ARCH)

TARGET := tc_barrier_stage.out

all: $(TARGET)

$(TARGET): tc_barrier_stage.cu ../common/stage_harness.cuh
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $<

run: $(TARGET)
	./$(TARGET)

ptx: tc_barrier_stage.cu
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -ptx -o tc_barrier_stage.ptx $<

clean:
	rm -f *.out *.ptx

.PHONY: all run ptx clean
