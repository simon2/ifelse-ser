NVCC ?= nvcc
ARCH ?= 89
OPTIX ?=
OPTIX_INC := $(OPTIX)/include

.PHONY: all clean
all: ifelse_bench raygen.ptx

ifelse_bench: main.cpp cuda_path.cu workload.h inputs.h
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=sm_$(ARCH) -I"$(OPTIX_INC)" main.cpp cuda_path.cu -ldl -o $@

# Some toolkits (seen with 13.4) assemble the emitted PTX with ptxas as a check. ptxas cannot
# resolve the OptiX intrinsics, so nvcc then exits non-zero after the file is already complete.
# The rule accepts the file if both entry points are in it; a failed compile leaves no file.
raygen.ptx: raygen.cu workload.h
	$(RM) $@
	$(NVCC) -std=c++17 -O3 -lineinfo --ptx -arch=compute_$(ARCH) -I"$(OPTIX_INC)" raygen.cu -o $@ \
	  || { grep -q 'entry __raygen__plain' $@ && grep -q 'entry __raygen__ser' $@; }

clean:
	$(RM) ifelse_bench raygen.ptx
