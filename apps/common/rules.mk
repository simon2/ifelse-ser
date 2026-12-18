# Build settings shared by the experiment subdirectories. Included from their Makefiles.
NVCC ?= nvcc
ARCH ?= 89
OPTIX ?=
EXTRA ?=
OPTIX_INC := $(OPTIX)/include
COMMON := $(dir $(lastword $(MAKEFILE_LIST)))
HOSTFLAGS := -std=c++17 -O3 -lineinfo -arch=sm_$(ARCH) -I"$(OPTIX_INC)" -I"$(COMMON)" $(EXTRA)
PTXFLAGS := -std=c++17 -O3 -lineinfo --ptx -arch=compute_$(ARCH) -I"$(OPTIX_INC)" -I"$(COMMON)" $(EXTRA)

# Some toolkits (seen with 13.4) assemble the emitted PTX with ptxas as a check. ptxas cannot
# resolve the OptiX intrinsics, so nvcc then exits non-zero after the file is already complete.
# The rule accepts the file if it holds a ray generation entry; a failed compile leaves no file.
%.ptx: %.cu
	$(RM) $@
	$(NVCC) $(PTXFLAGS) $< -o $@ || grep -q 'entry __raygen__' $@
