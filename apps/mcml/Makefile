# Fused multiply-add is switched off so that the CUDA kernels and the OptiX programs round
# identically and every packet has the same outcome on all paths.
EXTRA += -fmad=false
include ../common/rules.mk

.PHONY: all clean
all: mc_bench raygen.ptx hitmiss.ptx

mc_bench: main.cpp cuda_paths.cu cuda_paths.h photon.h params.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu -ldl -o $@

raygen.ptx: photon.h params.h
hitmiss.ptx: photon.h params.h ../common/strips_device.h

clean:
	$(RM) mc_bench raygen.ptx hitmiss.ptx
