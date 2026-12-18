# Fused multiply-add is switched off on the device (-fmad=false) and on the host
# (-ffp-contract=off), so that the CUDA kernels, the OptiX programs and the host reference
# round identically and every walk has the same result on all paths.
EXTRA += -fmad=false -Xcompiler -ffp-contract=off
include ../common/rules.mk

.PHONY: all clean
all: nn_bench nn_raygen.ptx nn_hitmiss.ptx

nn_bench: nn_main.cpp nn_cuda.cu nn_cuda.h nn.h nn_host.h report.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) nn_main.cpp nn_cuda.cu -ldl -lpthread -o $@

nn_raygen.ptx: nn.h
nn_hitmiss.ptx: nn.h ../common/strips_device.h ../common/loop_ray_device.h

clean:
	$(RM) nn_bench nn_raygen.ptx nn_hitmiss.ptx
