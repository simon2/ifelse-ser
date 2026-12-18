include ../common/rules.mk

.PHONY: all clean
all: rs_bench raygen.ptx hitmiss.ptx

rs_bench: main.cpp cuda_paths.cu cuda_paths.h params.h rs_data.cu rs_data.h rs_kernel.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu rs_data.cu -ldl -o $@

raygen.ptx: params.h rs_kernel.h
hitmiss.ptx: params.h rs_kernel.h ../common/strips_device.h

clean:
	$(RM) rs_bench raygen.ptx hitmiss.ptx
