include ../common/rules.mk

.PHONY: all clean
all: skew_bench raygen.ptx hitmiss.ptx

skew_bench: main.cpp cuda_paths.cu cuda_paths.h workload.h inputs.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu -ldl -o $@

raygen.ptx: workload.h
hitmiss.ptx: workload.h ../common/strips_device.h

clean:
	$(RM) skew_bench raygen.ptx hitmiss.ptx
