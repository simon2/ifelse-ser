include ../common/rules.mk

.PHONY: all clean
all: twoway_bench raygen.ptx hitmiss.ptx

twoway_bench: main.cpp cuda_paths.cu cuda_paths.h workload.h inputs.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu -ldl -o $@

raygen.ptx: workload.h
hitmiss.ptx: workload.h ../common/strips_device.h

clean:
	$(RM) twoway_bench raygen.ptx hitmiss.ptx
