include ../common/rules.mk

.PHONY: all clean
all: xs_bench raygen.ptx hitmiss.ptx

xs_bench: main.cpp cuda_paths.cu cuda_paths.h xs_data.cpp xs_data.h xs_kernel.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu xs_data.cpp -ldl -o $@

raygen.ptx: xs_kernel.h
hitmiss.ptx: xs_kernel.h ../common/strips_device.h

clean:
	$(RM) xs_bench raygen.ptx hitmiss.ptx
