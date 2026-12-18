EXTRA := -fmad=false
include ../common/rules.mk

.PHONY: all clean
all: pilot_bench raygen.ptx lorenz_hitmiss.ptx

pilot_bench: Makefile main.cu tasks.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) -Xcompiler=-ffp-contract=off main.cu -ldl -o $@

raygen.ptx: tasks.h
lorenz_hitmiss.ptx: tasks.h ../common/strips_device.h ../common/loop_ray_device.h

clean:
	$(RM) pilot_bench raygen.ptx lorenz_hitmiss.ptx
