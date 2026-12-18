# make APP=polygon builds polygon/bench, polygon/raygen.ptx and polygon/hitmiss.ptx.
# Fused multiply-add is off so that CUDA kernels and OptiX programs round identically.
APP ?= polygon
EXTRA += -fmad=false -Idriver -I$(APP)
include common/rules.mk
HEADERS := $(wildcard driver/*.h $(APP)/*.h) common/harness.h common/strips.h common/strips_device.h common/loop_ray_device.h

.PHONY: all clean
all: $(APP)/bench $(APP)/raygen.ptx $(APP)/hitmiss.ptx

$(APP)/bench: driver/main.cu $(HEADERS)
	$(NVCC) $(HOSTFLAGS) -Xcompiler=-ffp-contract=off driver/main.cu -ldl -lpthread -o $@

$(APP)/%.ptx: driver/%.cu $(HEADERS)
	$(RM) $@
	$(NVCC) $(PTXFLAGS) $< -o $@ || grep -q 'entry __raygen__' $@

clean:
	$(RM) */bench */raygen.ptx */hitmiss.ptx
