include ../common/rules.mk
CXX ?= g++

.PHONY: all clean
all: sw_bench raygen.ptx hitmiss.ptx fasta2bin

sw_bench: main.cpp cuda_paths.cu cuda_paths.h sw_kernel.h blosum62.h database.h reference.h ../common/harness.h ../common/strips.h
	$(NVCC) $(HOSTFLAGS) main.cpp cuda_paths.cu -ldl -lpthread -o $@

raygen.ptx: sw_kernel.h
hitmiss.ptx: sw_kernel.h ../common/strips_device.h

fasta2bin: fasta2bin.cpp blosum62.h database.h
	$(CXX) -std=c++17 -O2 fasta2bin.cpp -o $@

clean:
	$(RM) sw_bench raygen.ptx hitmiss.ptx fasta2bin
