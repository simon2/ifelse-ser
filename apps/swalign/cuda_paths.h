#pragma once
#include <cuda_runtime.h>
#include "sw_kernel.h"

// Threads per block of the alignment kernels.
constexpr unsigned kBlockThreads = 256;

// Database order: thread i aligns sequence i.
void launch_database_order(const Params& p, unsigned n, cudaStream_t stream);

// Software separator: a radix sort of the sequence numbers by length (ascending, stable)
// followed by a kernel in which thread j aligns sequence order[j] in row slot j. Buffers are
// allocated once. key_bits is the number of bits of the longest length.
struct SortScratch;
SortScratch* sort_scratch_create(unsigned n, int key_bits);
void sort_scratch_destroy(SortScratch* scratch);
void launch_sorted(const Params& p, unsigned n, SortScratch* scratch, cudaStream_t stream);
// The order produced by the last launch_sorted (n sequence numbers, device memory).
const unsigned* sorted_order(const SortScratch* scratch);
