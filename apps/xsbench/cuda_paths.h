#pragma once
#include <cuda_runtime.h>
#include "xs_kernel.h"

// XSBench's baseline: one kernel, thread i samples and performs lookup i. block_threads is the
// number of threads per block of the lookup kernel (XSBench's baseline uses 256).
void launch_baseline(Params p, int lookups, int block_threads, cudaStream_t stream);

// CUDA with a software separator: a kernel samples every lookup, a radix sort orders the
// lookup numbers by material (4-bit key), and a second kernel performs the lookups in that
// order. Buffers are allocated once.
struct SortScratch;
SortScratch* sort_scratch_create(int lookups);
void sort_scratch_destroy(SortScratch* scratch);
void launch_sorted(Params p, int lookups, int block_threads, SortScratch* scratch, cudaStream_t stream);
