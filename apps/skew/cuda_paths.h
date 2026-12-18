#pragma once
#include <cuda_runtime.h>
#include "workload.h"

// Plain CUDA: one kernel, thread i handles task i.
void launch_direct(Params p, unsigned n, cudaStream_t stream);

// CUDA with a software separator: a kernel extracts the grouping keys, a radix sort over
// key_bits bits orders the task numbers by key, and a second kernel runs the tasks in that
// order. Buffers are allocated once in the scratch object.
struct SortScratch;
SortScratch* sort_scratch_create(unsigned n, unsigned key_bits);
void sort_scratch_destroy(SortScratch* scratch);
void launch_sorted(Params p, unsigned n, SortScratch* scratch, cudaStream_t stream);
