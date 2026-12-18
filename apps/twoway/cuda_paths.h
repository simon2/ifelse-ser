#pragma once
#include <cuda_runtime.h>
#include "workload.h"

// Plain CUDA: one kernel, thread i handles task i and branches on the task's condition.
void launch_direct(Params p, unsigned n, cudaStream_t stream);

// CUDA with a software separator: a kernel extracts the condition of every task, a one-bit
// radix sort orders the task numbers by it, and a second kernel runs the tasks in that order.
// Buffers are allocated once in the scratch object.
struct SortScratch;
SortScratch* sort_scratch_create(unsigned n);
void sort_scratch_destroy(SortScratch* scratch);
void launch_sorted(Params p, unsigned n, SortScratch* scratch, cudaStream_t stream);
