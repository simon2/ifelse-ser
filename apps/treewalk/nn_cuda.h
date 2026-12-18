#pragma once
#include <cuda_runtime.h>
#include "nn.h"

// One thread per query, thread i searches for point i of the input order. `block` is the
// number of threads per block of the search kernels, here and below.
void nn_launch_walk(const KdTree& tree, const float* queries, unsigned n, unsigned block, Neighbour* out,
                    cudaStream_t stream);

// CUDA with a software separator: the queries are searched in the order of the tree leaves,
// so that the threads of a warp search from neighbouring places. A kernel finds the leaf of
// every query, a radix sort orders the query numbers by leaf (key_bits bits of key), and a
// second kernel lets thread j search for point order[j]. Buffers are allocated once.
struct NnScratch;
NnScratch* nn_scratch_create(unsigned n);
void nn_scratch_destroy(NnScratch* scratch);
void nn_launch_sorted(const KdTree& tree, const float* queries, unsigned n, unsigned block, int key_bits,
                      Neighbour* out, NnScratch* scratch, cudaStream_t stream);
