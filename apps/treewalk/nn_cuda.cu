// CUDA paths of the nearest-neighbour experiment. The search itself is nn_step of nn.h.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <string>
#include "nn_cuda.h"

// Thread i searches for point i.
__global__ void nn_walk_kernel(KdTree t, const float* queries, unsigned n, Neighbour* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* q = queries + static_cast<std::uint64_t>(i) * t.dim;
    NnWalk w;
    nn_begin(w);
    while (w.cur != kKdDone) nn_step(t, q, i, w);
    out[i] = nn_result(w);
}

// Leaf and number of every query, the input of the sort.
__global__ void nn_key_kernel(KdTree t, const float* queries, unsigned n, unsigned* keys, unsigned* index) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = kd_leaf_of(t, queries + static_cast<std::uint64_t>(i) * t.dim);
    index[i] = i;
}

// Thread j searches for point order[j].
__global__ void nn_ordered_kernel(KdTree t, const float* queries, const unsigned* order, unsigned n, Neighbour* out) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const unsigned i = order[j];
    const float* q = queries + static_cast<std::uint64_t>(i) * t.dim;
    NnWalk w;
    nn_begin(w);
    while (w.cur != kKdDone) nn_step(t, q, i, w);
    out[i] = nn_result(w);
}

static void check(cudaError_t r, const char* what) {
    if (r != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(r));
}

void nn_launch_walk(const KdTree& tree, const float* queries, unsigned n, unsigned block, Neighbour* out,
                    cudaStream_t stream) {
    nn_walk_kernel<<<(n + block - 1) / block, block, 0, stream>>>(tree, queries, n, out);
}

struct NnScratch {
    unsigned* keys_in = nullptr;
    unsigned* keys_out = nullptr;
    unsigned* index_in = nullptr;
    unsigned* index_out = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
};

NnScratch* nn_scratch_create(unsigned n) {
    auto* s = new NnScratch;
    check(cudaMalloc(&s->keys_in, size_t(n) * sizeof(unsigned)), "cudaMalloc keys_in");
    check(cudaMalloc(&s->keys_out, size_t(n) * sizeof(unsigned)), "cudaMalloc keys_out");
    check(cudaMalloc(&s->index_in, size_t(n) * sizeof(unsigned)), "cudaMalloc index_in");
    check(cudaMalloc(&s->index_out, size_t(n) * sizeof(unsigned)), "cudaMalloc index_out");
    check(cub::DeviceRadixSort::SortPairs(nullptr, s->temp_bytes, s->keys_in, s->keys_out, s->index_in,
                                          s->index_out, n, 0, 32),
          "radix sort size query");
    check(cudaMalloc(&s->temp, s->temp_bytes), "cudaMalloc sort temp");
    return s;
}

void nn_scratch_destroy(NnScratch* s) {
    if (!s) return;
    cudaFree(s->keys_in); cudaFree(s->keys_out);
    cudaFree(s->index_in); cudaFree(s->index_out);
    cudaFree(s->temp);
    delete s;
}

void nn_launch_sorted(const KdTree& tree, const float* queries, unsigned n, unsigned block, int key_bits,
                      Neighbour* out, NnScratch* s, cudaStream_t stream) {
    nn_key_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(tree, queries, n, s->keys_in, s->index_in);
    size_t bytes = s->temp_bytes;
    check(cub::DeviceRadixSort::SortPairs(s->temp, bytes, s->keys_in, s->keys_out, s->index_in, s->index_out,
                                          n, 0, key_bits, stream),
          "radix sort");
    nn_ordered_kernel<<<(n + block - 1) / block, block, 0, stream>>>(tree, queries, s->index_out, n, out);
}
