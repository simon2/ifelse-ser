// CUDA paths of the alignment experiment: one thread per database sequence, in database order
// or in the order of a sort by length on the device.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "cuda_paths.h"

__global__ void database_order_kernel(Params p, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p.scores[i] = align(p, i, i);
}

__global__ void ordered_kernel(Params p, unsigned n, const unsigned* order) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const unsigned i = order[j];
    p.scores[i] = align(p, i, j);
}

static void check(cudaError_t r, const char* what) {
    if (r != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(r));
}

void launch_database_order(const Params& p, unsigned n, cudaStream_t stream) {
    database_order_kernel<<<(n + kBlockThreads - 1) / kBlockThreads, kBlockThreads, 0, stream>>>(p, n);
}

struct SortScratch {
    int key_bits = 0;
    unsigned* identity = nullptr;   // 0, 1, 2, ...: the values that go into the sort
    unsigned* keys_out = nullptr;
    unsigned* order = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
};

SortScratch* sort_scratch_create(unsigned n, int key_bits) {
    auto* s = new SortScratch;
    s->key_bits = key_bits;
    const size_t bytes = static_cast<size_t>(n) * sizeof(unsigned);
    check(cudaMalloc(&s->identity, bytes), "cudaMalloc identity");
    check(cudaMalloc(&s->keys_out, bytes), "cudaMalloc keys_out");
    check(cudaMalloc(&s->order, bytes), "cudaMalloc order");
    std::vector<unsigned> identity(n);
    std::iota(identity.begin(), identity.end(), 0u);
    check(cudaMemcpy(s->identity, identity.data(), bytes, cudaMemcpyHostToDevice), "upload identity");
    const unsigned* no_keys = nullptr;
    check(cub::DeviceRadixSort::SortPairs(nullptr, s->temp_bytes, no_keys, s->keys_out, s->identity, s->order,
                                          n, 0, key_bits),
          "radix sort size query");
    check(cudaMalloc(&s->temp, s->temp_bytes), "cudaMalloc sort temp");
    return s;
}

void sort_scratch_destroy(SortScratch* s) {
    if (!s) return;
    cudaFree(s->identity); cudaFree(s->keys_out); cudaFree(s->order); cudaFree(s->temp);
    delete s;
}

void launch_sorted(const Params& p, unsigned n, SortScratch* s, cudaStream_t stream) {
    size_t bytes = s->temp_bytes;
    check(cub::DeviceRadixSort::SortPairs(s->temp, bytes, p.lengths, s->keys_out, s->identity, s->order,
                                          n, 0, s->key_bits, stream),
          "radix sort");
    ordered_kernel<<<(n + kBlockThreads - 1) / kBlockThreads, kBlockThreads, 0, stream>>>(p, n, s->order);
}

const unsigned* sorted_order(const SortScratch* s) { return s->order; }
