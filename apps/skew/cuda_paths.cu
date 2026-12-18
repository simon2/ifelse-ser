#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <string>
#include "cuda_paths.h"

// Thread i handles task i.
__global__ void direct_kernel(Params p, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Word x = p.input[i];
    p.output[i] = branch_work(x, p.rounds_first, p.rounds_other);
}

// Grouping key and task number of every task, the input of the sort.
__global__ void key_kernel(Params p, unsigned n, unsigned char* keys, unsigned* index) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = static_cast<unsigned char>(branch_of(p.input[i]) & ((1u << p.key_bits) - 1u));
    index[i] = i;
}

// Thread j handles task order[j]; the result still goes to the task's own slot.
__global__ void ordered_kernel(Params p, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const unsigned i = p.order[j];
    const Word x = p.input[i];
    p.output[i] = branch_work(x, p.rounds_first, p.rounds_other);
}

static void check(cudaError_t r, const char* what) {
    if (r != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(r));
}

void launch_direct(Params p, unsigned n, cudaStream_t stream) {
    direct_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(p, n);
}

struct SortScratch {
    unsigned n = 0, key_bits = 0;
    unsigned char* keys_in = nullptr;
    unsigned char* keys_out = nullptr;
    unsigned* index_in = nullptr;
    unsigned* index_out = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
};

SortScratch* sort_scratch_create(unsigned n, unsigned key_bits) {
    auto* s = new SortScratch;
    s->n = n;
    s->key_bits = key_bits;
    check(cudaMalloc(&s->keys_in, n), "cudaMalloc keys_in");
    check(cudaMalloc(&s->keys_out, n), "cudaMalloc keys_out");
    check(cudaMalloc(&s->index_in, size_t(n) * sizeof(unsigned)), "cudaMalloc index_in");
    check(cudaMalloc(&s->index_out, size_t(n) * sizeof(unsigned)), "cudaMalloc index_out");
    check(cub::DeviceRadixSort::SortPairs(nullptr, s->temp_bytes, s->keys_in, s->keys_out,
                                          s->index_in, s->index_out, n, 0, static_cast<int>(key_bits)),
          "radix sort size query");
    check(cudaMalloc(&s->temp, s->temp_bytes), "cudaMalloc sort temp");
    return s;
}

void sort_scratch_destroy(SortScratch* s) {
    if (!s) return;
    cudaFree(s->keys_in); cudaFree(s->keys_out);
    cudaFree(s->index_in); cudaFree(s->index_out);
    cudaFree(s->temp);
    delete s;
}

void launch_sorted(Params p, unsigned n, SortScratch* s, cudaStream_t stream) {
    const unsigned blocks = (n + 255u) / 256u;
    key_kernel<<<blocks, 256, 0, stream>>>(p, n, s->keys_in, s->index_in);
    size_t bytes = s->temp_bytes;
    check(cub::DeviceRadixSort::SortPairs(s->temp, bytes, s->keys_in, s->keys_out,
                                          s->index_in, s->index_out, n, 0, static_cast<int>(s->key_bits), stream),
          "radix sort");
    p.order = s->index_out;
    ordered_kernel<<<blocks, 256, 0, stream>>>(p, n);
}
