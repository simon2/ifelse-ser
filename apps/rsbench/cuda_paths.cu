// CUDA paths of the RSBench lookup experiment. baseline_kernel follows
// xs_lookup_kernel_baseline of RSBench (cuda/simulation.cu, MIT License, see
// LICENSE.RSBench); the sorted path follows the idea of its "optimization 1" (sort the
// sampled lookups by material before looking them up) with a radix sort on preallocated
// buffers and one lookup kernel.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <string>
#include "cuda_paths.h"

// In this kernel, we perform a single lookup with each thread. Threads within a warp
// do not really have any relation to each other, and divergence due to high nuclide count fuel
// material lookups are costly. This kernel constitutes baseline performance.
__global__ void baseline_kernel(Params p) {
    // The lookup ID. Used to set the seed, and to store the verification value
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.in.lookups) return;
    double E;
    int mat;
    sample_lookup(i, &E, &mat);
    p.GSD.verification[i] = lookup_value(p.in, p.GSD, E, mat);
}

// Samples every lookup and stores the samples, the grouping key and the lookup number.
__global__ void sampling_kernel(Params p, unsigned char* keys, unsigned* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.in.lookups) return;
    double E;
    int mat;
    sample_lookup(i, &E, &mat);
    p.GSD.p_energy_samples[i] = E;
    p.GSD.mat_samples[i] = mat;
    keys[i] = static_cast<unsigned char>(mat);
    index[i] = static_cast<unsigned>(i);
}

// Thread j performs lookup order[j] from its stored samples.
__global__ void ordered_kernel(Params p) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.in.lookups) return;
    const unsigned i = p.order[j];
    p.GSD.verification[i] = lookup_value(p.in, p.GSD, p.GSD.p_energy_samples[i], p.GSD.mat_samples[i]);
}

static void check(cudaError_t r, const char* what) {
    if (r != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(r));
}

void launch_baseline(Params p, int block_threads, cudaStream_t stream) {
    baseline_kernel<<<(p.in.lookups + block_threads - 1) / block_threads, block_threads, 0, stream>>>(p);
}

struct SortScratch {
    int lookups = 0;
    double* energy = nullptr;
    int* mat = nullptr;
    unsigned char* keys_in = nullptr;
    unsigned char* keys_out = nullptr;
    unsigned* index_in = nullptr;
    unsigned* index_out = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
};

SortScratch* sort_scratch_create(int lookups) {
    auto* s = new SortScratch;
    s->lookups = lookups;
    const size_t n = static_cast<size_t>(lookups);
    check(cudaMalloc(&s->energy, n * sizeof(double)), "cudaMalloc energy samples");
    check(cudaMalloc(&s->mat, n * sizeof(int)), "cudaMalloc material samples");
    check(cudaMalloc(&s->keys_in, n), "cudaMalloc keys_in");
    check(cudaMalloc(&s->keys_out, n), "cudaMalloc keys_out");
    check(cudaMalloc(&s->index_in, n * sizeof(unsigned)), "cudaMalloc index_in");
    check(cudaMalloc(&s->index_out, n * sizeof(unsigned)), "cudaMalloc index_out");
    check(cub::DeviceRadixSort::SortPairs(nullptr, s->temp_bytes, s->keys_in, s->keys_out,
                                          s->index_in, s->index_out, lookups, 0, 4),
          "radix sort size query");
    check(cudaMalloc(&s->temp, s->temp_bytes), "cudaMalloc sort temp");
    return s;
}

void sort_scratch_destroy(SortScratch* s) {
    if (!s) return;
    cudaFree(s->energy); cudaFree(s->mat);
    cudaFree(s->keys_in); cudaFree(s->keys_out);
    cudaFree(s->index_in); cudaFree(s->index_out);
    cudaFree(s->temp);
    delete s;
}

void launch_sorted(Params p, int block_threads, SortScratch* s, cudaStream_t stream) {
    const int lookups = p.in.lookups;
    const int blocks = (lookups + 255) / 256;
    const int lookup_blocks = (lookups + block_threads - 1) / block_threads;
    p.GSD.p_energy_samples = s->energy;
    p.GSD.mat_samples = s->mat;
    p.order = s->index_out;
    sampling_kernel<<<blocks, 256, 0, stream>>>(p, s->keys_in, s->index_in);
    size_t bytes = s->temp_bytes;
    check(cub::DeviceRadixSort::SortPairs(s->temp, bytes, s->keys_in, s->keys_out, s->index_in, s->index_out,
                                          lookups, 0, 4, stream),
          "radix sort");
    ordered_kernel<<<lookup_blocks, block_threads, 0, stream>>>(p);
}
