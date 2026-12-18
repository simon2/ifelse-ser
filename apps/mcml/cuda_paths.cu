#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "cuda_paths.h"

// History based: thread i follows packet i from launch to its end.
__global__ void history_kernel(Medium m, unsigned n, Outcome* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Photon p = launch_photon(i, m);
    while (p.status == kAlive) photon_step(p, m);
    out[i] = outcome_of(p);
}

// Refill: a thread that finishes a packet takes the next packet number from a shared counter,
// so every thread keeps stepping until all n packets are handed out.
__global__ void refill_kernel(Medium m, unsigned n, unsigned* next, Outcome* out) {
    unsigned i = atomicAdd(next, 1u);
    if (i >= n) return;
    Photon p = launch_photon(i, m);
    for (;;) {
        photon_step(p, m);
        if (p.status != kAlive) {
            out[i] = outcome_of(p);
            i = atomicAdd(next, 1u);
            if (i >= n) return;
            p = launch_photon(i, m);
        }
    }
}

void launch_history(const Medium& m, unsigned n, Outcome* out, cudaStream_t stream) {
    history_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(m, n, out);
}

void launch_refill(const Medium& m, unsigned n, unsigned threads, Outcome* out, unsigned* next, cudaStream_t stream) {
    const cudaError_t r = cudaMemsetAsync(next, 0, sizeof(unsigned), stream);
    if (r != cudaSuccess) throw std::runtime_error(std::string("reset counter: ") + cudaGetErrorString(r));
    refill_kernel<<<(threads + 255u) / 256u, 256, 0, stream>>>(m, n, next, out);
}
