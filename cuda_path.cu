#include <cuda_runtime.h>
#include "workload.h"

__global__ void cuda_ifelse(Params p, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Word x = p.input[i];
    p.output[i] = branch_work(x, take_a(x), p.rounds);
}

void launch_cuda(Params p, unsigned n, cudaStream_t stream) {
    cuda_ifelse<<<(n + 255u) / 256u, 256, 0, stream>>>(p, n);
}
