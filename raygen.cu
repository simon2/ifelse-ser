#include <optix.h>
#include "workload.h"

extern "C" {
__constant__ Params params;
}

template<bool reorder>
static __forceinline__ __device__ void evaluate() {
    const unsigned i = optixGetLaunchIndex().x;
    const Word x = params.input[i];
    const bool use_a = take_a(x);
    if constexpr (reorder)
        optixReorder(static_cast<unsigned>(use_a), 1);
    params.output[i] = branch_work(x, use_a, params.rounds);
}

extern "C" __global__ void __raygen__plain() { evaluate<false>(); }
extern "C" __global__ void __raygen__ser()   { evaluate<true>(); }
