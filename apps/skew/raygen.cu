#include <optix.h>
#include "workload.h"

extern "C" {
__constant__ Params params;
}

// With `regroup` the program calls optixReorder with the branch of the task as hint.
template<bool regroup>
static __forceinline__ __device__ void evaluate() {
    const unsigned i = optixGetLaunchIndex().x;
    const Word x = params.input[i];
    if constexpr (regroup) optixReorder(branch_of(x), params.key_bits);
    params.output[i] = branch_work(x, params.rounds_first, params.rounds_other);
}

extern "C" __global__ void __raygen__plain() { evaluate<false>(); }
extern "C" __global__ void __raygen__ser()   { evaluate<true>(); }
