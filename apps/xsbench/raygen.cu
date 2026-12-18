#include <optix.h>
#include "xs_kernel.h"

extern "C" {
__constant__ Params params;
}

// One lookup per launch index, the same work as the baseline kernel of the benchmark. With
// `regroup` the program calls optixReorder with the material as hint after sampling and before
// the lookup.
template<bool regroup>
static __forceinline__ __device__ void evaluate() {
    const int i = static_cast<int>(optixGetLaunchIndex().x);
    double p_energy;
    int mat;
    sample_lookup(i, &p_energy, &mat);
    if constexpr (regroup) optixReorder(static_cast<unsigned>(mat), 4);
    params.verification[i] = lookup_value(params, p_energy, mat);
}

extern "C" __global__ void __raygen__plain() { evaluate<false>(); }
extern "C" __global__ void __raygen__ser()   { evaluate<true>(); }
