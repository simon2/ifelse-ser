#include <optix.h>
#include "tasks.h"

extern "C" {
__constant__ Params params;
}

struct Reorder {
    __device__ void operator()() const { optixReorder(); }
};

extern "C" __global__ void __raygen__lorenz_plain() {
    unsigned i = optixGetLaunchIndex().x;
    params.out[i] = lorenz(i, params, Plain{});
}
extern "C" __global__ void __raygen__lorenz_ser() {
    unsigned i = optixGetLaunchIndex().x;
    params.out[i] = lorenz(i, params, Reorder{});
}
