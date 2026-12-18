// OptiX ray generation programs of the alignment experiment: one database sequence per launch
// index, in the row slot of that index, without and with a call of optixReorder.
#include <optix.h>
#include "sw_kernel.h"

extern "C" {
__constant__ Params params;
}

// The same work as the database-order CUDA kernel.
extern "C" __global__ void __raygen__plain() {
    const unsigned i = optixGetLaunchIndex().x;
    params.scores[i] = align(params, i, i);
}

// One reorder before the alignment, keyed by the length class of the sequence.
extern "C" __global__ void __raygen__ser() {
    const unsigned i = optixGetLaunchIndex().x;
    const unsigned fraction_bits = params.fraction_bits;
    optixReorder(length_class(params.lengths[i], fraction_bits), kExponentBits + fraction_bits);
    params.scores[i] = align(params, i, i);
}
