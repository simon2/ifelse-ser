// OptiX ray generation programs of the nearest-neighbour experiment: the k-d tree search of
// nn.h run as plain code, one query per launch index. No acceleration structure and no rays
// are involved.
#include <optix.h>
#include "nn.h"

extern "C" {
__constant__ NnParams params;
}

// Launch index i searches for point i from the root to the end.
extern "C" __global__ void __raygen__plain() {
    const unsigned i = optixGetLaunchIndex().x;
    const float* q = params.queries + static_cast<std::uint64_t>(i) * params.tree.dim;
    NnWalk w;
    nn_begin(w);
    while (w.cur != kKdDone) nn_step(params.tree, q, i, w);
    params.out[i] = nn_result(w);
}

// The same search, but a query that is not finished after every `interval` node visits calls
// the reorder, so that the threads still searching are regrouped among themselves.
extern "C" __global__ void __raygen__ser() {
    const unsigned i = optixGetLaunchIndex().x;
    const float* q = params.queries + static_cast<std::uint64_t>(i) * params.tree.dim;
    NnWalk w;
    nn_begin(w);
    unsigned since = 0;
    while (w.cur != kKdDone) {
        nn_step(params.tree, q, i, w);
        if (++since == params.interval && w.cur != kKdDone) {
            since = 0;
            optixReorder();
        }
    }
    params.out[i] = nn_result(w);
}
