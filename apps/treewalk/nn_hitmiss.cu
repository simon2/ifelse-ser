// The search of nn.h with the test of its loop turned into a ray. Before every stretch of
// `interval` node visits a query with nodes left to look at sends its ray onto the strip and
// the closest-hit program visits the nodes; a query that has finished sends it past the strip
// and the miss program records its neighbour. The payload holds at most 32 words and a search
// 54, so the stack of far children stays in global memory, one slot per launch index.
#include <optix.h>
#include "nn.h"
#include "loop_ray_device.h"

extern "C" {
__constant__ NnParams params;
}

extern "C" __global__ void __closesthit__visits() {
    const unsigned i = optixGetLaunchIndex().x;
    const float* q = params.queries + static_cast<std::uint64_t>(i) * params.tree.dim;
    NnWalkOutside w;
    static_cast<NnCursor&>(w) = payload_state<NnCursor>();
    w.far_node = params.stacks + static_cast<std::uint64_t>(i) * (2 * kKdStack);
    w.far_bound = reinterpret_cast<float*>(w.far_node + kKdStack);
    for (unsigned k = 0; k < params.interval && w.cur != kKdDone; ++k) nn_step(params.tree, q, i, w);
    set_payload_state(static_cast<const NnCursor&>(w));
}

extern "C" __global__ void __miss__finish() {
    params.out[optixGetLaunchIndex().x] = nn_result(payload_state<NnCursor>());
}

extern "C" __global__ void __raygen__hm_ser() {
    NnCursor w;
    nn_begin(w);
    loop_as_rays(params.handle, w, [](const NnCursor& s) { return s.cur != kKdDone; });
}
