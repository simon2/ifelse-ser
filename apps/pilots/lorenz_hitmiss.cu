// The test of the integration loop as a ray: before every stretch of `interval` attempted steps
// a problem that has not reached the final time sends its ray onto the strip and the
// closest-hit program does the steps; a finished one sends it past the strip and the miss
// program records the result.
#include <optix.h>
#include "tasks.h"
#include "loop_ray_device.h"

extern "C" {
__constant__ Params params;
}

extern "C" __global__ void __closesthit__lorenz() {
    LorenzState s = payload_state<LorenzState>();
    const float rho = lorenz_rho(optixGetLaunchIndex().x);
    for (unsigned k = 0; k < params.interval && s.t < kLorenzEnd; ++k) lorenz_attempt(s, rho);
    set_payload_state(s);
}
extern "C" __global__ void __miss__lorenz() {
    const LorenzState s = payload_state<LorenzState>();
    params.out[optixGetLaunchIndex().x] = {s.u, s.attempts};
}
extern "C" __global__ void __raygen__lorenz_hm_ser() {
    loop_as_rays(params.handle, lorenz_begin(), [](const LorenzState& s) { return s.t < kLorenzEnd; });
}
