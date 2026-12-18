// The if/else turned into a ray. A task whose condition is true sends its ray onto the strip,
// and the closest-hit program does the work of branch A; every other task sends its ray past
// the strip, and the miss program does the work of branch B. The input word travels in the
// payload and comes back as the result. Between the traversal and the call of the program the
// threads are reordered by their hit objects.
#include <optix.h>
#include "workload.h"
#include "strips_device.h"

extern "C" {
__constant__ Params params;
}

extern "C" __global__ void __closesthit__a() {
    optixSetPayload_0(branch_work(optixGetPayload_0(), true, params.rounds));
}

extern "C" __global__ void __miss__b() {
    optixSetPayload_0(branch_work(optixGetPayload_0(), false, params.rounds));
}

extern "C" __global__ void __raygen__hm_ser() {
    const unsigned i = optixGetLaunchIndex().x;
    unsigned value = params.input[i];
    const float3 origin = take_a(value) ? strip_origin(0, static_cast<float>(value & 0xffffu) * (1.0f / 65536.0f))
                                        : strip_miss_origin();
    optixTraverse(params.handle, STRIP_RAY(origin, 0), value);
    optixReorder();
    optixInvoke(value);
    params.output[i] = value;
}
