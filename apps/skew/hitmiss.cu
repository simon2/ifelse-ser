// The branch of a task turned into a ray: the ray of a task falls onto the strip of its branch,
// the threads are reordered by their hit objects, and the closest-hit program of the strip does
// the work of the branch on the value carried in the payload.
#include <optix.h>
#include "workload.h"
#include "strips_device.h"

extern "C" {
__constant__ Params params;
}

template<unsigned K> static __forceinline__ __device__ void hit() {
    const unsigned rounds = K == 0 ? params.rounds_first : params.rounds_other;
    optixSetPayload_0(run_branch<K>(optixGetPayload_0(), rounds));
}
#define HIT_PROGRAM(k) extern "C" __global__ void __closesthit__b##k() { hit<k>(); }
HIT_PROGRAM(0) HIT_PROGRAM(1) HIT_PROGRAM(2) HIT_PROGRAM(3) HIT_PROGRAM(4) HIT_PROGRAM(5) HIT_PROGRAM(6) HIT_PROGRAM(7)
HIT_PROGRAM(8) HIT_PROGRAM(9) HIT_PROGRAM(10) HIT_PROGRAM(11) HIT_PROGRAM(12) HIT_PROGRAM(13) HIT_PROGRAM(14) HIT_PROGRAM(15)
HIT_PROGRAM(16) HIT_PROGRAM(17) HIT_PROGRAM(18) HIT_PROGRAM(19) HIT_PROGRAM(20) HIT_PROGRAM(21) HIT_PROGRAM(22) HIT_PROGRAM(23)
HIT_PROGRAM(24) HIT_PROGRAM(25) HIT_PROGRAM(26) HIT_PROGRAM(27) HIT_PROGRAM(28) HIT_PROGRAM(29) HIT_PROGRAM(30) HIT_PROGRAM(31)

// A ray that meets no strip marks its task as wrong.
extern "C" __global__ void __miss__none() { optixSetPayload_0(0xffffffffu); }

extern "C" __global__ void __raygen__hm_ser() {
    const unsigned i = optixGetLaunchIndex().x;
    const Word input = params.input[i];
    unsigned value = input & kValueMask;
    const float3 origin = strip_origin(branch_of(input), static_cast<float>(input & 0xffffu) * (1.0f / 65536.0f));
    optixTraverse(params.handle, STRIP_RAY(origin, 0), value);
    optixReorder();
    optixInvoke(value);
    params.output[i] = value;
}
