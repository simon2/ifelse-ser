// The branch on the kind of a task turned into a ray: strip k stands for kind k, the ray of a
// task falls onto the strip of its kind, and the closest-hit program of that strip does the
// work of the branch. For an application with APP_LOOP it is the test of the loop: the ray of a
// task with work left hits the strip, whose closest-hit program runs the next stretch of the
// loop, and the ray of a task that has ended misses. In both forms the program traverses with
// optixTraverse, reorders the threads by the hit object with optixReorder and then invokes the
// program the ray reached with optixInvoke.
#include <optix.h>
#include "task.h"
#include "loop_ray_device.h"

extern "C" {
__constant__ Params params;
}

#if APP_KEYED
template<unsigned K> static __forceinline__ __device__ void branch_program() {
    const unsigned i = optixGetLaunchIndex().x;
    params.out[i] = run_branch<K>(params.in, i);
}
#define BRANCH_PROGRAM(k) extern "C" __global__ void __closesthit__b##k() { branch_program<k>(); }
BRANCH_PROGRAM(0) BRANCH_PROGRAM(1)
#if APP_BRANCHES > 2
BRANCH_PROGRAM(2)
#endif
#if APP_BRANCHES > 3
BRANCH_PROGRAM(3)
#endif
#if APP_BRANCHES > 4
BRANCH_PROGRAM(4) BRANCH_PROGRAM(5) BRANCH_PROGRAM(6) BRANCH_PROGRAM(7)
#endif
#if APP_BRANCHES > 8
BRANCH_PROGRAM(8) BRANCH_PROGRAM(9) BRANCH_PROGRAM(10) BRANCH_PROGRAM(11)
BRANCH_PROGRAM(12) BRANCH_PROGRAM(13) BRANCH_PROGRAM(14) BRANCH_PROGRAM(15)
#endif
#if APP_BRANCHES > 16
BRANCH_PROGRAM(16) BRANCH_PROGRAM(17) BRANCH_PROGRAM(18) BRANCH_PROGRAM(19)
BRANCH_PROGRAM(20) BRANCH_PROGRAM(21) BRANCH_PROGRAM(22) BRANCH_PROGRAM(23)
BRANCH_PROGRAM(24) BRANCH_PROGRAM(25) BRANCH_PROGRAM(26) BRANCH_PROGRAM(27)
BRANCH_PROGRAM(28) BRANCH_PROGRAM(29) BRANCH_PROGRAM(30) BRANCH_PROGRAM(31)
#endif

// No ray falls past the strips; the output of the task then stays unwritten, which the host
// notices.
extern "C" __global__ void __miss__none() {}

static __forceinline__ __device__ void evaluate() {
    const float3 origin = strip_origin(task_key(params.in, optixGetLaunchIndex().x));
    unsigned unused = 0;
    optixTraverse(params.handle, STRIP_RAY(origin, 0), unused);
    optixReorder();
    optixInvoke(unused);
}

#elif APP_LOOP
extern "C" __global__ void __closesthit__stretch() {
    LoopState s = payload_state<LoopState>();
    loop_stretch(params.in, optixGetLaunchIndex().x, s);
    set_payload_state(s);
}

extern "C" __global__ void __miss__finish() {
    const unsigned i = optixGetLaunchIndex().x;
    params.out[i] = loop_result(params.in, i, payload_state<LoopState>());
}

static __forceinline__ __device__ void evaluate() {
    loop_as_rays(params.handle, loop_begin(params.in, optixGetLaunchIndex().x),
                          [](const LoopState& s) { return loop_has_work(s); });
}
#endif

#if APP_KEYED || APP_LOOP
extern "C" __global__ void __raygen__hm_ser() { evaluate(); }
#else
extern "C" __global__ void __raygen__none() {}
#endif
