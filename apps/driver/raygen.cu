// An application as OptiX ray generation programs, one task per launch index: no geometry, no
// rays.
//   plain   the task as it is
//   ser     the task with optixReorder: at the points inside the task where the application
//           offers it, otherwise before the task, with the kind of the task as hint
#include <optix.h>
#include "task.h"

extern "C" {
__constant__ Params params;
}

struct Regroup {
    __device__ __forceinline__ void operator()(unsigned hint) const { optixReorder(hint, kKeyBits); }
};

extern "C" __global__ void __raygen__plain() {
    const unsigned i = optixGetLaunchIndex().x;
    params.out[i] = run_task(params.in, i, NoRegroup{});
}

extern "C" __global__ void __raygen__ser() {
    const unsigned i = optixGetLaunchIndex().x;
#if APP_INNER_REGROUP
    params.out[i] = run_task(params.in, i, Regroup{});
#else
    optixReorder(task_key(params.in, i), kKeyBits);
    params.out[i] = run_task(params.in, i, NoRegroup{});
#endif
}
