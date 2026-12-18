#include <optix.h>
#include "params.h"

extern "C" {
__constant__ Params params;
}

// One packet per launch index, followed from launch to its end.
extern "C" __global__ void __raygen__plain() {
    const unsigned i = optixGetLaunchIndex().x;
    Photon p = launch_photon(i, params.medium);
    while (p.status == kAlive) photon_step(p, params.medium);
    params.out[i] = outcome_of(p);
}

// The same, but a packet that is still alive after every `interval` hops calls the reorder, so
// that the threads with live packets are regrouped among themselves.
extern "C" __global__ void __raygen__ser() {
    const unsigned i = optixGetLaunchIndex().x;
    Photon p = launch_photon(i, params.medium);
    unsigned since = 0;
    while (p.status == kAlive) {
        photon_step(p, params.medium);
        if (++since == params.interval && p.status == kAlive) {
            since = 0;
            optixReorder();
        }
    }
    params.out[i] = outcome_of(p);
}
