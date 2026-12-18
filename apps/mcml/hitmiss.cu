// The loop of a photon packet with its test turned into a ray. Before every stretch of
// `interval` hops the packet's state decides where its ray goes: a packet that is alive sends
// it onto the strip, and the closest-hit program does the hops; a packet that has ended sends
// it past the strip, and the miss program records the outcome, after which the thread is done.
// The packet travels in the payload. Between the traversal and the call of the program the
// threads are reordered by their hit objects.
#include <optix.h>
#include "params.h"
#include "strips_device.h"

extern "C" {
__constant__ Params params;
}

static __forceinline__ __device__ Photon payload_photon() {
    Photon p;
    p.pos[0] = __uint_as_float(optixGetPayload_0());
    p.pos[1] = __uint_as_float(optixGetPayload_1());
    p.pos[2] = __uint_as_float(optixGetPayload_2());
    p.dir[0] = __uint_as_float(optixGetPayload_3());
    p.dir[1] = __uint_as_float(optixGetPayload_4());
    p.dir[2] = __uint_as_float(optixGetPayload_5());
    p.weight = __uint_as_float(optixGetPayload_6());
    p.path = __uint_as_float(optixGetPayload_7());
    p.sleft = __uint_as_float(optixGetPayload_8());
    p.rng = optixGetPayload_9();
    p.steps = optixGetPayload_10();
    p.status = optixGetPayload_11();
    return p;
}

static __forceinline__ __device__ void set_payload_photon(const Photon& p) {
    optixSetPayload_0(__float_as_uint(p.pos[0]));
    optixSetPayload_1(__float_as_uint(p.pos[1]));
    optixSetPayload_2(__float_as_uint(p.pos[2]));
    optixSetPayload_3(__float_as_uint(p.dir[0]));
    optixSetPayload_4(__float_as_uint(p.dir[1]));
    optixSetPayload_5(__float_as_uint(p.dir[2]));
    optixSetPayload_6(__float_as_uint(p.weight));
    optixSetPayload_7(__float_as_uint(p.path));
    optixSetPayload_8(__float_as_uint(p.sleft));
    optixSetPayload_9(p.rng);
    optixSetPayload_10(p.steps);
    optixSetPayload_11(p.status);
}

// A packet that is alive: up to `interval` more hops.
extern "C" __global__ void __closesthit__hops() {
    Photon p = payload_photon();
    for (unsigned k = 0; k < params.interval && p.status == kAlive; ++k) photon_step(p, params.medium);
    set_payload_photon(p);
}

// A packet that has ended.
extern "C" __global__ void __miss__finish() {
    params.out[optixGetLaunchIndex().x] = outcome_of(payload_photon());
}

#define PHOTON_WORDS w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11

extern "C" __global__ void __raygen__hm_ser() {
    Photon p = launch_photon(optixGetLaunchIndex().x, params.medium);
    for (;;) {
        const bool alive = p.status == kAlive;
        unsigned w0 = __float_as_uint(p.pos[0]), w1 = __float_as_uint(p.pos[1]), w2 = __float_as_uint(p.pos[2]);
        unsigned w3 = __float_as_uint(p.dir[0]), w4 = __float_as_uint(p.dir[1]), w5 = __float_as_uint(p.dir[2]);
        unsigned w6 = __float_as_uint(p.weight), w7 = __float_as_uint(p.path), w8 = __float_as_uint(p.sleft);
        unsigned w9 = p.rng, w10 = p.steps, w11 = p.status;
        const float3 origin = alive ? strip_origin(0) : strip_miss_origin();
        optixTraverse(params.handle, STRIP_RAY(origin, 0), PHOTON_WORDS);
        optixReorder();
        optixInvoke(PHOTON_WORDS);
        if (!alive) break;
        p.pos[0] = __uint_as_float(w0); p.pos[1] = __uint_as_float(w1); p.pos[2] = __uint_as_float(w2);
        p.dir[0] = __uint_as_float(w3); p.dir[1] = __uint_as_float(w4); p.dir[2] = __uint_as_float(w5);
        p.weight = __uint_as_float(w6); p.path = __uint_as_float(w7); p.sleft = __uint_as_float(w8);
        p.rng = w9; p.steps = w10; p.status = w11;
    }
}
