// The branch of a lookup turned into a ray. The strips stand for the 12 materials: the ray of a
// lookup falls onto the strip of its material, the threads are reordered by their hit objects,
// and the closest-hit program of the strip does the lookup, with the sampled energy and
// material in the payload.
#include <optix.h>
#include "params.h"
#include "strips_device.h"

extern "C" {
__constant__ Params params;
}

// Payload words 0 and 1 hold the sampled energy, word 2 the material.
static __forceinline__ __device__ void lookup_program() {
    const long long bits = static_cast<long long>((static_cast<unsigned long long>(optixGetPayload_1()) << 32)
                                                  | optixGetPayload_0());
    const double p_energy = __longlong_as_double(bits);
    const int mat = static_cast<int>(optixGetPayload_2());
    params.GSD.verification[optixGetLaunchIndex().x] = lookup_value(params.in, params.GSD, p_energy, mat);
}

#define MATERIAL_PROGRAM(k) extern "C" __global__ void __closesthit__m##k() { lookup_program(); }
MATERIAL_PROGRAM(0) MATERIAL_PROGRAM(1) MATERIAL_PROGRAM(2) MATERIAL_PROGRAM(3)
MATERIAL_PROGRAM(4) MATERIAL_PROGRAM(5) MATERIAL_PROGRAM(6) MATERIAL_PROGRAM(7)
MATERIAL_PROGRAM(8) MATERIAL_PROGRAM(9) MATERIAL_PROGRAM(10) MATERIAL_PROGRAM(11)

// No ray falls past the strips.
extern "C" __global__ void __miss__none() {}

extern "C" __global__ void __raygen__hm_ser() {
    const int i = static_cast<int>(optixGetLaunchIndex().x);
    double p_energy;
    int mat;
    sample_lookup(i, &p_energy, &mat);
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(p_energy));
    unsigned low = static_cast<unsigned>(bits), high = static_cast<unsigned>(bits >> 32);
    unsigned material = static_cast<unsigned>(mat);
    optixTraverse(params.handle, STRIP_RAY(strip_origin(material), 0), low, high, material);
    optixReorder();
    optixInvoke(low, high, material);
}
