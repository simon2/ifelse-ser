// The alignment with the length class of the sequence turned into a ray: strip k stands for
// length class k, the ray of a task falls onto the strip of its class, the threads are reordered
// by their hit objects, and the closest-hit program of the strip does the whole alignment. The
// row of cells stays in global memory, as in the other paths.
#include <optix.h>
#include "sw_kernel.h"
#include "strips_device.h"

extern "C" {
__constant__ Params params;
}

#define LENGTH_PROGRAM(k) extern "C" __global__ void __closesthit__class##k() { \
    const unsigned i = optixGetLaunchIndex().x; params.scores[i] = align(params, i, i); }
LENGTH_PROGRAM(0) LENGTH_PROGRAM(1) LENGTH_PROGRAM(2) LENGTH_PROGRAM(3) LENGTH_PROGRAM(4) LENGTH_PROGRAM(5) LENGTH_PROGRAM(6) LENGTH_PROGRAM(7)
LENGTH_PROGRAM(8) LENGTH_PROGRAM(9) LENGTH_PROGRAM(10) LENGTH_PROGRAM(11) LENGTH_PROGRAM(12) LENGTH_PROGRAM(13) LENGTH_PROGRAM(14) LENGTH_PROGRAM(15)
LENGTH_PROGRAM(16) LENGTH_PROGRAM(17) LENGTH_PROGRAM(18) LENGTH_PROGRAM(19) LENGTH_PROGRAM(20) LENGTH_PROGRAM(21) LENGTH_PROGRAM(22) LENGTH_PROGRAM(23)
LENGTH_PROGRAM(24) LENGTH_PROGRAM(25) LENGTH_PROGRAM(26) LENGTH_PROGRAM(27) LENGTH_PROGRAM(28) LENGTH_PROGRAM(29) LENGTH_PROGRAM(30) LENGTH_PROGRAM(31)
LENGTH_PROGRAM(32) LENGTH_PROGRAM(33) LENGTH_PROGRAM(34) LENGTH_PROGRAM(35) LENGTH_PROGRAM(36) LENGTH_PROGRAM(37) LENGTH_PROGRAM(38) LENGTH_PROGRAM(39)
LENGTH_PROGRAM(40) LENGTH_PROGRAM(41) LENGTH_PROGRAM(42) LENGTH_PROGRAM(43) LENGTH_PROGRAM(44) LENGTH_PROGRAM(45) LENGTH_PROGRAM(46) LENGTH_PROGRAM(47)
LENGTH_PROGRAM(48) LENGTH_PROGRAM(49) LENGTH_PROGRAM(50) LENGTH_PROGRAM(51) LENGTH_PROGRAM(52) LENGTH_PROGRAM(53) LENGTH_PROGRAM(54) LENGTH_PROGRAM(55)
LENGTH_PROGRAM(56) LENGTH_PROGRAM(57) LENGTH_PROGRAM(58) LENGTH_PROGRAM(59) LENGTH_PROGRAM(60) LENGTH_PROGRAM(61) LENGTH_PROGRAM(62) LENGTH_PROGRAM(63)

// No ray falls past the strips.
extern "C" __global__ void __miss__none() {}

extern "C" __global__ void __raygen__hm_ser() {
    const unsigned strip = length_class(params.lengths[optixGetLaunchIndex().x], kStripFractionBits);
    unsigned unused = 0;
    optixTraverse(params.handle, STRIP_RAY(strip_origin(strip), 0), unused);
    optixReorder();
    optixInvoke(unused);
}
