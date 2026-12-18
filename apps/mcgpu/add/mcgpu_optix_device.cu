// OptiX device module of MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU, revision
// 30b5e66cf5471101c6d584b5d1dbb11b9c242703): one ray generation program that simulates the
// histories of the thread whose number is the launch index, with the device function
// track_particles_thread of MC-GPU_track_v1.5b.cu. The module has no other programs, traces
// no rays and uses no geometry.
//
// With MCGPU_REORDER the program calls optixReorder at two places, with a two-bit coherence
// hint: before the branch on the kind of interaction (0 Compton, 1 Rayleigh, 2 photoelectric
// absorption), and when an x ray that was not absorbed has left the voxels, before the image
// tally and the next history (3).
#include <optix.h>

#define MCGPU_STRUCTURES_ONLY
#include "MC-GPU_v1.5b.h"
#include "mcgpu_params.h"

#ifdef MCGPU_REORDER
#define MCGPU_REORDER_INTERACTION(interaction, history) optixReorder((interaction), 2)
#define MCGPU_REORDER_ESCAPE(history) optixReorder(3u, 2)
#endif

#include "MC-GPU_track_v1.5b.cu"

extern "C" {
__constant__ struct mcgpu_params params;
}

extern "C" __global__ void __raygen__track()
{
  track_particles_thread((int)optixGetLaunchIndex().x, &params);
}
