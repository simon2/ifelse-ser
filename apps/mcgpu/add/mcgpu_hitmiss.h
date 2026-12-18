// Launch parameters and payload size of the OptiX device module mcgpu_hitmiss_device.cu of
// MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU, revision
// 30b5e66cf5471101c6d584b5d1dbb11b9c242703), shared by the module and by the host code that
// launches it (mcgpu_paths.cu). Include MC-GPU_v1.5b.h first.
#ifndef MCGPU_HITMISS_H_
#define MCGPU_HITMISS_H_

#include "mcgpu_params.h"

struct mcgpu_hitmiss_params
{
  struct mcgpu_params tracking;      // Parameters of track_particles_thread
  unsigned long long int strips;     // Traversable handle of the row of strips (../common/strips.h)
};

//! Number of 32-bit payload words of the rays; mcgpu_hitmiss_device.cu lists their contents.
#define MCGPU_HITMISS_PAYLOAD_WORDS 13

#endif
