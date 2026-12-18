// Alternative tracking paths of MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU, revision
// 30b5e66cf5471101c6d584b5d1dbb11b9c242703). The environment selects how the x-ray tracks of
// a projection are simulated:
//   MCGPU_PTX=<file>        an OptiX ray generation program of the device module <file>
//                           (mcgpu_optix_device.cu, or mcgpu_hitmiss_device.cu with closest-hit
//                           and miss programs for the branch), one launch index per GPU thread;
//   MCGPU_CUDA_PARAMS=1     the CUDA kernel track_particles_params, which calls the same
//                           device function as the ray generation program;
//   neither                 the kernel track_particles of the original program.
// Include MC-GPU_v1.5b.h first.
#ifndef MCGPU_PATHS_H_
#define MCGPU_PATHS_H_

#include <stddef.h>
#include "mcgpu_params.h"

//! Name of the selected path: "cuda_original", "cuda", "raygen" or, for a module of mcgpu_hitmiss_device.cu, "hitmiss".
const char* mcgpu_path_name();

//! Prepare the selected path; with MCGPU_PTX this creates the OptiX pipeline. Call once after the device has been selected.
void mcgpu_path_init();

//! Start the tracking of one projection on the selected path and return true, or return false when the original kernel
//! is selected. "par" holds the device pointers and the data that do not change between projections; the function
//! completes it with the arguments and with the seed stored on the device. The launch is asynchronous.
bool mcgpu_path_launch(struct mcgpu_params* par, int num_blocks, int num_threads_per_block, int histories_per_thread,
                       const struct source_struct* source_data, const struct detector_struct* detector_data);

//! Release the OptiX pipeline, if one was created.
void mcgpu_path_finish();

//! Wall-clock time in seconds from an arbitrary origin.
double mcgpu_wall_time();

//! Print the number of 64-bit values, their sum and the FNV-1a hash of an integer tally array. With MCGPU_DUMP=<prefix>
//! in the environment the array is also written to the file <prefix>.<name>.<projection>.
void mcgpu_report_tally(const char* name, int projection, const void* data, size_t bytes);

#endif
