// Parameter structure of the device function track_particles_thread (MC-GPU_track_v1.5b.cu),
// the per-thread form of the kernel track_particles of MC-GPU v1.5b
// (https://github.com/DIDSR/VICTRE_MCGPU, revision 30b5e66cf5471101c6d584b5d1dbb11b9c242703).
// It gathers what the original kernel received as arguments, read from constant memory or
// copied to shared memory. A CUDA kernel reads it from constant memory; an OptiX ray
// generation program receives it as launch parameters. Include MC-GPU_v1.5b.h first.
#ifndef MCGPU_PARAMS_H_
#define MCGPU_PARAMS_H_

struct mcgpu_params
{
  // -- Arrays in the GPU global memory (arguments of the original kernel):
  unsigned long long int* image;
  ulonglong2* voxels_Edep;
  int* voxel_mat_dens;
  char* bitree;
  float2* mfp_Woodcock_table;
  float3* mfp_table_a;
  float3* mfp_table_b;
  struct rayleigh_struct* rayleigh_table;
  ulonglong2* materials_dose;            // NULL when the material dose tally is disabled
  int* seed_input_device;                // Receives the last seed of the thread with the largest number

  // -- Values of the current launch:
  int histories_per_thread;
  int num_threads;                       // Number of threads of the launch (blocks times threads per block)
  int seed_input;                        // Value of *seed_input_device when the launch starts

  // -- Data that the original kernel reads from constant memory:
  short int dose_ROI_x_min, dose_ROI_x_max, dose_ROI_y_min, dose_ROI_y_max, dose_ROI_z_min, dose_ROI_z_max;
  float density_LUT[MAX_MATERIALS];
  struct linear_interp mfp_table_data;
  struct voxel_struct voxel_data;
  struct source_energy_struct source_energy_data;

  // -- Data that the original kernel copies to shared memory, for the current projection:
  struct source_struct source_data;
  struct detector_struct detector_data;
  struct compton_struct compton_table;
};

#endif
