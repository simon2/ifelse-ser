// OptiX device module of MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU, revision
// 30b5e66cf5471101c6d584b5d1dbb11b9c242703) in which the branch on what happens to an x ray
// after the Woodcock loop is a ray. The scene is the row of strips of ../common/strips.h and
// has nothing to do with the geometry of the simulation: voxels and detector are handled by
// the arithmetic of the original code.
//
// The ray generation program runs track_particles_thread of MC-GPU_track_v1.5b.cu built with
// MCGPU_BRANCH_PROGRAMS, which keeps the loop over the histories, the source and the Woodcock
// loop. At the branch it sends one ray, and the program that the ray reaches does the work:
//   branch 0, strip 0, __closesthit__compton         Compton interaction and its dose tally
//   branch 1, strip 1, __closesthit__rayleigh        Rayleigh interaction
//   branch 2, strip 2, __closesthit__photoelectric   photoelectric absorption and its dose tally
//   branch 3, no strip, __miss__outside              image tally of an x ray that is outside the
//                                                    voxels (it escaped or never entered them)
// The programs hold the statements of the corresponding branches of track_particles_thread and
// call the same sampling and tally functions.
//
// The track state travels in the ray payload, MCGPU_HITMISS_PAYLOAD_WORDS words. "in": read by
// the named programs; "out": written by the named programs and read back by the ray generation
// program, which gets the value it sent when the program did not write the word.
//   0-2    direction                      in: all but photoelectric; out: Compton, Rayleigh
//   3      energy                         in: all; out: Compton
//   4-5    seed of the random numbers     in, out: Compton, Rayleigh, outside
//   6      index of the energy bin        in: Rayleigh, outside; out: Compton, photoelectric
//   7      Woodcock mean free path        out: Compton
//   8      material_old                   out: Compton
//   9      scatter_state                  in: Compton, Rayleigh, outside; out: Compton, Rayleigh
//   10-12  branches 0 to 2: material, voxel coordinates x and y (16 bits each), voxel
//          coordinate z; branch 3: position        in
//
// The ray generation program traverses with optixTraverse, calls optixReorder() without
// coherence hint, which regroups the threads by the program their ray reached, and then runs
// that program with optixInvoke.
#include <optix.h>

#define MCGPU_STRUCTURES_ONLY
#include "MC-GPU_v1.5b.h"
#include "mcgpu_hitmiss.h"
#include "strips_device.h"

extern "C" {
__constant__ struct mcgpu_hitmiss_params params;
}

//! Send the ray of branch "branch" with the track state as payload, run the program it reaches and store the state that the program returns.
static __forceinline__ __device__ void branch_programs(unsigned int branch, const float3* position, float3* direction, float* energy, int2* seed, int* index,
                                                       float* mfp_Woodcock, int* material_old, signed char* scatter_state, const int* material0, const short3* voxel_coord)
{
  unsigned int p0 = __float_as_uint(direction->x), p1 = __float_as_uint(direction->y), p2 = __float_as_uint(direction->z);
  unsigned int p3 = __float_as_uint(*energy);
  unsigned int p4 = (unsigned int)seed->x, p5 = (unsigned int)seed->y;
  unsigned int p6 = (unsigned int)*index;
  unsigned int p7 = __float_as_uint(*mfp_Woodcock);
  unsigned int p8 = (unsigned int)*material_old;
  unsigned int p9 = (unsigned int)(int)*scatter_state;
  unsigned int p10, p11, p12;
  float3 origin;
  if (branch<3u)
  {
    // -- Real interaction: the ray falls onto the strip of its kind. Material and voxel are defined only inside the voxels.
    p10 = (unsigned int)*material0;
    p11 = (unsigned int)(unsigned short)voxel_coord->x | ((unsigned int)(unsigned short)voxel_coord->y << 16);
    p12 = (unsigned int)(unsigned short)voxel_coord->z;
    origin = strip_origin(branch, 0.25f);
  }
  else
  {
    // -- X ray outside the voxels: the ray falls past the strips.
    p10 = __float_as_uint(position->x);
    p11 = __float_as_uint(position->y);
    p12 = __float_as_uint(position->z);
    origin = strip_miss_origin();
  }

  optixTraverse((OptixTraversableHandle)params.strips, STRIP_RAY(origin, 0), p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12);
  optixReorder();
  optixInvoke(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12);

  direction->x = __uint_as_float(p0);
  direction->y = __uint_as_float(p1);
  direction->z = __uint_as_float(p2);
  *energy = __uint_as_float(p3);
  seed->x = (int)p4;
  seed->y = (int)p5;
  *index = (int)p6;
  *mfp_Woodcock = __uint_as_float(p7);
  *material_old = (int)p8;
  *scatter_state = (signed char)(int)p9;
}

#define MCGPU_BRANCH_PROGRAMS(branch, position, direction, energy, seed, index, mfp_Woodcock, material_old, scatter_state, material0, voxel_coord) \
  branch_programs((branch), (position), (direction), (energy), (seed), (index), (mfp_Woodcock), (material_old), (scatter_state), (material0), (voxel_coord))

#include "MC-GPU_track_v1.5b.cu"


// -- Track state in the payload of the current ray:

static __forceinline__ __device__ float3 payload_direction()
{
  return make_float3(__uint_as_float(optixGetPayload_0()), __uint_as_float(optixGetPayload_1()), __uint_as_float(optixGetPayload_2()));
}

static __forceinline__ __device__ void set_payload_direction(const float3& direction)
{
  optixSetPayload_0(__float_as_uint(direction.x));
  optixSetPayload_1(__float_as_uint(direction.y));
  optixSetPayload_2(__float_as_uint(direction.z));
}

static __forceinline__ __device__ float payload_energy()
{
  return __uint_as_float(optixGetPayload_3());
}

static __forceinline__ __device__ int2 payload_seed()
{
  int2 seed;
  seed.x = (int)optixGetPayload_4();
  seed.y = (int)optixGetPayload_5();
  return seed;
}

static __forceinline__ __device__ void set_payload_seed(const int2& seed)
{
  optixSetPayload_4((unsigned int)seed.x);
  optixSetPayload_5((unsigned int)seed.y);
}

static __forceinline__ __device__ int payload_material()
{
  return (int)optixGetPayload_10();
}

//! The dose tally that follows the interaction in track_particles_thread; "randno" holds the negative of the energy deposited by the interaction.
static __forceinline__ __device__ void tally_deposited_energy(float randno, int material0, struct mcgpu_params* par)
{
  //  -- Tally the dose deposited in Compton and photoelectric interactions:
  if (randno<-0.001f)
  {
    float Edep = -1.0f*randno;   // If any energy was deposited, this variable will temporarily store the negative value of Edep.

    //  -- Tally the dose deposited in the current material, if enabled (ie, array allocated and not null):
    if (par->materials_dose!=NULL)
      tally_materials_dose(&Edep, &material0, par->materials_dose);    // !!tally_materials_dose!!

    //  -- Tally the energy deposited in the current voxel, if enabled (tally disabled when dose_ROI_x_max_CONST is negative). DOSE TALLY
    if (par->dose_ROI_x_max > -1)
    {
      short3 voxel_coord;
      voxel_coord.x = (short)(unsigned short)(optixGetPayload_11() & 0xffffu);
      voxel_coord.y = (short)(unsigned short)(optixGetPayload_11() >> 16);
      voxel_coord.z = (short)(unsigned short)optixGetPayload_12();
      tally_voxel_energy_deposition(&Edep, &voxel_coord, par->voxels_Edep, par);
    }
  }
}


//! Branch 0: Compton interaction.
extern "C" __global__ void __closesthit__compton()
{
  struct mcgpu_params* par = &params.tracking;
  float3 direction = payload_direction();
  float energy = payload_energy();
  int2 seed = payload_seed();
  int material0 = payload_material();
  float randno;

  //  -- Sample new direction and energy:
  double costh_Compton;
  randno = energy;     // Save temporal copy of the particle energy. DOSE TALLY

  GCOa(&energy, &costh_Compton, &material0, &seed, &par->compton_table);
  rotate_double(&direction, costh_Compton, /*phi=2*pi*PRN=*/ 6.28318530717958647693*ranecu_double(&seed));

  randno = energy - randno;   // Save temporal copy of the negative of the energy lost in the interaction.  DOSE TALLY

  // -- Find the new energy interval:
  int index = __float2int_rd((energy-par->mfp_table_data.e0)*par->mfp_table_data.ide);  // Using CUDA function to convert float to integer rounding down (towards minus infinite)

  if (index>-1)  // 'index' will be negative only when the energy is below the tabulated minimum energy: particle will be then absorbed (rejected) after tallying the dose.
  {
    // -- Get the Woodcock MFP for the new energy (energy above minimum cutoff):
    float2 mfp_Woodcock_read = par->mfp_Woodcock_table[index];   // Read the 2 parameters for the linear interpolation in a single read from global memory
    optixSetPayload_7(__float_as_uint(mfp_Woodcock_read.x + energy * mfp_Woodcock_read.y));   // Interpolated minimum MFP

    optixSetPayload_8((unsigned int)(-2));    // material_old: set an impossible material to force an update of the MFPs data for the nex energy interval

    // -- Update scatter state: 1 for a Compton scattered particle, 3 for a multi-scattered particle
    optixSetPayload_9((optixGetPayload_9()==0u) ? 1u : 3u);
  }

  tally_deposited_energy(randno, material0, par);

  set_payload_direction(direction);
  optixSetPayload_3(__float_as_uint(energy));
  set_payload_seed(seed);
  optixSetPayload_6((unsigned int)index);
}


//! Branch 1: Rayleigh interaction.
extern "C" __global__ void __closesthit__rayleigh()
{
  struct mcgpu_params* par = &params.tracking;
  float3 direction = payload_direction();
  float energy = payload_energy();
  int2 seed = payload_seed();
  int index = (int)optixGetPayload_6();
  int material0 = payload_material();

  //  -- Sample angular deflection:
  double costh_Rayleigh;
  float pmax_current = par->rayleigh_table->pmax[(index+1)*MAX_MATERIALS+material0];   // Get max (ie, value for next bin?) cumul prob square form factor for Rayleigh sampling

  GRAa(&energy, &costh_Rayleigh, &material0, &pmax_current, &seed, par->rayleigh_table);
  rotate_double(&direction, costh_Rayleigh, /*phi=2*pi*PRN=*/ 6.28318530717958647693*ranecu_double(&seed));

  // -- Update scatter state: 2 for a Rayleigh scattered particle, 3 for a multi-scattered particle
  optixSetPayload_9((optixGetPayload_9()==0u) ? 2u : 3u);

  set_payload_direction(direction);
  set_payload_seed(seed);
}


//! Branch 2: photoelectric interaction (or pair production). The x ray is absorbed.
extern "C" __global__ void __closesthit__photoelectric()
{
  float randno = -payload_energy();   // Save temporal copy of the (negative) energy deposited in the interaction.
  optixSetPayload_6((unsigned int)(-11));   // A negative "index" marks that the particle was absorved and that it will never arrive at the detector.

  tally_deposited_energy(randno, payload_material(), &params.tracking);
}


//! Branch 3: the x ray is outside the voxels and was not absorbed. Check if it will arrive at the detector and tally its energy.
extern "C" __global__ void __miss__outside()
{
  struct mcgpu_params* par = &params.tracking;
  if ((int)optixGetPayload_6()>-1)
  {
    float3 position = make_float3(__uint_as_float(optixGetPayload_10()), __uint_as_float(optixGetPayload_11()), __uint_as_float(optixGetPayload_12()));
    float3 direction = payload_direction();
    float energy = payload_energy();
    int2 seed = payload_seed();
    signed char scatter_state = (signed char)(int)optixGetPayload_9();

    tally_image(&energy, &position, &direction, &scatter_state, par->image, &par->source_data, &par->detector_data, &seed);

    set_payload_seed(seed);
  }
}


extern "C" __global__ void __raygen__track()
{
  track_particles_thread((int)optixGetLaunchIndex().x, &params.tracking);
}
