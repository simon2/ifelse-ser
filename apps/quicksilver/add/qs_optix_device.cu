// OptiX device module of Quicksilver: one ray generation program that tracks the particle of
// its launch index with Quicksilver's own CycleTrackingGuts. All source files that hold
// device functions are compiled into this one module.
// With QS_REORDER, CycleTrackingFunction calls optixReorder with the segment outcome
// (collision, facet crossing, census) as coherence hint before it branches on that outcome.
// With QS_HITMISS the branch on the segment outcome is turned into a ray. The particle is
// copied into the slot of its launch index, a collision sends the ray onto strip 0, a facet
// crossing onto strip 1 and the census past the strips, the threads are reordered by their hit
// objects, and the two closest-hit programs and the miss program do the work of the three
// cases on the slot.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <optix.h>

// An OptiX module cannot call printf; Quicksilver's device code only uses it for messages.
#define printf(...) ((void)0)

#ifdef QS_REORDER
#define QS_REORDER_HOOK(outcome) optixReorder(static_cast<unsigned>(outcome), 2)
#endif

#ifdef QS_HITMISS
#include "MC_Particle.hh"
#include "MC_Segment_Outcome.hh"
// Does the case of `outcome` through a ray and returns whether the particle is tracked on.
static __forceinline__ __device__ bool qs_segment_by_ray(MC_Particle& mc_particle, int particle_index,
                                                         MC_Segment_Outcome_type::Enum outcome);
#define QS_SEGMENT_EVENT_HOOK(outcome, keep) keep = qs_segment_by_ray(mc_particle, particle_index, outcome)
#endif

// With driver 620.70 an optimised module in which this function is inlined never finishes a
// launch; driver 615.71 runs it either way. The declaration keeps the function a call.
#include "MCT.hh"
__noinline__ HOST_DEVICE
MC_Nearest_Facet MCT_Nearest_Facet(
   MC_Particle *mc_particle,
   MC_Location &location,
   MC_Vector &coordinate,
   const DirectionCosine *direction_cosine,
   double distance_threshold,
   double current_best_distance,
   bool new_segment,
   MonteCarlo* monteCarlo);
HOST_DEVICE_END

#include "CycleTracking.cc"
#include "CollisionEvent.cc"
#include "MCT.cc"
#include "MC_Adjacent_Facet.cc"
#include "MC_Facet_Crossing_Event.cc"
#include "MC_Load_Particle.cc"
#include "MC_Location.cc"
#include "MC_RNG_State.cc"
#include "MC_Segment_Outcome.cc"
#include "MacroscopicCrossSection.cc"
#include "NuclearData.cc"
#include "ParticleVaultContainer.cc"
#include "SendQueue.cc"

// Launch parameters; the layout is repeated in qs_optix.cc.
struct QsParams
{
   MonteCarlo* monteCarlo;
   ParticleVault* processingVault;
   ParticleVault* processedVault;
   MC_Particle* slots;          // QS_HITMISS: one particle per launch index
   unsigned long long handle;   // QS_HITMISS: acceleration structure holding the strips
};

extern "C" {
__constant__ QsParams params;
}

#ifdef QS_HITMISS
#include "strips_device.h"

static __forceinline__ __device__ bool qs_segment_by_ray(MC_Particle& mc_particle, int particle_index,
                                                         MC_Segment_Outcome_type::Enum outcome)
{
   params.slots[particle_index] = mc_particle;
   unsigned keep = 0;
   const float3 origin = outcome == MC_Segment_Outcome_type::Census
                            ? strip_miss_origin()
                            : strip_origin(outcome == MC_Segment_Outcome_type::Collision ? 0u : 1u);
   optixTraverse(params.handle, STRIP_RAY(origin, 0), keep);
   optixReorder();
   optixInvoke(keep);
   mc_particle = params.slots[particle_index];
   return keep != 0;
}

static __forceinline__ __device__ unsigned qs_tally_index(int particle_index)
{
   return (particle_index) % params.monteCarlo->_tallies->GetNumBalanceReplications();
}

// The three cases of the switch in CycleTrackingFunction, each as the program of its ray.
extern "C" __global__ void __closesthit__collision()
{
   const int particle_index = static_cast<int>(optixGetLaunchIndex().x);
   MC_Particle& mc_particle = params.slots[particle_index];
   const bool keep = CollisionEvent(params.monteCarlo, mc_particle, qs_tally_index(particle_index))
                     == MC_Collision_Event_Return::Continue_Tracking;
   optixSetPayload_0(keep ? 1u : 0u);
}

extern "C" __global__ void __closesthit__facet()
{
   MonteCarlo* monteCarlo = params.monteCarlo;
   const int particle_index = static_cast<int>(optixGetLaunchIndex().x);
   MC_Particle& mc_particle = params.slots[particle_index];
   bool keep;
   MC_Tally_Event::Enum facet_crossing_type = MC_Facet_Crossing_Event(mc_particle, monteCarlo, particle_index, params.processingVault);
   if (facet_crossing_type == MC_Tally_Event::Facet_Crossing_Transit_Exit)
   {
      keep = true;
   }
   else if (facet_crossing_type == MC_Tally_Event::Facet_Crossing_Escape)
   {
      QS::atomicIncrement( monteCarlo->_tallies->_balanceTask[qs_tally_index(particle_index)]._escape);
      mc_particle.last_event = MC_Tally_Event::Facet_Crossing_Escape;
      mc_particle.species = -1;
      keep = false;
   }
   else if (facet_crossing_type == MC_Tally_Event::Facet_Crossing_Reflection)
   {
      MCT_Reflect_Particle(monteCarlo, mc_particle);
      keep = true;
   }
   else
   {
      keep = false;
   }
   optixSetPayload_0(keep ? 1u : 0u);
}

extern "C" __global__ void __miss__census()
{
   const int particle_index = static_cast<int>(optixGetLaunchIndex().x);
   params.processedVault->pushParticle(params.slots[particle_index]);
   QS::atomicIncrement( params.monteCarlo->_tallies->_balanceTask[qs_tally_index(particle_index)]._census);
   optixSetPayload_0(0u);
}
#endif

extern "C" __global__ void __raygen__track()
{
   CycleTrackingGuts(params.monteCarlo, static_cast<int>(optixGetLaunchIndex().x), params.processingVault, params.processedVault);
}
