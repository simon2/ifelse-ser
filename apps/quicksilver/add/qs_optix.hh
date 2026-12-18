// Runs Quicksilver's particle tracking through an OptiX ray generation program instead of
// its CUDA kernel. The device module is the file named by the environment variable QS_PTX;
// without that variable the CUDA kernel is used as in the original program.
#ifndef QS_OPTIX_HH
#define QS_OPTIX_HH

class MonteCarlo;
class ParticleVault;

namespace qs_optix
{
   bool enabled();
   // Tracks particles 0 .. numParticles-1 of processingVault, one per launch index.
   void launch(MonteCarlo* monteCarlo, int numParticles, ParticleVault* processingVault, ParticleVault* processedVault);
}

#endif
