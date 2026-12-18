#include "harness.h"
#include "strips.h"
#include "qs_optix.hh"
#include "MC_Particle.hh"

#include <cstdlib>

namespace
{
   // Launch parameters; the layout is repeated in qs_optix_device.cu.
   struct QsParams
   {
      MonteCarlo* monteCarlo;
      ParticleVault* processingVault;
      ParticleVault* processedVault;
      MC_Particle* slots;
      unsigned long long handle;
   };

   // Created at the first launch and kept until the process ends. A module that holds the
   // closest-hit programs of the segment outcomes gets the pipeline with the strips and one
   // particle slot per launch index, any other module the pipeline without geometry.
   bench::RaygenPipeline* pipeline = nullptr;
   bench::StripPipeline* strips = nullptr;
   QsParams* deviceParams = nullptr;
   MC_Particle* slots = nullptr;
   int slotCapacity = 0;
}

bool qs_optix::enabled()
{
   static const bool on = std::getenv("QS_PTX") != nullptr;
   return on;
}

void qs_optix::launch(MonteCarlo* monteCarlo, int numParticles, ParticleVault* processingVault, ParticleVault* processedVault)
{
   try
   {
      if (!pipeline && !strips)
      {
         const std::string path = std::getenv("QS_PTX");
         std::ifstream file(path, std::ios::binary);
         const std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>{});
         if (code.find("__closesthit__collision") != std::string::npos)
            strips = new bench::StripPipeline(path, {"__raygen__track"}, {"__miss__census"},
                                              {"__closesthit__collision", "__closesthit__facet"}, 1, sizeof(QsParams));
         else
            pipeline = new bench::RaygenPipeline(path, {"__raygen__track"}, sizeof(QsParams));
         BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceParams), sizeof(QsParams)));
      }
      if (strips && numParticles > slotCapacity)
      {
         BENCH_CHECK(cudaFree(slots));
         BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&slots), static_cast<size_t>(numParticles) * sizeof(MC_Particle)));
         slotCapacity = numParticles;
      }
      const QsParams p{monteCarlo, processingVault, processedVault, slots, strips ? strips->handle() : 0};
      BENCH_CHECK(cudaMemcpy(deviceParams, &p, sizeof p, cudaMemcpyHostToDevice));
      const CUdeviceptr launchParams = reinterpret_cast<CUdeviceptr>(deviceParams);
      if (strips) strips->launch(0, launchParams, static_cast<unsigned>(numParticles), nullptr);
      else pipeline->launch(0, launchParams, static_cast<unsigned>(numParticles), nullptr);
   }
   catch (const std::exception& e)
   {
      std::fprintf(stderr, "qs_optix: %s\n", e.what());
      std::exit(1);
   }
}
