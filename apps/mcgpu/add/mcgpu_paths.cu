// Alternative tracking paths of MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU, revision
// 30b5e66cf5471101c6d584b5d1dbb11b9c242703), see mcgpu_paths.h: a CUDA kernel and the launch
// of an OptiX ray generation program, both of which call track_particles_thread of
// MC-GPU_track_v1.5b.cu once per GPU thread, and two measurement helpers.
//
// A device module with closest-hit programs is one built from mcgpu_hitmiss_device.cu: its ray
// generation program hands the branch of the tracking function to closest-hit and miss
// programs by a ray. Such a module runs in a pipeline with the row of strips of
// ../common/strips.h and receives the structure mcgpu_hitmiss_params as launch parameters.
//
// A build with MCGPU_COUNT_EVENTS counts, in the kernel track_particles_params only, the
// interactions of each kind, the x rays that leave the voxels without being absorbed (or never
// enter them), the delta events of the Woodcock loop and the x rays that enter the voxels;
// mcgpu_path_finish prints the six counters.
#define MCGPU_STRUCTURES_ONLY
#include "MC-GPU_v1.5b.h"
#include "mcgpu_paths.h"

#ifdef MCGPU_COUNT_EVENTS
//! Event counters: Compton, Rayleigh and photoelectric interactions, escapes, delta events, x rays entering the voxels.
__device__ unsigned long long int mcgpu_event_count[6] = {0, 0, 0, 0, 0, 0};
#define MCGPU_REORDER_SOURCE() atomicAdd(&mcgpu_event_count[5], 1ull)
#define MCGPU_REORDER_INTERACTION(interaction, history) atomicAdd(&mcgpu_event_count[(interaction)], 1ull)
#define MCGPU_REORDER_ESCAPE(history) atomicAdd(&mcgpu_event_count[3], 1ull)
#define MCGPU_REORDER_WOODCOCK(delta_events) atomicAdd(&mcgpu_event_count[4], 1ull)
#endif

#include "MC-GPU_track_v1.5b.cu"

#include "harness.h"
#include "strips.h"
#include "mcgpu_hitmiss.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

//! Parameters of track_particles_params in the GPU constant memory.
__constant__ struct mcgpu_params mcgpu_params_CONST;

//! CUDA kernel with the grid layout of the original kernel track_particles: 1D blocks, one thread per sequence of histories.
__global__ void track_particles_params()
{
  track_particles_thread((int)(threadIdx.x + blockIdx.x*blockDim.x), &mcgpu_params_CONST);
}

namespace
{
  enum Path { CUDA_ORIGINAL, CUDA_PARAMS, RAYGEN, HITMISS };

  // True when the device module has closest-hit programs.
  bool module_has_hit_programs(const char* module_path)
  {
    std::ifstream file(module_path, std::ios::binary);
    const std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>{});
    return code.find("__closesthit__") != std::string::npos;
  }

  Path selected_path()
  {
    static const Path path = std::getenv("MCGPU_PTX") ? (module_has_hit_programs(std::getenv("MCGPU_PTX")) ? HITMISS : RAYGEN)
                                                      : (std::getenv("MCGPU_CUDA_PARAMS") ? CUDA_PARAMS : CUDA_ORIGINAL);
    return path;
  }

  // Created by mcgpu_path_init when the ray generation path is selected.
  bench::RaygenPipeline* pipeline = nullptr;
  struct mcgpu_params* device_params = nullptr;

  // Created by mcgpu_path_init when the path with closest-hit and miss programs is selected.
  bench::StripPipeline* strip_pipeline = nullptr;
  struct mcgpu_hitmiss_params* device_hitmiss_params = nullptr;

  // Address of a member of the launch parameters of the strip pipeline in the device memory.
  void* hitmiss_member(size_t offset)
  {
    return reinterpret_cast<char*>(device_hitmiss_params) + offset;
  }
}

const char* mcgpu_path_name()
{
  switch (selected_path())
  {
    case RAYGEN:      return "raygen";
    case HITMISS:     return "hitmiss";
    case CUDA_PARAMS: return "cuda";
    default:          return "cuda_original";
  }
}

void mcgpu_path_init()
{
  if ((selected_path() != RAYGEN && selected_path() != HITMISS) || pipeline || strip_pipeline)
    return;
  try
  {
    if (selected_path() == HITMISS)
    {
      // One strip and closest-hit program per kind of interaction, in the order of the branch numbers of the tracking function.
      strip_pipeline = new bench::StripPipeline(std::getenv("MCGPU_PTX"), {"__raygen__track"}, {"__miss__outside"},
                                                {"__closesthit__compton", "__closesthit__rayleigh", "__closesthit__photoelectric"},
                                                MCGPU_HITMISS_PAYLOAD_WORDS, sizeof(struct mcgpu_hitmiss_params));
      BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_hitmiss_params), sizeof(struct mcgpu_hitmiss_params)));
      const unsigned long long int strips = strip_pipeline->handle();
      BENCH_CHECK(cudaMemcpy(hitmiss_member(offsetof(struct mcgpu_hitmiss_params, strips)), &strips, sizeof strips, cudaMemcpyHostToDevice));
    }
    else
    {
      pipeline = new bench::RaygenPipeline(std::getenv("MCGPU_PTX"), {"__raygen__track"}, sizeof(struct mcgpu_params));
      BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_params), sizeof(struct mcgpu_params)));
    }
  }
  catch (const std::exception& e)
  {
    std::fprintf(stderr, "mcgpu_path_init: %s\n", e.what());
    std::exit(1);
  }
}

bool mcgpu_path_launch(struct mcgpu_params* par, int num_blocks, int num_threads_per_block, int histories_per_thread,
                       const struct source_struct* source_data, const struct detector_struct* detector_data)
{
  if (selected_path() == CUDA_ORIGINAL)
    return false;

  par->histories_per_thread = histories_per_thread;
  par->num_threads = num_blocks*num_threads_per_block;
  par->source_data = *source_data;
  par->detector_data = *detector_data;
  // The original kernel reads the seed from the device memory when it starts.
  checkCudaErrors(cudaMemcpy(&par->seed_input, par->seed_input_device, sizeof(int), cudaMemcpyDeviceToHost));

  if (selected_path() == RAYGEN || selected_path() == HITMISS)
  {
    try
    {
      if (selected_path() == HITMISS)
      {
        BENCH_CHECK(cudaMemcpy(hitmiss_member(offsetof(struct mcgpu_hitmiss_params, tracking)), par, sizeof(struct mcgpu_params), cudaMemcpyHostToDevice));
        strip_pipeline->launch(0, reinterpret_cast<CUdeviceptr>(device_hitmiss_params), static_cast<unsigned>(par->num_threads), nullptr);
      }
      else
      {
        BENCH_CHECK(cudaMemcpy(device_params, par, sizeof(struct mcgpu_params), cudaMemcpyHostToDevice));
        pipeline->launch(0, reinterpret_cast<CUdeviceptr>(device_params), static_cast<unsigned>(par->num_threads), nullptr);
      }
    }
    catch (const std::exception& e)
    {
      std::fprintf(stderr, "mcgpu_path_launch: %s\n", e.what());
      std::exit(1);
    }
  }
  else
  {
    checkCudaErrors(cudaMemcpyToSymbol(mcgpu_params_CONST, par, sizeof(struct mcgpu_params)));
    dim3 blocks(num_blocks, 1);
    dim3 threads(num_threads_per_block, 1);
    track_particles_params<<<blocks,threads>>>();
  }
  return true;
}

void mcgpu_path_finish()
{
#ifdef MCGPU_COUNT_EVENTS
  if (selected_path() == CUDA_PARAMS)
  {
    unsigned long long int count[6];
    checkCudaErrors(cudaMemcpyFromSymbol(count, mcgpu_event_count, sizeof count));
    std::printf("        ==> Event counts: Compton = %llu, Rayleigh = %llu, photoelectric = %llu, escaped = %llu, delta = %llu, entered = %llu\n",
                count[0], count[1], count[2], count[3], count[4], count[5]);
  }
#endif
  if (strip_pipeline)
  {
    delete strip_pipeline;
    strip_pipeline = nullptr;
    cudaFree(device_hitmiss_params);
    device_hitmiss_params = nullptr;
  }
  if (!pipeline)
    return;
  delete pipeline;
  pipeline = nullptr;
  cudaFree(device_params);
  device_params = nullptr;
}

double mcgpu_wall_time()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void mcgpu_report_tally(const char* name, int projection, const void* data, size_t bytes)
{
  const unsigned char* byte = static_cast<const unsigned char*>(data);
  unsigned long long hash = 14695981039346656037ULL;
  for (size_t i = 0; i < bytes; i++)
  {
    hash ^= byte[i];
    hash *= 1099511628211ULL;
  }
  const unsigned long long* value = static_cast<const unsigned long long*>(data);
  const size_t count = bytes/sizeof(unsigned long long);
  unsigned long long sum = 0;
  for (size_t i = 0; i < count; i++)
    sum += value[i];
  std::printf("        ==> Integer tally %s, projection %d: %zu values, sum = %llu, FNV-1a hash = %016llx\n", name, projection, count, sum, hash);

  if (const char* prefix = std::getenv("MCGPU_DUMP"))
  {
    const std::string file_name = std::string(prefix) + "." + name + "." + std::to_string(projection);
    std::FILE* file = std::fopen(file_name.c_str(), "wb");
    if (!file || std::fwrite(data, 1, bytes, file) != bytes || std::fclose(file) != 0)
    {
      std::fprintf(stderr, "mcgpu_report_tally: cannot write %s\n", file_name.c_str());
      std::exit(1);
    }
  }
}
