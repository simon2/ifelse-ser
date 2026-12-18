// Shared by the experiments in the subdirectories: error checks, device buffers, an OptiX
// pipeline made only of ray generation programs, and the timing protocol.
// It defines the OptiX function table, so include it from exactly one source file per program.
#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#if OPTIX_VERSION < 80000
#error "OptiX 8 or later is required for SER"
#endif

namespace bench {

inline void check(cudaError_t r, const char* label) {
    if (r != cudaSuccess)
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(r));
}
inline void check(OptixResult r, const char* label) {
    if (r != OPTIX_SUCCESS)
        throw std::runtime_error(std::string(label) + ": " + optixGetErrorName(r));
}
#define BENCH_CHECK(call) ::bench::check((call), #call)
#define BENCH_CHECK_LOG(call) do {                                \
    char log[8192] = {}; size_t len = sizeof(log);                \
    const OptixResult result = (call);                            \
    if (result != OPTIX_SUCCESS) {                                \
        log[sizeof(log)-1] = 0; std::cerr << log << '\n';          \
        ::bench::check(result, #call);                            \
    }                                                             \
} while (false)

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    size_t count = 0;
    explicit DeviceBuffer(size_t n) : count(n) {
        BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&data), std::max<size_t>(n, 1) * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    CUdeviceptr address() const { return reinterpret_cast<CUdeviceptr>(data); }
    size_t bytes() const { return count * sizeof(T); }
    void upload(const T* host) { BENCH_CHECK(cudaMemcpy(data, host, bytes(), cudaMemcpyHostToDevice)); }
    void download(T* host) const { BENCH_CHECK(cudaMemcpy(host, data, bytes(), cudaMemcpyDeviceToHost)); }
};

inline void print_device_line() {
    cudaDeviceProp gpu{};
    BENCH_CHECK(cudaGetDeviceProperties(&gpu, 0));
    int driver, runtime;
    BENCH_CHECK(cudaDriverGetVersion(&driver));
    BENCH_CHECK(cudaRuntimeGetVersion(&runtime));
    std::cerr << gpu.name << ", SM " << gpu.major << "." << gpu.minor
              << ", CUDA driver API " << driver << ", runtime " << runtime
              << ", OptiX headers " << OPTIX_VERSION << '\n';
}

// The registers a thread of an OptiX program may use. OptiX itself takes 128 and keeps what does
// not fit in memory; the environment variable MAX_REGISTERS sets another limit, up to 255.
inline int max_registers() {
    const char* limit = std::getenv("MAX_REGISTERS");
    return limit ? std::atoi(limit) : OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
}

// An OptiX pipeline whose only programs are ray generation entry points: no geometry, no
// acceleration structure, no rays. Every entry point reads the same launch parameter block.
class RaygenPipeline {
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    OptixDeviceContext ctx_{};
    OptixModule module_{};
    OptixPipeline pipeline_{};
    std::vector<OptixProgramGroup> groups_;
    std::vector<OptixShaderBindingTable> sbt_;
    Record* records_ = nullptr;
    size_t params_bytes_;

public:
    // module_path: PTX or OptiX IR file. entries: names of the __raygen__ functions.
    RaygenPipeline(const std::string& module_path, const std::vector<std::string>& entries,
                   size_t params_bytes, const char* params_name = "params")
        : groups_(entries.size()), sbt_(entries.size()), params_bytes_(params_bytes) {
        std::ifstream file(module_path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot open device module: " + module_path);
        const std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>{});
        BENCH_CHECK(optixInit());
        OptixDeviceContextOptions options{};
        BENCH_CHECK(optixDeviceContextCreate(nullptr, &options, &ctx_));
        unsigned flags = 0;
        BENCH_CHECK(optixDeviceContextGetProperty(ctx_, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,
                                                  &flags, sizeof flags));
        if (!(flags & OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_STANDARD))
            throw std::runtime_error("This device reports no hardware SER; select a SER-capable RTX GPU.");

        OptixPipelineCompileOptions pc{};
        pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pc.numAttributeValues = 2;
        pc.pipelineLaunchParamsVariableName = params_name;
#if OPTIX_VERSION >= 90100
        pc.pipelineLaunchParamsSizeInBytes = params_bytes;
#endif
        OptixModuleCompileOptions mc{};
        mc.maxRegisterCount = max_registers();
        mc.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        mc.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
        BENCH_CHECK_LOG(optixModuleCreate(ctx_, &mc, &pc, code.data(), code.size(), log, &len, &module_));

        std::vector<Record> host_records(entries.size());
        BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&records_), entries.size() * sizeof(Record)));
        for (size_t i = 0; i < entries.size(); ++i) {
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = module_;
            desc.raygen.entryFunctionName = entries[i].c_str();
            OptixProgramGroupOptions pg_options{};
            BENCH_CHECK_LOG(optixProgramGroupCreate(ctx_, &desc, 1, &pg_options, log, &len, &groups_[i]));
            BENCH_CHECK(optixSbtRecordPackHeader(groups_[i], &host_records[i]));
            sbt_[i] = OptixShaderBindingTable{};
            sbt_[i].raygenRecord = reinterpret_cast<CUdeviceptr>(records_) + i * sizeof(Record);
        }
        BENCH_CHECK(cudaMemcpy(records_, host_records.data(), host_records.size() * sizeof(Record),
                               cudaMemcpyHostToDevice));
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 0;
        BENCH_CHECK_LOG(optixPipelineCreate(ctx_, &pc, &link, groups_.data(),
                                            static_cast<unsigned>(groups_.size()), log, &len, &pipeline_));
        OptixStackSizes stack{};
        for (auto group : groups_)
            BENCH_CHECK(optixUtilAccumulateStackSizes(group, &stack, pipeline_));
        unsigned from_traversal, from_state, continuation;
        BENCH_CHECK(optixUtilComputeStackSizes(&stack, 0, 0, 0, &from_traversal, &from_state, &continuation));
        BENCH_CHECK(optixPipelineSetStackSize(pipeline_, from_traversal, from_state, continuation, 1));
    }
    RaygenPipeline(const RaygenPipeline&) = delete;
    RaygenPipeline& operator=(const RaygenPipeline&) = delete;
    // The device context, for a second pipeline of the same program to share.
    OptixDeviceContext context() const { return ctx_; }
    // One launch of entry point `entry` over n launch indices.
    void launch(size_t entry, CUdeviceptr params, unsigned n, cudaStream_t stream) const {
        BENCH_CHECK(optixLaunch(pipeline_, stream, params, params_bytes_, &sbt_[entry], n, 1, 1));
    }
    ~RaygenPipeline() {
        optixPipelineDestroy(pipeline_);
        for (auto g : groups_) optixProgramGroupDestroy(g);
        optixModuleDestroy(module_);
        optixDeviceContextDestroy(ctx_);
        cudaFree(records_);
    }
};

// One way of running the whole job once. All of its GPU work must be submitted to the stream
// that is passed to time_paths.
struct Path {
    std::string name;
    std::function<void()> launch;
};

// Median time per launch in milliseconds for every path. A sample brackets `batch` consecutive
// launches of one path with CUDA events on `stream`; the order of the paths rotates from
// trial to trial. `trials` must be odd.
inline std::vector<double> time_paths(const std::vector<Path>& paths, cudaStream_t stream,
                                      unsigned trials, unsigned batch, unsigned warmups = 5) {
    for (unsigned w = 0; w < warmups; ++w)
        for (const auto& path : paths) path.launch();
    BENCH_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    BENCH_CHECK(cudaEventCreate(&start));
    BENCH_CHECK(cudaEventCreate(&stop));
    std::vector<std::vector<float>> samples(paths.size());
    for (unsigned trial = 0; trial < trials; ++trial) {
        for (size_t offset = 0; offset < paths.size(); ++offset) {
            const size_t mode = (trial + offset) % paths.size();
            BENCH_CHECK(cudaEventRecord(start, stream));
            for (unsigned k = 0; k < batch; ++k) paths[mode].launch();
            BENCH_CHECK(cudaEventRecord(stop, stream));
            BENCH_CHECK(cudaEventSynchronize(stop));
            float ms;
            BENCH_CHECK(cudaEventElapsedTime(&ms, start, stop));
            samples[mode].push_back(ms / batch);
        }
    }
    BENCH_CHECK(cudaEventDestroy(start));
    BENCH_CHECK(cudaEventDestroy(stop));
    std::vector<double> medians;
    for (auto& s : samples) {
        std::sort(s.begin(), s.end());
        medians.push_back(s[s.size() / 2]);
    }
    return medians;
}

inline unsigned parse_unsigned(const char* s, unsigned long long lo, unsigned long long hi) {
    const std::string arg(s);
    if (arg.empty() || arg.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected an unsigned integer: " + arg);
    const auto value = std::stoull(arg);
    if (value < lo || value > hi) throw std::out_of_range("argument out of range: " + arg);
    return static_cast<unsigned>(value);
}

}  // namespace bench
