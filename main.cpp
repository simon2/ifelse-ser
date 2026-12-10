#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include "inputs.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#if OPTIX_VERSION < 80000
#error "OptiX 8 or later is required for SER"
#endif

void launch_cuda(Params, unsigned, cudaStream_t);

static void check(cudaError_t r, const char* label) {
    if (r != cudaSuccess)
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(r));
}
static void check(OptixResult r, const char* label) {
    if (r != OPTIX_SUCCESS)
        throw std::runtime_error(std::string(label) + ": " + optixGetErrorName(r));
}
#define CHECK(call) check((call), #call)
#define CHECK_LOG(call) do {                                      \
    char log[8192] = {}; size_t len = sizeof(log);                \
    const OptixResult result = (call);                            \
    if (result != OPTIX_SUCCESS) {                                \
        log[sizeof(log)-1] = 0; std::cerr << log << '\n';          \
        check(result, #call);                                     \
    }                                                             \
} while (false)

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) { CHECK(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    CUdeviceptr address() const { return reinterpret_cast<CUdeviceptr>(data); }
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };

class Raygen {
    OptixDeviceContext ctx_{};
    OptixModule module_{};
    OptixPipeline pipeline_{};
    std::array<OptixProgramGroup, 2> groups_{};
    DeviceBuffer<Record> records_{2};
    std::array<OptixShaderBindingTable, 2> sbt_{};

public:
    explicit Raygen(const char* ptx_path) {
        std::ifstream file(ptx_path, std::ios::binary);
        if (!file) throw std::runtime_error(std::string("Cannot open PTX: ") + ptx_path);
        const std::string ptx((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>{});
        CHECK(optixInit());
        OptixDeviceContextOptions options{};
        CHECK(optixDeviceContextCreate(nullptr, &options, &ctx_));
        unsigned flags = 0;
        CHECK(optixDeviceContextGetProperty(ctx_, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,
                                            &flags, sizeof flags));
        if (!(flags & OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_STANDARD))
            throw std::runtime_error("This device reports no hardware SER; select a SER-capable RTX GPU.");

        OptixPipelineCompileOptions pc{};
        pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pc.numAttributeValues = 2;
        pc.pipelineLaunchParamsVariableName = "params";
#if OPTIX_VERSION >= 90100
        pc.pipelineLaunchParamsSizeInBytes = sizeof(Params);
#endif
        OptixModuleCompileOptions mc{};
        mc.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        mc.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
        CHECK_LOG(optixModuleCreate(ctx_, &mc, &pc, ptx.data(), ptx.size(), log, &len, &module_));
        const char* entries[] = {"__raygen__plain", "__raygen__ser"};
        std::array<Record, 2> host_records{};
        for (size_t i = 0; i < groups_.size(); ++i) {
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = module_;
            desc.raygen.entryFunctionName = entries[i];
            OptixProgramGroupOptions pg_options{};
            CHECK_LOG(optixProgramGroupCreate(ctx_, &desc, 1, &pg_options, log, &len, &groups_[i]));
            CHECK(optixSbtRecordPackHeader(groups_[i], &host_records[i]));
            sbt_[i].raygenRecord = records_.address() + i * sizeof(Record);
        }
        CHECK(cudaMemcpy(records_.data, host_records.data(), sizeof(host_records), cudaMemcpyHostToDevice));
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 0;
        CHECK_LOG(optixPipelineCreate(ctx_, &pc, &link, groups_.data(), groups_.size(), log, &len, &pipeline_));
        OptixStackSizes stack{};
        for (auto group : groups_)
            CHECK(optixUtilAccumulateStackSizes(group, &stack, pipeline_));
        unsigned from_traversal, from_state, continuation;
        CHECK(optixUtilComputeStackSizes(&stack, 0, 0, 0, &from_traversal, &from_state, &continuation));
        CHECK(optixPipelineSetStackSize(pipeline_, from_traversal, from_state, continuation, 1));
    }
    void launch(unsigned mode, CUdeviceptr params, unsigned n, cudaStream_t stream) {
        CHECK(optixLaunch(pipeline_, stream, params, sizeof(Params), &sbt_[mode], n, 1, 1));
    }
    ~Raygen() {
        optixPipelineDestroy(pipeline_);
        for (auto g : groups_) optixProgramGroupDestroy(g);
        optixModuleDestroy(module_);
        optixDeviceContextDestroy(ctx_);
    }
};

static unsigned parse_unsigned(const char* s, unsigned lo, unsigned hi) {
    const std::string arg(s);
    if (arg.empty() || arg.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected an unsigned integer: " + arg);
    const auto value = std::stoull(arg);
    if (value < lo || value > hi) throw std::out_of_range("argument out of range: " + arg);
    return static_cast<unsigned>(value);
}

static double median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];  // number of timed trials is odd
}

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "Usage: ./ifelse_bench raygen.ptx N ROUNDS {grouped|alternating|shuffled} TRIALS\n";
        return 2;
    }
    const unsigned n = parse_unsigned(argv[2], 64, 1u << 24);
    const unsigned rounds = parse_unsigned(argv[3], 0, 65536);
    const unsigned trials = parse_unsigned(argv[5], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");
    const auto input = make_input(n, argv[4]);
    std::vector<Word> reference(n), poison(n), actual(n);
    for (unsigned i = 0; i < n; ++i) {
        reference[i] = branch_work(input[i], take_a(input[i]), rounds);
        poison[i] = ~reference[i];
    }

    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(nullptr));   // establish CUDA's primary context
    cudaDeviceProp gpu{};
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    int driver, runtime;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::cerr << gpu.name << ", SM " << gpu.major << "." << gpu.minor
              << ", CUDA driver API " << driver << ", runtime " << runtime
              << ", OptiX headers " << OPTIX_VERSION << '\n';

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    Raygen optix(argv[1]);
    DeviceBuffer<Word> src(n), dst(n);
    DeviceBuffer<Params> parameters(1);
    Params p{src.data, dst.data, rounds};
    const size_t bytes = size_t(n) * sizeof(Word);
    CHECK(cudaMemcpyAsync(src.data, input.data(), bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(parameters.data, &p, sizeof p, cudaMemcpyHostToDevice, stream));
    const char* names[] = {"cuda", "raygen_plain", "raygen_ser"};
    auto launch = [&](unsigned mode) {
        if (mode == 0) {
            launch_cuda(p, n, stream);
            CHECK(cudaGetLastError());
        } else {
            optix.launch(mode - 1, parameters.address(), n, stream);
        }
    };
    for (unsigned mode = 0; mode < 3; ++mode) {
        CHECK(cudaMemcpyAsync(dst.data, poison.data(), bytes, cudaMemcpyHostToDevice, stream));
        launch(mode);
        CHECK(cudaMemcpyAsync(actual.data(), dst.data, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        const auto bad = std::mismatch(reference.begin(), reference.end(), actual.begin());
        if (bad.first != reference.end())
            throw std::runtime_error(std::string(names[mode]) + " output mismatch at index "
                                     + std::to_string(bad.first - reference.begin()));
    }

    for (unsigned warm = 0; warm < 5; ++warm)
        for (unsigned mode = 0; mode < 3; ++mode) launch(mode);
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::array<std::vector<float>, 3> samples;
    constexpr unsigned batch = 8;
    for (unsigned trial = 0; trial < trials; ++trial) {
        for (unsigned offset = 0; offset < 3; ++offset) {
            const unsigned mode = (trial + offset) % 3;
            CHECK(cudaEventRecord(start, stream));
            for (unsigned k = 0; k < batch; ++k) launch(mode);
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            samples[mode].push_back(ms / batch);
        }
    }

    const double cuda_ms = median(samples[0]);
    const double plain_ms = median(samples[1]);
    const double ser_ms = median(samples[2]);
    std::cout << std::setprecision(8)
              << "n,rounds,layout,trials,cuda_ms,raygen_plain_ms,raygen_ser_ms,plain_over_ser,cuda_over_ser\n"
              << n << ',' << rounds << ',' << argv[4] << ',' << trials << ',' << cuda_ms << ','
              << plain_ms << ',' << ser_ms << ',' << plain_ms / ser_ms << ',' << cuda_ms / ser_ms << '\n';
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
