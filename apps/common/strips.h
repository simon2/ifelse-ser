// An OptiX pipeline for experiments that turn a branch into a ray. The scene is a row of unit
// squares ("strips"): strip k is [k, k+1] x [0, 1] in the plane z = 0 and has its own
// closest-hit program. A ray that falls straight down onto strip k runs that program, a ray
// that falls past the row runs a miss program; see strips_device.h for the rays.
// Include after harness.h.
#pragma once
#include "harness.h"

namespace bench {

class StripPipeline {
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    OptixDeviceContext ctx_{};
    OptixModule module_{};
    OptixPipeline pipeline_{};
    std::vector<OptixProgramGroup> groups_;
    std::vector<OptixShaderBindingTable> sbt_;
    Record* records_ = nullptr;
    float* vertices_ = nullptr;
    unsigned* sbt_index_ = nullptr;
    void* gas_ = nullptr;
    OptixTraversableHandle handle_ = 0;
    size_t params_bytes_;
    bool owns_context_;

    void build_scene(unsigned strips) {
        // Two triangles per strip; both carry the strip number as their SBT index.
        std::vector<float> v;
        std::vector<unsigned> index;
        for (unsigned k = 0; k < strips; ++k) {
            const float x0 = static_cast<float>(k), x1 = static_cast<float>(k + 1);
            const float quad[18] = {x0, 0, 0, x1, 0, 0, x1, 1, 0, x0, 0, 0, x1, 1, 0, x0, 1, 0};
            v.insert(v.end(), quad, quad + 18);
            index.push_back(k);
            index.push_back(k);
        }
        BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&vertices_), v.size() * sizeof(float)));
        BENCH_CHECK(cudaMemcpy(vertices_, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&sbt_index_), index.size() * sizeof(unsigned)));
        BENCH_CHECK(cudaMemcpy(sbt_index_, index.data(), index.size() * sizeof(unsigned), cudaMemcpyHostToDevice));

        const std::vector<unsigned> flags(strips, OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT);
        const CUdeviceptr vertex_buffer = reinterpret_cast<CUdeviceptr>(vertices_);
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexBuffers = &vertex_buffer;
        input.triangleArray.numVertices = static_cast<unsigned>(v.size() / 3);
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        input.triangleArray.flags = flags.data();
        input.triangleArray.numSbtRecords = strips;
        input.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(sbt_index_);
        input.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(unsigned);
        input.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(unsigned);

        OptixAccelBuildOptions options{};
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        BENCH_CHECK(optixAccelComputeMemoryUsage(ctx_, &options, &input, 1, &sizes));
        void* temp = nullptr;
        BENCH_CHECK(cudaMalloc(&temp, sizes.tempSizeInBytes));
        BENCH_CHECK(cudaMalloc(&gas_, sizes.outputSizeInBytes));
        BENCH_CHECK(optixAccelBuild(ctx_, nullptr, &options, &input, 1, reinterpret_cast<CUdeviceptr>(temp),
                                    sizes.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(gas_),
                                    sizes.outputSizeInBytes, &handle_, nullptr, 0));
        BENCH_CHECK(cudaDeviceSynchronize());
        BENCH_CHECK(cudaFree(temp));
    }

public:
    // `closest_hits` names the program of every strip, so its length is the number of strips.
    // Rays select a miss program by its position in `misses`. All programs read the launch
    // parameter block `params_name` and share `payload_values` payload words. A program that
    // has another pipeline passes that pipeline's device context as `shared_context` and must
    // destroy this pipeline first; Nsight Compute profiles the launches of one context only.
    StripPipeline(const std::string& module_path, const std::vector<std::string>& raygens,
                  const std::vector<std::string>& misses, const std::vector<std::string>& closest_hits,
                  unsigned payload_values, size_t params_bytes, OptixDeviceContext shared_context = nullptr,
                  const char* params_name = "params")
        : ctx_(shared_context), params_bytes_(params_bytes), owns_context_(shared_context == nullptr) {
        if (misses.empty() || closest_hits.empty())
            throw std::invalid_argument("a strip pipeline needs a miss program and a strip");
        std::ifstream file(module_path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot open device module: " + module_path);
        const std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>{});
        if (owns_context_) {
            BENCH_CHECK(optixInit());
            OptixDeviceContextOptions context_options{};
            BENCH_CHECK(optixDeviceContextCreate(nullptr, &context_options, &ctx_));
        }
        unsigned ser = 0;
        BENCH_CHECK(optixDeviceContextGetProperty(ctx_, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,
                                                  &ser, sizeof ser));
        if (!(ser & OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_STANDARD))
            throw std::runtime_error("This device reports no hardware SER; select a SER-capable RTX GPU.");
        const unsigned strips = static_cast<unsigned>(closest_hits.size());
        build_scene(strips);

        OptixPipelineCompileOptions pc{};
        pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pc.numPayloadValues = static_cast<int>(payload_values);
        pc.numAttributeValues = 2;
        pc.pipelineLaunchParamsVariableName = params_name;
        pc.usesPrimitiveTypeFlags = static_cast<unsigned>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
#if OPTIX_VERSION >= 90100
        pc.pipelineLaunchParamsSizeInBytes = params_bytes;
#endif
        OptixModuleCompileOptions mc{};
        mc.maxRegisterCount = max_registers();
        mc.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        mc.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
        BENCH_CHECK_LOG(optixModuleCreate(ctx_, &mc, &pc, code.data(), code.size(), log, &len, &module_));

        // Program groups and records in this order: ray generation entries, miss, strips.
        std::vector<std::string> names = raygens;
        names.insert(names.end(), misses.begin(), misses.end());
        names.insert(names.end(), closest_hits.begin(), closest_hits.end());
        const size_t first_miss = raygens.size(), first_hit = raygens.size() + misses.size();
        groups_.resize(names.size());
        std::vector<Record> host_records(names.size());
        for (size_t g = 0; g < names.size(); ++g) {
            OptixProgramGroupDesc desc{};
            if (g < first_miss) {
                desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
                desc.raygen.module = module_;
                desc.raygen.entryFunctionName = names[g].c_str();
            } else if (g < first_hit) {
                desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
                desc.miss.module = module_;
                desc.miss.entryFunctionName = names[g].c_str();
            } else {
                desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                desc.hitgroup.moduleCH = module_;
                desc.hitgroup.entryFunctionNameCH = names[g].c_str();
            }
            OptixProgramGroupOptions group_options{};
            BENCH_CHECK_LOG(optixProgramGroupCreate(ctx_, &desc, 1, &group_options, log, &len, &groups_[g]));
            BENCH_CHECK(optixSbtRecordPackHeader(groups_[g], &host_records[g]));
        }
        BENCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&records_), names.size() * sizeof(Record)));
        BENCH_CHECK(cudaMemcpy(records_, host_records.data(), names.size() * sizeof(Record), cudaMemcpyHostToDevice));
        const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(records_);
        sbt_.resize(raygens.size());
        for (size_t r = 0; r < raygens.size(); ++r) {
            sbt_[r] = OptixShaderBindingTable{};
            sbt_[r].raygenRecord = base + r * sizeof(Record);
            sbt_[r].missRecordBase = base + first_miss * sizeof(Record);
            sbt_[r].missRecordStrideInBytes = sizeof(Record);
            sbt_[r].missRecordCount = static_cast<unsigned>(misses.size());
            sbt_[r].hitgroupRecordBase = base + first_hit * sizeof(Record);
            sbt_[r].hitgroupRecordStrideInBytes = sizeof(Record);
            sbt_[r].hitgroupRecordCount = strips;
        }

        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        BENCH_CHECK_LOG(optixPipelineCreate(ctx_, &pc, &link, groups_.data(), static_cast<unsigned>(groups_.size()),
                                            log, &len, &pipeline_));
        OptixStackSizes stack{};
        for (auto group : groups_)
            BENCH_CHECK(optixUtilAccumulateStackSizes(group, &stack, pipeline_));
        unsigned from_traversal, from_state, continuation;
        BENCH_CHECK(optixUtilComputeStackSizes(&stack, 1, 0, 0, &from_traversal, &from_state, &continuation));
        BENCH_CHECK(optixPipelineSetStackSize(pipeline_, from_traversal, from_state, continuation, 1));
    }
    StripPipeline(const StripPipeline&) = delete;
    StripPipeline& operator=(const StripPipeline&) = delete;
    OptixTraversableHandle handle() const { return handle_; }
    void launch(size_t entry, CUdeviceptr params, unsigned n, cudaStream_t stream) const {
        BENCH_CHECK(optixLaunch(pipeline_, stream, params, params_bytes_, &sbt_[entry], n, 1, 1));
    }
    ~StripPipeline() {
        optixPipelineDestroy(pipeline_);
        for (auto g : groups_) optixProgramGroupDestroy(g);
        optixModuleDestroy(module_);
        if (owns_context_) optixDeviceContextDestroy(ctx_);
        cudaFree(records_); cudaFree(vertices_); cudaFree(sbt_index_); cudaFree(gas_);
    }
};

}  // namespace bench
