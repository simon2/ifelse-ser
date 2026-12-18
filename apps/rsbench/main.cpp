#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "rs_data.h"

#include <chrono>
#include <iomanip>
#include <memory>
#include <numeric>

int main(int argc, char** argv) try {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: ./rs_bench raygen.ptx {small|large} LOOKUPS BLOCK TRIALS [hitmiss.ptx]\n"
                     "  small / large  Hoogenboom-Martin reactor model with 68 / 355 nuclides\n"
                     "  LOOKUPS        cross-section lookups per launch (RSBench default: 10200000)\n"
                     "  BLOCK          threads per block of the CUDA lookup kernels (RSBench baseline: 256)\n"
                     "  hitmiss.ptx    if given, the path that turns the branch on the material into a ray runs too\n";
        return 2;
    }
    const bool hit_or_miss = argc == 7;
    const std::string model = argv[2];
    if (model != "small" && model != "large") throw std::invalid_argument("model must be small or large");
    const int lookups = static_cast<int>(bench::parse_unsigned(argv[3], 256, 1u << 30));
    const int block = static_cast<int>(bench::parse_unsigned(argv[4], 32, 1024));
    const unsigned trials = bench::parse_unsigned(argv[5], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");

    // RSBench's default problem: 1000 poles and 100 windows per nuclide on average, 4 angular
    // momenta, Doppler broadening on.
    Input in{};
    in.nthreads = 1;
    in.n_nuclides = model == "small" ? 68 : 355;
    in.lookups = lookups;
    in.HM = model == "small" ? SMALL : LARGE;
    in.avg_n_poles = 1000;
    in.avg_n_windows = 100;
    in.numL = 4;
    in.doppler = 1;
    in.particles = 0;
    in.simulation_method = EVENT_BASED;
    in.kernel_id = 0;

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));

    const auto t0 = std::chrono::steady_clock::now();
    const SimulationData SD = initialize_simulation(in);
    const SimulationData GSD = move_simulation_data_to_device(in, SD);
    std::cerr << "problem data generated and uploaded in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";

    // The branch-as-a-ray path runs in a second pipeline that holds the strips.
    std::unique_ptr<bench::StripPipeline> strips;
    if (hit_or_miss) {
        std::vector<std::string> materials;
        for (int k = 0; k < 12; ++k) materials.push_back("__closesthit__m" + std::to_string(k));
        strips = std::make_unique<bench::StripPipeline>(
            argv[6], std::vector<std::string>{"__raygen__hm_ser"}, std::vector<std::string>{"__miss__none"}, materials, 3, sizeof(Params), optix.context());
    }
    const Params p{in, GSD, nullptr, strips ? strips->handle() : 0};
    bench::DeviceBuffer<Params> parameters(1);
    parameters.upload(&p);
    SortScratch* scratch = sort_scratch_create(lookups);

    std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_baseline(p, block, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { launch_sorted(p, block, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), lookups, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), lookups, stream); }},
    };
    if (hit_or_miss) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), lookups, stream); }});

    // RSBench's own check: the sum of the per-lookup values modulo 999983. Its published values
    // hold for the default event-based run of 10.2 million lookups.
    const unsigned long long published = lookups != 10200000 ? 0 : model == "large" ? 358389 : 880018;
    const size_t bytes = static_cast<size_t>(lookups) * sizeof(unsigned long);
    std::vector<unsigned long> first(lookups), actual(lookups);
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemsetAsync(GSD.verification, 0, bytes, stream));
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        auto& values = k == 0 ? first : actual;
        BENCH_CHECK(cudaMemcpy(values.data(), GSD.verification, bytes, cudaMemcpyDeviceToHost));
        const unsigned long long sum = std::accumulate(values.begin(), values.end(), 0ull);
        const unsigned long long checksum = sum % 999983;
        size_t differing = 0;
        for (int i = 0; i < lookups; ++i) differing += values[i] != first[i];
        std::cerr << paths[k].name << ": sum " << sum << ", checksum " << checksum
                  << ", lookups differing from cuda " << differing << '\n';
        if (differing != 0) throw std::runtime_error(paths[k].name + " disagrees with the cuda path");
        if (published != 0 && checksum != published)
            throw std::runtime_error(paths[k].name + " does not reproduce RSBench's published checksum "
                                     + std::to_string(published));
    }

    const auto ms = bench::time_paths(paths, stream, trials, 2, 2);
    std::cout << std::setprecision(8) << "model,lookups,cuda_block,trials";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",cuda_over_sort,plain_over_ser,cuda_over_ser,sort_over_ser" << (hit_or_miss ? ",cuda_over_hm_ser,ser_over_hm_ser\n" : "\n")
              << model << ',' << lookups << ',' << block << ',' << trials;
    for (double v : ms) std::cout << ',' << v;
    std::cout << ',' << ms[0] / ms[1] << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3];
    if (hit_or_miss) std::cout << ',' << ms[0] / ms[4] << ',' << ms[3] / ms[4];
    std::cout << '\n';
    sort_scratch_destroy(scratch);
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
