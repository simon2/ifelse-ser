#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "xs_data.h"

#include <chrono>
#include <iomanip>
#include <memory>
#include <numeric>

int main(int argc, char** argv) try {
    if (argc != 7 && argc != 8) {
        std::cerr << "Usage: ./xs_bench raygen.ptx {small|large} LOOKUPS {unionized|nuclide|hash} BLOCK TRIALS [hitmiss.ptx]\n"
                     "  small / large  Hoogenboom-Martin reactor model with 68 / 355 nuclides\n"
                     "  LOOKUPS        cross-section lookups per launch (XSBench default: 17000000)\n"
                     "  BLOCK          threads per block of the CUDA lookup kernels (XSBench baseline: 256)\n"
                     "  hitmiss.ptx    if given, the path that turns the branch on the material into a ray runs too\n";
        return 2;
    }
    const bool hit_or_miss = argc == 8;
    const std::string model = argv[2];
    if (model != "small" && model != "large") throw std::invalid_argument("model must be small or large");
    const int lookups = static_cast<int>(bench::parse_unsigned(argv[3], 256, 1u << 30));
    const std::string grid = argv[4];
    const int grid_type = grid == "unionized" ? UNIONIZED : grid == "nuclide" ? NUCLIDE : grid == "hash" ? HASH : -1;
    if (grid_type < 0) throw std::invalid_argument("grid must be unionized, nuclide or hash");
    const int block = static_cast<int>(bench::parse_unsigned(argv[5], 32, 1024));
    const unsigned trials = bench::parse_unsigned(argv[6], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");

    const auto t0 = std::chrono::steady_clock::now();
    const HostData host = grid_init(model == "small" ? 68 : 355, 11303, grid_type, 10000);
    std::cerr << "problem data generated in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));

    bench::DeviceBuffer<int> num_nucs(host.num_nucs.size()), mats(host.mats.size()), index_grid(host.index_grid.size());
    bench::DeviceBuffer<double> concs(host.concs.size()), egrid(host.unionized_energy_array.size());
    bench::DeviceBuffer<NuclideGridPoint> nuclide_grid(host.nuclide_grid.size());
    bench::DeviceBuffer<unsigned long> verification(lookups);
    num_nucs.upload(host.num_nucs.data());
    mats.upload(host.mats.data());
    concs.upload(host.concs.data());
    nuclide_grid.upload(host.nuclide_grid.data());
    if (!host.index_grid.empty()) index_grid.upload(host.index_grid.data());
    if (!host.unionized_energy_array.empty()) egrid.upload(host.unionized_energy_array.data());

    Params p{};
    p.n_isotopes = host.n_isotopes;
    p.n_gridpoints = host.n_gridpoints;
    p.grid_type = host.grid_type;
    p.hash_bins = host.hash_bins;
    p.max_num_nucs = host.max_num_nucs;
    p.num_nucs = num_nucs.data;
    p.concs = concs.data;
    p.mats = mats.data;
    p.unionized_energy_array = egrid.data;
    p.index_grid = index_grid.data;
    p.nuclide_grid = nuclide_grid.data;
    p.verification = verification.data;
    // The branch-as-a-ray path runs in a second pipeline that holds the strips.
    std::unique_ptr<bench::StripPipeline> strips;
    if (hit_or_miss) {
        std::vector<std::string> materials;
        for (int k = 0; k < 12; ++k) materials.push_back("__closesthit__m" + std::to_string(k));
        strips = std::make_unique<bench::StripPipeline>(
            argv[7], std::vector<std::string>{"__raygen__hm_ser"}, std::vector<std::string>{"__miss__none"}, materials, 3, sizeof(Params), optix.context());
    }
    p.handle = strips ? strips->handle() : 0;
    bench::DeviceBuffer<Params> parameters(1);
    parameters.upload(&p);
    SortScratch* scratch = sort_scratch_create(lookups);

    std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_baseline(p, lookups, block, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { launch_sorted(p, lookups, block, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), lookups, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), lookups, stream); }},
    };
    if (hit_or_miss) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), lookups, stream); }});

    // XSBench's own check: the sum of the per-lookup values. Its published sums hold for the
    // default event-based run of 17 million lookups.
    const unsigned long long published = lookups != 17000000 ? 0 : model == "large" ? 952131 : 945990;
    std::vector<unsigned long> first(lookups), actual(lookups);
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemsetAsync(verification.data, 0, verification.bytes(), stream));
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        auto& values = k == 0 ? first : actual;
        verification.download(values.data());
        const unsigned long long sum = std::accumulate(values.begin(), values.end(), 0ull);
        const unsigned long long checksum = sum % 999983;
        size_t differing = 0;
        for (int i = 0; i < lookups; ++i) differing += values[i] != first[i];
        std::cerr << paths[k].name << ": sum " << sum << ", checksum " << checksum
                  << ", lookups differing from cuda " << differing << '\n';
        if (differing != 0) throw std::runtime_error(paths[k].name + " disagrees with the cuda path");
        if (published != 0 && checksum != published)
            throw std::runtime_error(paths[k].name + " does not reproduce XSBench's published checksum "
                                     + std::to_string(published));
    }

    const auto ms = bench::time_paths(paths, stream, trials, 2, 2);
    std::cout << std::setprecision(8) << "model,grid,lookups,cuda_block,trials";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",cuda_over_sort,plain_over_ser,cuda_over_ser,sort_over_ser" << (hit_or_miss ? ",cuda_over_hm_ser,ser_over_hm_ser\n" : "\n")
              << model << ',' << grid << ',' << lookups << ',' << block << ',' << trials;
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
