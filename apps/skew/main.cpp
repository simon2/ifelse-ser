#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "inputs.h"

#include <iomanip>

int main(int argc, char** argv) try {
    if (argc != 10) {
        std::cerr << "Usage: ./skew_bench raygen.ptx hitmiss.ptx N BRANCHES SHARE0 ROUNDS_FIRST ROUNDS_OTHER "
                     "{grouped|shuffled} TRIALS\n"
                     "  BRANCHES      2..32 distinct branches\n"
                     "  SHARE0        fraction of tasks in branch 0, or eq for 1/BRANCHES\n"
                     "  ROUNDS_FIRST  loop length of branch 0\n"
                     "  ROUNDS_OTHER  loop length of the other branches\n";
        return 2;
    }
    const unsigned n = bench::parse_unsigned(argv[3], 64, 1u << 24);
    const unsigned branches = bench::parse_unsigned(argv[4], 2, kMaxBranches);
    const double share0 = std::string(argv[5]) == "eq" ? 1.0 / branches : std::stod(argv[5]);
    const unsigned rounds_first = bench::parse_unsigned(argv[6], 0, 1u << 20);
    const unsigned rounds_other = bench::parse_unsigned(argv[7], 0, 1u << 20);
    const std::string layout = argv[8];
    const unsigned trials = bench::parse_unsigned(argv[9], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");
    unsigned key_bits = 1;
    while ((1u << key_bits) < branches) ++key_bits;

    const auto input = make_input(n, branches, share0, layout);
    std::vector<Word> reference(n), poison(n), actual(n);
    for (unsigned i = 0; i < n; ++i) {
        reference[i] = branch_work(input[i], rounds_first, rounds_other);
        poison[i] = ~reference[i];
    }

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));
    // Strip k has the closest-hit program of branch k.
    std::vector<std::string> branch_programs;
    for (unsigned k = 0; k < kMaxBranches; ++k) branch_programs.push_back("__closesthit__b" + std::to_string(k));
    bench::StripPipeline strips(argv[2], {"__raygen__hm_ser"}, {"__miss__none"}, branch_programs, 1, sizeof(Params), optix.context());
    bench::DeviceBuffer<Word> src(n), dst(n);
    bench::DeviceBuffer<Params> parameters(1);
    const Params p{src.data, dst.data, nullptr, rounds_first, rounds_other, key_bits, strips.handle()};
    src.upload(input.data());
    parameters.upload(&p);
    SortScratch* scratch = sort_scratch_create(n, key_bits);

    const std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_direct(p, n, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { launch_sorted(p, n, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), n, stream); }},
        {"rt_hm_ser", [&] { strips.launch(0, parameters.address(), n, stream); }},
    };
    for (const auto& path : paths) {
        dst.upload(poison.data());
        path.launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        dst.download(actual.data());
        const auto bad = std::mismatch(reference.begin(), reference.end(), actual.begin());
        if (bad.first != reference.end())
            throw std::runtime_error(path.name + " output mismatch at index "
                                     + std::to_string(bad.first - reference.begin()));
    }

    const auto ms = bench::time_paths(paths, stream, trials, 8);
    std::cout << std::setprecision(8)
              << "n,branches,share0,rounds_first,rounds_other,layout,trials,cuda_ms,cuda_sort_ms,"
                 "raygen_plain_ms,raygen_ser_ms,rt_hm_ser_ms,cuda_over_sort,plain_over_ser,cuda_over_ser,sort_over_ser,"
                 "cuda_over_hm_ser,ser_over_hm_ser\n"
              << n << ',' << branches << ',' << share0 << ',' << rounds_first << ',' << rounds_other << ','
              << layout << ',' << trials << ',' << ms[0] << ',' << ms[1] << ',' << ms[2] << ',' << ms[3] << ',' << ms[4] << ','
              << ms[0] / ms[1] << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3] << ','
              << ms[0] / ms[4] << ',' << ms[3] / ms[4] << '\n';
    sort_scratch_destroy(scratch);
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
