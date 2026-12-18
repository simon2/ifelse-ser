#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "inputs.h"

#include <iomanip>

int main(int argc, char** argv) try {
    if (argc != 7) {
        std::cerr << "Usage: ./twoway_bench raygen.ptx hitmiss.ptx N ROUNDS {grouped|alternating|shuffled} TRIALS\n"
                     "  N       tasks per launch, a positive multiple of 64; half take branch A, half branch B\n"
                     "  ROUNDS  loop length of both branches\n"
                     "  layout  grouped: first half A, second half B; alternating: A and B alternate;\n"
                     "          shuffled: all tasks shuffled with a fixed seed\n"
                     "  TRIALS  timing trials, odd\n";
        return 2;
    }
    const unsigned n = bench::parse_unsigned(argv[3], 64, 1u << 24);
    const unsigned rounds = bench::parse_unsigned(argv[4], 0, 65536);
    const std::string layout = argv[5];
    const unsigned trials = bench::parse_unsigned(argv[6], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");

    const auto input = make_input(n, layout);
    std::vector<Word> reference(n), poison(n), actual(n);
    for (unsigned i = 0; i < n; ++i) {
        reference[i] = branch_work(input[i], take_a(input[i]), rounds);
        poison[i] = ~reference[i];
    }

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline raygen(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));
    bench::StripPipeline strips(argv[2], {"__raygen__hm_ser"}, {"__miss__b"}, {"__closesthit__a"}, 1, sizeof(Params), raygen.context());
    bench::DeviceBuffer<Word> src(n), dst(n);
    bench::DeviceBuffer<Params> parameters(1);
    const Params p{src.data, dst.data, nullptr, strips.handle(), rounds};
    src.upload(input.data());
    parameters.upload(&p);
    SortScratch* scratch = sort_scratch_create(n);

    const std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_direct(p, n, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { launch_sorted(p, n, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { raygen.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { raygen.launch(1, parameters.address(), n, stream); }},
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
    std::cout << std::setprecision(8) << "n,layout,rounds,trials";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",cuda_over_sort,plain_over_ser,cuda_over_ser,sort_over_ser,cuda_over_hm_ser,ser_over_hm_ser\n"
              << n << ',' << layout << ',' << rounds << ',' << trials;
    for (double v : ms) std::cout << ',' << v;
    std::cout << ',' << ms[0] / ms[1] << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3]
              << ',' << ms[0] / ms[4] << ',' << ms[3] / ms[4] << '\n';
    sort_scratch_destroy(scratch);
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
