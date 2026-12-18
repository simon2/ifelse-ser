// Exact nearest neighbour of every point of a point set: a CUDA kernel in input order, a CUDA
// kernel after a sort of the queries into the order of the tree leaves, an OptiX ray generation
// program, the same with a reorder call every INTERVAL node visits, and the search with the
// test of its loop turned into a ray. All paths must give the same bits.
#include "harness.h"
#include "strips.h"
#include "nn_cuda.h"
#include "nn_host.h"
#include "report.h"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <memory>

int main(int argc, char** argv) try {
    const std::string hitmiss = tw::take_hitmiss_module(argc, argv);
    if (argc < 6 || argc > 8) {
        std::cerr << "Usage: ./nn_bench nn_raygen.ptx DATA.bin N INTERVAL TRIALS [LEAF [BLOCK]] [nn_hitmiss.ptx]\n"
                     "  DATA.bin   16-byte header (uint64 points, uint64 dimension), then float32 coordinates\n"
                     "  N          use the first N points of the file, 0 for all; one search per point and launch\n"
                     "  INTERVAL   node visits between two reorder calls\n"
                     "  TRIALS     timing samples per path, odd; 0 checks the results only\n"
                     "  LEAF       most points in a leaf of the k-d tree (default 8)\n"
                     "  BLOCK      threads per block of the CUDA search kernels (default 256)\n"
                     "  nn_hitmiss.ptx  adds the path that turns the loop test into a ray\n";
        return 2;
    }
    const std::string file = argv[2];
    const size_t take = bench::parse_unsigned(argv[3], 0, 1u << 30);
    const unsigned interval = bench::parse_unsigned(argv[4], 1, 1u << 30);
    const unsigned trials = bench::parse_unsigned(argv[5], 0, 999);
    if (trials != 0 && trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd or 0");
    const unsigned leaf = argc > 6 ? bench::parse_unsigned(argv[6], 1, 1024) : 8;
    const unsigned block = argc > 7 ? bench::parse_unsigned(argv[7], 32, 1024) : 256;
    std::string input = file.substr(file.find_last_of('/') + 1);
    input = input.substr(0, input.find('.'));

    const auto t0 = std::chrono::steady_clock::now();
    const PointSet set = load_points(file, take);
    if (set.n < 4096 || set.n > (1u << 30)) throw std::invalid_argument("between 4096 and 2^30 points are needed");
    const unsigned n = static_cast<unsigned>(set.n);
    const HostKdTree tree = build_kd_tree(set, leaf);
    std::cerr << input << ": first " << n << " of " << set.file_points << " points, dimension " << set.dim
              << ", k-d tree with " << tree.nodes.size() << " nodes, " << tree.leaves << " leaves ("
              << double(n) / tree.leaves << " points per leaf), depth " << tree.depth << ", read and built in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    int key_bits = 1;
    while ((tree.nodes.size() - 1) >> key_bits) ++key_bits;

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(NnParams));
    const auto strips = hitmiss.empty() ? nullptr : tw::ray_pipeline(hitmiss, sizeof(NnCursor) / sizeof(unsigned), sizeof(NnParams), optix.context());

    bench::DeviceBuffer<KdNode> d_nodes(tree.nodes.size());
    bench::DeviceBuffer<float> d_points(tree.points.size()), d_queries(set.values.size());
    bench::DeviceBuffer<std::uint32_t> d_ids(n);
    bench::DeviceBuffer<Neighbour> out(n);
    d_nodes.upload(tree.nodes.data());
    d_points.upload(tree.points.data());
    d_queries.upload(set.values.data());
    d_ids.upload(tree.ids.data());
    const KdTree dev{d_nodes.data, d_points.data, d_ids.data, set.dim};
    std::unique_ptr<bench::DeviceBuffer<std::uint32_t>> stacks;
    if (strips) stacks.reset(new bench::DeviceBuffer<std::uint32_t>(size_t(n) * 2 * kKdStack));

    const NnParams p{dev, d_queries.data, out.data, interval, strips ? strips->handle() : 0ull, stacks ? stacks->data : nullptr};
    bench::DeviceBuffer<NnParams> parameters(1);
    parameters.upload(&p);
    NnScratch* scratch = nn_scratch_create(n);

    std::vector<bench::Path> paths = {
        {"cuda", [&] { nn_launch_walk(dev, d_queries.data, n, block, out.data, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_sort", [&] { nn_launch_sorted(dev, d_queries.data, n, block, key_bits, out.data, scratch, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), n, stream); }},
    };
    if (strips) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), n, stream); }});

    // every path once; all must reproduce the bits of the cuda path
    std::vector<Neighbour> first(n), actual(n);
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemsetAsync(out.data, 0xff, out.bytes(), stream));
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        auto& values = k == 0 ? first : actual;
        out.download(values.data());
        size_t differing = 0;
        for (unsigned i = 0; i < n; ++i) differing += std::memcmp(&values[i], &first[i], sizeof(Neighbour)) != 0;
        std::cerr << paths[k].name << ": queries differing from cuda " << differing << '\n';
        if (differing != 0) throw std::runtime_error(paths[k].name + " disagrees with the cuda path");
    }
    std::vector<unsigned> counts(n);
    size_t without = 0, at_zero = 0;
    for (unsigned i = 0; i < n; ++i) {
        counts[i] = first[i].visits;
        without += first[i].id >= n;
        at_zero += first[i].dist2 == 0.0f;
    }
    const tw::Visits visits = tw::visit_stats(counts);
    std::cerr << "node visits per query: mean " << visits.mean << ", median " << visits.median << ", most "
              << visits.max << "; queries whose nearest neighbour is at distance 0: " << at_zero << '\n';
    if (without != 0) throw std::runtime_error("a query ended without a neighbour");

    // a sample of queries against the host: the same search bit for bit, and the exhaustive search
    const unsigned samples = 256;
    std::vector<std::uint32_t> sample(samples);
    for (unsigned s = 0; s < samples; ++s) sample[s] = static_cast<std::uint32_t>(std::uint64_t(s) * n / samples);
    const std::vector<Neighbour> exact = exhaustive_search(set, sample);
    size_t host_differing = 0, wrong = 0;
    for (unsigned s = 0; s < samples; ++s) {
        const Neighbour& a = first[sample[s]];
        const Neighbour host = host_search(tree.view, set.values.data() + size_t(sample[s]) * set.dim, sample[s]);
        host_differing += std::memcmp(&a, &host, sizeof(Neighbour)) != 0;
        wrong += a.id != exact[s].id || std::memcmp(&a.dist2, &exact[s].dist2, sizeof(float)) != 0;
    }
    std::cerr << samples << " sampled queries: " << host_differing << " differ from the same search on the host, "
              << wrong << " differ from the exhaustive search (neighbour number or distance bits)\n";
    if (host_differing != 0) throw std::runtime_error("the device search differs from the host search");
    if (wrong != 0) throw std::runtime_error("the tree search does not return the exact nearest neighbour");

    if (trials != 0) {
        const auto ms = bench::time_paths(paths, stream, trials, 2, 2);
        std::cout << std::setprecision(8) << "input,n,dim,leaf,nodes,depth,visits_mean,visits_median,visits_max,interval,trials";
        for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
        std::cout << ",plain_over_ser,cuda_over_ser,sort_over_ser\n"
                  << input << ',' << n << ',' << set.dim << ',' << leaf << ',' << tree.nodes.size() << ',' << tree.depth << ','
                  << visits.mean << ',' << visits.median << ',' << visits.max << ',' << interval << ',' << trials;
        for (double v : ms) std::cout << ',' << v;
        std::cout << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3] << '\n';
    }
    nn_scratch_destroy(scratch);
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
