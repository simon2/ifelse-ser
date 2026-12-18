#include "harness.h"
#include "strips.h"
#include "cuda_paths.h"
#include "params.h"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>

struct Case {
    Medium medium;
    double reference_reflectance;    // published total reflectance (specular part included), negative if none
    double reference_transmittance;  // published total transmittance, negative if none
};

// slab, semi: the two validation problems of the MCML paper (lengths in cm), with the
// reference values it compares against (van de Hulst's table; Giovanelli's solution).
// cube: medium, geometry, source and time gate of benchmark 1 of the MCX package (lengths in
// mm, boundary reflection off as in its run script, 5 ns gate turned into a path length).
static Case make_case(const std::string& name) {
    const float inf = std::numeric_limits<float>::infinity();
    Case c{};
    Medium& m = c.medium;
    c.reference_reflectance = c.reference_transmittance = -1.0;
    if (name == "slab") {
        m = Medium{10.0f, 90.0f, 0.75f, 1.0f, {-inf, -inf, 0.0f}, {inf, inf, 0.02f}, {0.0f, 0.0f, 0.0f}, 1e-4f, inf};
        c.reference_reflectance = 0.09739;
        c.reference_transmittance = 0.66096;
    } else if (name == "semi") {
        m = Medium{10.0f, 90.0f, 0.0f, 1.5f, {-inf, -inf, 0.0f}, {inf, inf, inf}, {0.0f, 0.0f, 0.0f}, 1e-4f, inf};
        c.reference_reflectance = 0.2600;
    } else if (name == "cube") {
        const float gate_path = 299.792458f / 1.37f * 5.0f;
        m = Medium{0.005f, 1.0f, 0.01f, 1.0f, {0.0f, 0.0f, 0.0f}, {60.0f, 60.0f, 60.0f}, {29.0f, 29.0f, 0.0f}, 0.0f, gate_path};
    } else {
        throw std::invalid_argument("case must be slab, semi or cube");
    }
    return c;
}

int main(int argc, char** argv) try {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: ./mc_bench raygen.ptx {slab|semi|cube} N INTERVAL TRIALS [hitmiss.ptx]\n"
                     "  N            photon packets per launch\n"
                     "  INTERVAL     hops between two reorder calls\n"
                     "  hitmiss.ptx  if given, the path that turns the test of the loop into a ray runs too\n";
        return 2;
    }
    const bool hit_or_miss = argc == 7;
    const std::string name = argv[2];
    const Case problem = make_case(name);
    const Medium& medium = problem.medium;
    const unsigned n = bench::parse_unsigned(argv[3], 256, 1u << 26);
    const unsigned interval = bench::parse_unsigned(argv[4], 1, 1u << 20);
    const unsigned trials = bench::parse_unsigned(argv[5], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");
    const unsigned refill_threads = std::min(n, std::max(65536u, n / 16u));

    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));
    bench::RaygenPipeline optix(argv[1], {"__raygen__plain", "__raygen__ser"}, sizeof(Params));
    bench::DeviceBuffer<Outcome> out(n);
    bench::DeviceBuffer<Params> parameters(1);
    // The hit-or-miss path runs in a second pipeline that holds the strip.
    std::unique_ptr<bench::StripPipeline> strips;
    if (hit_or_miss)
        strips = std::make_unique<bench::StripPipeline>(
            argv[6], std::vector<std::string>{"__raygen__hm_ser"},
            std::vector<std::string>{"__miss__finish"}, std::vector<std::string>{"__closesthit__hops"}, 12,
            sizeof(Params), optix.context());
    const Params p{medium, out.data, interval, strips ? strips->handle() : 0};
    parameters.upload(&p);
    bench::DeviceBuffer<unsigned> next(1);

    std::vector<bench::Path> paths = {
        {"cuda", [&] { launch_history(medium, n, out.data, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"cuda_refill", [&] { launch_refill(medium, n, refill_threads, out.data, next.data, stream); BENCH_CHECK(cudaGetLastError()); }},
        {"raygen_plain", [&] { optix.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { optix.launch(1, parameters.address(), n, stream); }},
    };
    if (hit_or_miss) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), n, stream); }});

    std::vector<Outcome> first(n), actual(n);
    double mean_steps = 0.0;
    unsigned max_steps = 0;
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemsetAsync(out.data, 0xff, out.bytes(), stream));
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        auto& values = k == 0 ? first : actual;
        out.download(values.data());
        size_t differing = 0;
        double reflected = 0.0, transmitted = 0.0, steps = 0.0;
        size_t lost = 0;
        unsigned longest = 0;
        for (unsigned i = 0; i < n; ++i) {
            differing += std::memcmp(&values[i], &first[i], sizeof(Outcome)) != 0;
            const unsigned status = values[i].steps_status & 3u, hops = values[i].steps_status >> 2;
            if (status == kReflected) reflected += values[i].weight;
            else if (status == kTransmitted) transmitted += values[i].weight;
            else if (status == kLost) ++lost;
            else throw std::runtime_error(paths[k].name + " left packet " + std::to_string(i) + " unfinished");
            steps += hops;
            longest = std::max(longest, hops);
        }
        const double specular = std::pow((medium.n - 1.0) / (medium.n + 1.0), 2);
        reflected = reflected / n + specular;
        transmitted /= n;
        std::cerr << paths[k].name << ": total reflectance " << reflected << ", transmittance " << transmitted
                  << ", lost packets " << lost << ", mean hops " << steps / n << ", longest " << longest
                  << ", packets differing from cuda " << differing << '\n';
        if (differing != 0) throw std::runtime_error(paths[k].name + " disagrees with cuda");
        if (k == 0) {
            mean_steps = steps / n;
            max_steps = longest;
            if (problem.reference_reflectance >= 0.0 && std::fabs(reflected - problem.reference_reflectance) > 0.003)
                throw std::runtime_error("reflectance is off the published value "
                                         + std::to_string(problem.reference_reflectance));
            if (problem.reference_transmittance >= 0.0 && std::fabs(transmitted - problem.reference_transmittance) > 0.003)
                throw std::runtime_error("transmittance is off the published value "
                                         + std::to_string(problem.reference_transmittance));
        }
    }

    const auto ms = bench::time_paths(paths, stream, trials, 2, 2);
    std::cout << std::setprecision(8) << "case,n,interval,trials,mean_hops,longest_hops";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",plain_over_ser,cuda_over_ser,refill_over_ser" << (hit_or_miss ? ",cuda_over_hm_ser,ser_over_hm_ser\n" : "\n")
              << name << ',' << n << ',' << interval << ',' << trials << ',' << mean_steps << ',' << max_steps;
    for (double v : ms) std::cout << ',' << v;
    std::cout << ',' << ms[2] / ms[3] << ',' << ms[0] / ms[3] << ',' << ms[1] / ms[3];
    if (hit_or_miss) std::cout << ',' << ms[0] / ms[4] << ',' << ms[3] / ms[4];
    std::cout << '\n';
    BENCH_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
