#include "harness.h"
#include "strips.h"
#include "tasks.h"
#include <cstring>
#include <iomanip>
#include <optional>

__global__ void direct(Params p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.width*p.height) p.out[i] = lorenz(i, p, Plain{});
}

int main(int argc, char** argv) try {
    if (argc != 6 && argc != 7)
        throw std::invalid_argument("usage: pilot_bench raygen.ptx lorenz SIDE INTERVAL TRIALS [lorenz_hitmiss.ptx]");
    const std::string name = argv[2];
    if (name != "lorenz") throw std::invalid_argument("unknown task");
    const unsigned side = bench::parse_unsigned(argv[3], 32, 8192);
    const unsigned interval = bench::parse_unsigned(argv[4], 1, 32768);
    const unsigned trials = bench::parse_unsigned(argv[5], 3, 999);
    if (trials % 2 == 0) throw std::invalid_argument("expected odd trial count");
    const unsigned n = side*side, block = 128, grid = (n+block-1)/block;
    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream = nullptr;
    std::string prefix = "__raygen__" + name;
    bench::RaygenPipeline rt(argv[1], {prefix+"_plain", prefix+"_ser"}, sizeof(Params));
    // The hit-or-miss path runs in a second pipeline that holds the strip.
    std::optional<bench::StripPipeline> strips;
    if (argc == 7)
        strips.emplace(argv[6], std::vector<std::string>{prefix+"_hm_ser"},
                       std::vector<std::string>{"__miss__" + name}, std::vector<std::string>{"__closesthit__" + name},
                       unsigned(sizeof(LorenzState) / sizeof(unsigned)), sizeof(Params), rt.context());
    bench::DeviceBuffer<Result> out(n);
    bench::DeviceBuffer<Params> on(1);
    Params p{out.data, side, side, interval, strips ? strips->handle() : 0ull};
    on.upload(&p);

    std::vector<bench::Path> paths{
        {"cuda", [&] {
            direct<<<grid,block>>>(p);
            BENCH_CHECK(cudaGetLastError());
        }},
        {"raygen_plain", [&] { rt.launch(0,on.address(),n,stream); }},
        {"raygen_ser", [&] { rt.launch(1,on.address(),n,stream); }},
    };
    if (strips) paths.push_back({"rt_hm_ser", [&] { strips->launch(0,on.address(),n,stream); }});
    static_assert(sizeof(Result) == 16);
    std::vector<Result> expected(n), actual(n);
    double total = 0;
    unsigned longest = 0;
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemset(out.data, 0xff, out.bytes()));
        paths[k].launch();
        out.download(actual.data());
        if (k == 0) {
            expected = actual;
            for (const Result& r : expected) {
                if (!std::isfinite(r.value.x) || !std::isfinite(r.value.y) || !std::isfinite(r.value.z)
                    || !r.work)
                    throw std::runtime_error("invalid CUDA result");
                total += r.work;
                longest = std::max(longest, r.work);
            }
            for (unsigned i = 0; i < n; i += n/1024 + 1) {
                Result r = lorenz(i,p,Plain{});
                if (std::memcmp(&r, &expected[i], sizeof r)) {
                    auto a = expected[i];
                    std::cerr << std::hexfloat << "host " << r.value.x << "," << r.value.y << "," << r.value.z << " steps " << r.work
                              << " GPU " << a.value.x << "," << a.value.y << "," << a.value.z << " steps " << a.work << "\n";
                    throw std::runtime_error("CPU mismatch at " + std::to_string(i));
                }
            }
        } else if (std::memcmp(actual.data(), expected.data(), out.bytes())) {
            throw std::runtime_error(paths[k].name + " disagrees with CUDA");
        }
    }
    const auto ms = bench::time_paths(paths, stream, trials, 4);
    std::cout << "task,n,interval,trials,mean_work,max_work";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << ",plain_over_ser,cuda_over_ser\n" << std::setprecision(8)
              << name << ',' << n << ',' << interval << ',' << trials << ',' << total/n << ',' << longest;
    for (double t : ms) std::cout << ',' << t;
    std::cout << ',' << ms[1]/ms[2] << ',' << ms[0]/ms[2] << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
