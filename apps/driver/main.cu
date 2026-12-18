// Runs one application through all paths: the CUDA kernel that takes the tasks as they come,
// the CUDA kernel after a sort of the tasks by kind, and the OptiX programs of raygen.cu and
// hitmiss.cu. The application's app_host.h provides struct AppData with
//   AppData(size, order)     builds the input; `size` and `order` come from the command line
//   n, device_inputs()       number of tasks, the inputs on the device
//   host_inputs()            the inputs on the host
//   verify(results)          compares with a reference that does not use the code under test,
//                            prints the outcome to stderr, throws if it is not acceptable
// and, with APP_STATE,
//   reset_state()            puts the array the tasks update back to its initial content
//   state(), state_words()   that array on the device, as 32-bit words
// Every path then starts from the initial content, and the updated arrays are compared.
#include "harness.h"
#include "strips.h"
#include "host_tools.h"
#include "task.h"
#include "app_host.h"

#include <cub/device/device_radix_sort.cuh>
#include <cstring>
#include <iomanip>
#include <optional>

__global__ void direct_kernel(Params p, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p.out[i] = run_task(p.in, i, NoRegroup{});
}

#if APP_KEYED
__global__ void key_kernel(Params p, unsigned n, unsigned char* keys, unsigned* index) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = static_cast<unsigned char>(task_key(p.in, i));
    index[i] = i;
}

__global__ void ordered_kernel(Params p, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const unsigned i = p.order[j];
    p.out[i] = run_task(p.in, i, NoRegroup{});
}
#endif

#if APP_STATE
__global__ void difference_kernel(const unsigned* a, const unsigned* b, size_t words, unsigned long long* count) {
    unsigned long long mine = 0;
    for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < words; k += size_t(gridDim.x) * blockDim.x) mine += a[k] != b[k];
    if (mine) atomicAdd(count, mine);
}
#endif

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "Usage: bench DIR SIZE {file|shuffled} BLOCK TRIALS\n"
                     "  DIR     folder that holds raygen.ptx and hitmiss.ptx\n"
                     "  SIZE    number of tasks, 0 for the default of the application\n"
                     "  order   file: the tasks as the input gives them; shuffled: in random order\n"
                     "  BLOCK   threads per block of the CUDA kernels\n"
                     "  TRIALS  timing trials, odd; 0 only checks the results\n";
        return 2;
    }
    const std::string dir = argv[1], order = argv[3];
    const unsigned block = bench::parse_unsigned(argv[4], 32, 1024);
    const unsigned trials = bench::parse_unsigned(argv[5], 0, 999);
    if (trials != 0 && trials % 2 == 0) throw std::invalid_argument("TRIALS must be odd");
    BENCH_CHECK(cudaSetDevice(0));
    BENCH_CHECK(cudaFree(nullptr));
    bench::print_device_line();
    cudaStream_t stream;
    BENCH_CHECK(cudaStreamCreate(&stream));

    AppData data(bench::parse_unsigned(argv[2], 0, 1u << 27), order);
    const unsigned n = data.n;

    bench::RaygenPipeline raygen(dir + "/raygen.ptx", {"__raygen__plain", "__raygen__ser"}, sizeof(Params));
    std::optional<bench::StripPipeline> strips;
    const std::vector<std::string> ray_paths = {"__raygen__hm_ser"};
#if APP_KEYED
    {
        std::vector<std::string> branches;
        for (unsigned k = 0; k < APP_PROGRAMS; ++k) branches.push_back("__closesthit__b" + std::to_string(k));
        strips.emplace(dir + "/hitmiss.ptx", ray_paths, std::vector<std::string>{"__miss__none"}, branches, 1,
                       sizeof(Params), raygen.context());
    }
#elif APP_LOOP
    strips.emplace(dir + "/hitmiss.ptx", ray_paths, std::vector<std::string>{"__miss__finish"},
                   std::vector<std::string>{"__closesthit__stretch"}, sizeof(LoopState) / sizeof(unsigned),
                   sizeof(Params), raygen.context());
#endif

    bench::DeviceBuffer<Result> out(n);
    bench::DeviceBuffer<unsigned char> keys_in(n), keys_out(n);
    bench::DeviceBuffer<unsigned> index_in(n), index_out(n);
    bench::DeviceBuffer<Params> parameters(1);
    const Params p{data.device_inputs(), out.data, index_out.data, strips ? strips->handle() : 0ull};
    parameters.upload(&p);
    size_t temp_bytes = 0;
    BENCH_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, keys_in.data, keys_out.data, index_in.data,
                                                index_out.data, n, 0, static_cast<int>(kKeyBits)));
    bench::DeviceBuffer<char> temp(temp_bytes);
    const unsigned grid = (n + block - 1) / block;

    std::vector<bench::Path> paths = {
        {"cuda", [&] { direct_kernel<<<grid, block, 0, stream>>>(p, n); BENCH_CHECK(cudaGetLastError()); }},
#if APP_KEYED
        {"cuda_sort", [&] {
            key_kernel<<<(n + 255) / 256, 256, 0, stream>>>(p, n, keys_in.data, index_in.data);
            size_t bytes = temp_bytes;
            BENCH_CHECK(cub::DeviceRadixSort::SortPairs(temp.data, bytes, keys_in.data, keys_out.data, index_in.data,
                                                        index_out.data, n, 0, static_cast<int>(kKeyBits), stream));
            ordered_kernel<<<grid, block, 0, stream>>>(p, n);
            BENCH_CHECK(cudaGetLastError());
        }},
#endif
        {"raygen_plain", [&] { raygen.launch(0, parameters.address(), n, stream); }},
        {"raygen_ser", [&] { raygen.launch(1, parameters.address(), n, stream); }},
    };
    if (strips) paths.push_back({"rt_hm_ser", [&] { strips->launch(0, parameters.address(), n, stream); }});

    // The kinds of the tasks: how many of each, and how many different ones 32 neighbours hold.
#if APP_KEYED
    {
        const Inputs in = data.host_inputs();
        std::vector<unsigned> kind(n);
        host_parallel(n, [&](size_t a, size_t b) { for (size_t i = a; i < b; ++i) kind[i] = task_key(in, static_cast<unsigned>(i)); });
        std::vector<size_t> count(1u << kKeyBits);
        double different = 0.0;
        for (unsigned i = 0; i < n; ++i) ++count[kind[i]];
        for (unsigned w = 0; w + 32 <= n; w += 32) {
            unsigned seen = 0;
            for (unsigned i = w; i < w + 32; ++i) seen |= 1u << kind[i];
            different += __builtin_popcount(seen);
        }
        std::cerr << "tasks " << n << ", order " << order << ", kinds in 32 neighbouring tasks " << different / (n / 32) << ", tasks per kind";
        for (size_t c : count) std::cerr << ' ' << c;
        std::cerr << '\n';
    }
#else
    std::cerr << "tasks " << n << ", order " << order << '\n';
#endif

    std::vector<Result> first(n), actual(n);
#if APP_STATE
    bench::DeviceBuffer<unsigned> first_state(data.state_words());
    bench::DeviceBuffer<unsigned long long> state_difference(1);
#endif
    for (size_t k = 0; k < paths.size(); ++k) {
        BENCH_CHECK(cudaMemset(out.data, 0xa5, out.bytes()));
#if APP_STATE
        data.reset_state();
#endif
        paths[k].launch();
        BENCH_CHECK(cudaStreamSynchronize(stream));
        auto& values = k == 0 ? first : actual;
        out.download(values.data());
        size_t differing = 0;
        for (unsigned i = 0; i < n; ++i) differing += std::memcmp(&values[i], &first[i], sizeof(Result)) != 0;
#if APP_STATE
        if (k == 0) BENCH_CHECK(cudaMemcpy(first_state.data, data.state(), first_state.bytes(), cudaMemcpyDeviceToDevice));
        BENCH_CHECK(cudaMemset(state_difference.data, 0, state_difference.bytes()));
        difference_kernel<<<4096, 256, 0, stream>>>(data.state(), first_state.data, data.state_words(), state_difference.data);
        BENCH_CHECK(cudaStreamSynchronize(stream));
        unsigned long long words = 0;
        state_difference.download(&words);
        differing += words;
#endif
        std::cerr << paths[k].name << ": tasks differing from cuda " << differing << '\n';
        if (differing != 0) {
            unsigned shown = 0;
            for (unsigned i = 0; i < n && shown < 5; ++i)
                if (std::memcmp(&values[i], &first[i], sizeof(Result)) != 0) {
                    ++shown;
                    std::cerr << "  task " << i << ':';
                    for (const Result* r : {&first[i], &values[i]}) {
                        unsigned char bytes[sizeof(Result)];
                        std::memcpy(bytes, r, sizeof(Result));
                        std::cerr << "  " << std::hexfloat;
                        if constexpr (sizeof(Result) % sizeof(double) == 0)
                            for (size_t b = 0; b < sizeof(Result); b += sizeof(double)) { double d; std::memcpy(&d, bytes + b, sizeof d); std::cerr << d << ' '; }
                        std::cerr << std::defaultfloat;
                    }
                    std::cerr << '\n';
                }
            throw std::runtime_error(paths[k].name + " disagrees with the cuda path");
        }
        if (k == 0) data.verify(first);
    }
    if (trials == 0) return 0;

    const auto ms = bench::time_paths(paths, stream, trials, 2, 2);
    std::cout << "app,n,order,block,trials";
    for (const auto& path : paths) std::cout << ',' << path.name << "_ms";
    std::cout << '\n' << std::setprecision(7) << APP_NAME << ',' << n << ',' << order << ',' << block << ',' << trials;
    for (double v : ms) std::cout << ',' << v;
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
