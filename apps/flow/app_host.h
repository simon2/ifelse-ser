// The finest level of the optical flow between the two photos "RubberWhale" of the Middlebury
// benchmark, whose true movement is known. The three coarser levels are computed beforehand.
#pragma once
#include "photo.h"

__global__ void patch_kernel(cudaTextureObject_t image, int width, int height, int* I, int* dx, int* dy) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < width * height; k += gridDim.x * blockDim.x) {
        const Patch p = flow_patch_at(image, k / width, k % width);
        I[k] = p.I; dx[k] = p.dIdx; dy[k] = p.dIdy;
    }
}
__global__ void level_kernel(FlowLevel level, float* u, float* v) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < level.rows * level.cols; k += gridDim.x * blockDim.x) {
        const float2 uv = flow_at(level, k % level.cols, k / level.cols, NoRegroup{});
        u[k] = uv.x; v[k] = uv.y;
    }
}

struct AppData {
    struct Image { int cols, rows; std::vector<float> pixels; };
    unsigned n = 0;
    std::vector<unsigned> pixel;
    std::vector<Image> first, second;

    static Image read(const char* path) {
        const Photo p(path);
        return {static_cast<int>(p.width), static_cast<int>(p.height), std::vector<float>(p.pixels.begin(), p.pixels.end())};
    }
    // Half the size after a blur with the weights 1 4 6 4 1, mirrored at the border, as pyrDown.
    static Image half(const Image& a) {
        Image b{(a.cols + 1) / 2, (a.rows + 1) / 2, {}};
        const auto mirror = [](int k, int size) { k = std::abs(k); return k < size ? k : 2 * size - 2 - k; };
        const float weight[5] = {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f};
        for (int y = 0; y < b.rows; ++y)
            for (int x = 0; x < b.cols; ++x) {
                float sum = 0;
                for (int i = -2; i <= 2; ++i) for (int j = -2; j <= 2; ++j)
                    sum += weight[i + 2] * weight[j + 2] * a.pixels[size_t(mirror(2 * y + i, a.rows)) * a.cols + mirror(2 * x + j, a.cols)];
                b.pixels.push_back(sum);
            }
        return b;
    }
    static cudaTextureObject_t texture(const Image& image) {
        cudaArray_t array;
        const cudaChannelFormatDesc format = cudaCreateChannelDesc<float>();
        BENCH_CHECK(cudaMallocArray(&array, &format, image.cols, image.rows));
        BENCH_CHECK(cudaMemcpy2DToArray(array, 0, 0, image.pixels.data(), image.cols * sizeof(float), image.cols * sizeof(float), image.rows, cudaMemcpyHostToDevice));
        cudaResourceDesc resource = {};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaTextureDesc description = {};
        description.addressMode[0] = description.addressMode[1] = cudaAddressModeClamp;
        description.filterMode = cudaFilterModeLinear;
        description.readMode = cudaReadModeElementType;
        cudaTextureObject_t object;
        BENCH_CHECK(cudaCreateTextureObject(&object, &resource, &description, nullptr));
        return object;
    }

    AppData(unsigned size, const std::string& order) {
        first.push_back(read("flow/data/first.pgm"));
        second.push_back(read("flow/data/second.pgm"));
        for (int level = 0; level < 3; ++level) { first.push_back(half(first.back())); second.push_back(half(second.back())); }
        const int cols = first[0].cols, rows = first[0].rows;
        std::vector<unsigned> all;
        for (int by = 0; by < rows; by += kTile) for (int bx = 0; bx < cols; bx += kTile)
            for (int y = by; y < std::min(by + kTile, rows); ++y) for (int x = bx; x < std::min(bx + kTile, cols); ++x) all.push_back(y * cols + x);
        n = size == 0 ? static_cast<unsigned>(all.size()) : std::min<unsigned>(size, static_cast<unsigned>(all.size()));
        for (unsigned k : task_order(n, order)) pixel.push_back(all[k]);
        std::cerr << cols << " x " << rows << " pixels\n";
    }
    Inputs device_inputs() const {
        const std::vector<float> zero(size_t(first[3].cols) * first[3].rows);
        FlowLevel l{};
        l.prevU = to_device(zero); l.prevV = to_device(zero); l.prevCols = first[3].cols;
        for (int k = 3;; --k) {
            l.cols = first[k].cols; l.rows = first[k].rows;
            l.imageI = texture(first[k]); l.imageJ = texture(second[k]);
            const int width = l.cols + 2 * c_halfWin_x, height = l.rows + 2 * c_halfWin_y;
            int* patch[3];
            for (int*& p : patch) BENCH_CHECK(cudaMalloc(&p, size_t(width) * height * sizeof(int)));
            patch_kernel<<<1024, 256>>>(l.imageI, width, height, patch[0], patch[1], patch[2]);
            l.I_patch = patch[0]; l.dIdx_patch = patch[1]; l.dIdy_patch = patch[2];
            BENCH_CHECK(cudaDeviceSynchronize());
            if (k == 0) return {to_device(pixel), l};
            float *u, *v;
            BENCH_CHECK(cudaMalloc(&u, size_t(l.cols) * l.rows * sizeof(float)));
            BENCH_CHECK(cudaMalloc(&v, size_t(l.cols) * l.rows * sizeof(float)));
            level_kernel<<<1024, 256>>>(l, u, v);
            BENCH_CHECK(cudaDeviceSynchronize());
            l.prevU = u; l.prevV = v; l.prevCols = l.cols;
        }
    }

    // Reference: the true movement, which the benchmark measured with hidden fluorescent paint.
    void verify(const std::vector<Result>& r) const {
        std::ifstream f("flow/data/RubberWhale.flo", std::ios::binary);
        float tag = 0;
        int size[2] = {};
        f.read(reinterpret_cast<char*>(&tag), 4);
        f.read(reinterpret_cast<char*>(size), 8);
        std::vector<float> truth(2 * size_t(first[0].cols) * first[0].rows);
        f.read(reinterpret_cast<char*>(truth.data()), static_cast<std::streamsize>(truth.size() * 4));
        if (!f || size[0] != first[0].cols || size[1] != first[0].rows) throw std::runtime_error("flow/data/RubberWhale.flo is missing or has another size");
        std::vector<double> error, still;
        for (unsigned i = 0; i < n; ++i) {
            const float tu = truth[2 * pixel[i]], tv = truth[2 * pixel[i] + 1];
            if (std::abs(tu) > 1e8f || std::abs(tv) > 1e8f) continue;     // not measured
            error.push_back(std::hypot(r[i].uv.x - tu, r[i].uv.y - tv));
            still.push_back(std::hypot(tu, tv));
        }
        std::sort(error.begin(), error.end());
        std::sort(still.begin(), still.end());
        const double median = error[error.size() / 2], moved = still[still.size() / 2];
        std::cerr << error.size() << " pixels with known movement: median error " << median << " pixels, 90 % below " << error[error.size() * 9 / 10]
                  << "; median movement " << moved << '\n';
        if (!(median < 0.2 * moved)) throw std::runtime_error("the flow does not follow the true movement");
    }
};
