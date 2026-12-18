// The pixels of the photo that the cascade application uses.
#pragma once
#include "photo.h"

struct AppData {
    unsigned n = 0;
    Photo photo{"cascade/data/photo.pgm"};
    std::vector<unsigned> pixel;

    AppData(unsigned size, const std::string& order) {
        n = size == 0 ? static_cast<unsigned>(photo.pixels.size()) : std::min<unsigned>(size, static_cast<unsigned>(photo.pixels.size()));
        pixel = task_order(n, order);
    }
    Inputs host_inputs() const { return {pixel.data(), photo.pixels.data()}; }
    Inputs device_inputs() const { return {to_device(pixel), to_device(photo.pixels)}; }

    // Checks the bit generator with a published vector of Random123, and for every brightness
    // the mean and the variance of the counts, in units of their standard error.
    void verify(const std::vector<Result>& r) const {
        std::uint64_t c[4] = {0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89};
        Philox::block(c, 0x452821e638d01377, 0xbe5466cf34e90c6c);
        if (c[0] != 0xa528f45403e61d95 || c[1] != 0x38c72dbd566e9788 || c[2] != 0xa5a1610e72fd18b5 || c[3] != 0x57bd43b5e52b7fe6)
            throw std::runtime_error("the bit generator does not give the published numbers");
        double n_of[256] = {}, sum[256] = {}, square[256] = {};
        for (unsigned i = 0; i < n; ++i) {
            const unsigned v = photo.pixels[pixel[i]];
            const double d = r[i].count - v * (kPeak / 255.0);
            n_of[v] += 1; sum[v] += d; square[v] += d * d;
        }
        double worst_mean = 0, worst_variance = 0;
        unsigned levels = 0;
        for (unsigned v = 1; v < 256; ++v) {
            if (n_of[v] < 1000) continue;
            const double lam = v * (kPeak / 255.0);
            ++levels;
            worst_mean = std::max(worst_mean, std::abs(sum[v] / n_of[v]) / std::sqrt(lam / n_of[v]));
            worst_variance = std::max(worst_variance, std::abs(square[v] / n_of[v] - lam) / std::sqrt((lam + 2 * lam * lam) / n_of[v]));
        }
        std::cerr << levels << " brightness values, largest deviation in standard errors: mean " << worst_mean << ", variance " << worst_variance << '\n';
        if (worst_mean > 5 || worst_variance > 5) throw std::runtime_error("the counts do not follow the Poisson distribution");
        if (sum[0] != 0) throw std::runtime_error("a black pixel has photons");
    }
};
