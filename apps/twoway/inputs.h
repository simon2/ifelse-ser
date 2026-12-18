#pragma once
#include "workload.h"
#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Every layout is a permutation of exactly the same (seed, predicate) records.
inline std::vector<Word> make_input(unsigned n, const std::string& layout) {
    if (n == 0 || n % 64 != 0) throw std::invalid_argument("n must be a positive multiple of 64");
    std::vector<Word> data(n);
    for (unsigned i = 0; i < n / 2; ++i) {
        const Word seed = (i * 0x6c8e9cf5u + 12345u) & 0x7fffffffu;
        const unsigned a = layout == "alternating" ? 2 * i : i;
        const unsigned b = layout == "alternating" ? 2 * i + 1 : i + n / 2;
        data[a] = seed | 0x80000000u;
        data[b] = seed;
    }
    if (layout == "shuffled") {
        std::mt19937 rng(12345);
        std::shuffle(data.begin(), data.end(), rng);
    } else if (layout != "grouped" && layout != "alternating") {
        throw std::invalid_argument("layout must be grouped, alternating, or shuffled");
    }
    return data;
}
