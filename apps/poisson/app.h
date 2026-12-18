// Photon noise of a photo: every pixel draws a Poisson count whose mean is its brightness.
// NumPy's sampler has a two-way branch on the mean: multiply uniform numbers until the product
// is small, or transformed rejection from a mean of 10 on.
#pragma once
#include "numpy_poisson.h"

#define APP_NAME "poisson"
#define APP_BRANCHES 2
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 1, kBranches = APP_BRANCHES;

constexpr double kPeak = 20.0;           // photons expected at a white pixel
constexpr std::uint64_t kSeed = 2026;

struct Inputs {
    const unsigned* pixel;               // the pixel each task handles
    const unsigned char* photo;
};
struct Result { std::int64_t count; };

HD double mean_of(const Inputs& in, unsigned i) { return in.photo[in.pixel[i]] * (kPeak / 255.0); }

HD unsigned task_key(const Inputs& in, unsigned i) { return mean_of(in, i) >= 10 ? 1u : 0u; }

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    Philox generator(in.pixel[i], kSeed);
    return Result{random_poisson(generator, mean_of(in, i))};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) {
    Philox generator(in.pixel[i], kSeed);
    const double lam = mean_of(in, i);
    if constexpr (K == 1) return Result{random_poisson_ptrs(generator, lam)};
    return Result{lam == 0 ? 0 : random_poisson_mult(generator, lam)};
}
