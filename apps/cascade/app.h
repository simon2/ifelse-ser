// Object detection with a cascade of classifiers: a window of the image is dropped at the
// first of 20 stages it fails. Few windows get past the first stages, and those have most of
// the work ahead of them. The kind of a window is whether it passes the stages before
// kRegroupStage.
#pragma once
#include "lbp.h"

#define APP_NAME "cascade"
#define APP_BRANCHES 2
#define APP_INNER_REGROUP 1
constexpr unsigned kKeyBits = 1, kBranches = APP_BRANCHES;

struct Inputs {
    Cascade cascade;
    const int* integral;        // the integral images of all scales, one below the other
    int pitch;
    const unsigned* windows;    // index of the upper left corner of every window in `integral`
};
struct Result { unsigned accepted; };

HD unsigned task_key(const Inputs& in, unsigned i) {
    return in.cascade(in.integral, static_cast<int>(in.windows[i]), in.pitch, 0, kRegroupStage, NoRegroup{}) ? 1u : 0u;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    return Result{in.cascade(in.integral, static_cast<int>(in.windows[i]), in.pitch, 0, in.cascade.nstages, regroup) ? 1u : 0u};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) {
    if constexpr (K == 0) return Result{0u};
    return Result{in.cascade(in.integral, static_cast<int>(in.windows[i]), in.pitch, kRegroupStage, in.cascade.nstages, NoRegroup{}) ? 1u : 0u};
}
