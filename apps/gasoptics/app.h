// Absorption of thermal radiation by the minor gases of the atmosphere: a task is one layer of
// one column at one g-point. The spectral band and whether the layer is below the tropopause
// decide how many gases contribute. That number is the kind of the task.
#pragma once
#include "gas_optics.h"

#define APP_NAME "gasoptics"
#define APP_BRANCHES 16
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 4, kBranches = APP_BRANCHES;

struct Inputs {
    const unsigned* task;        // layer + nlay * (column + ncol * g-point), nullptr for task i = i
    int ncol, nlay, ntemp, neta, idx_h2o;
    MinorTables atmosphere[2];   // above and below the tropopause
    const int* band_of_gpt;
    const Float* play;           // these by column and layer
    const Float* tlay;
    const Float* col_gas;
    const int* jtemp;
    const Bool* tropo;
    const Float* fminor;         // these by band, column and layer
    const int* jeta;
};
struct Result { Float tau; };

struct Place { int icol, ilay, igpt; };
HD Place place_of(const Inputs& in, unsigned i) {
    const unsigned t = in.task ? in.task[i] : i, column = t / in.nlay;
    return {static_cast<int>(column % in.ncol), static_cast<int>(t % in.nlay), static_cast<int>(column / in.ncol)};
}

HD unsigned task_key(const Inputs& in, unsigned i) {
    const Place p = place_of(in, i);
    const int* range = in.atmosphere[in.tropo[p.icol + p.ilay * in.ncol]].first_last_minor + 2 * p.igpt;
    const int gases = range[0] < 0 ? 0 : range[1] - range[0] + 1;
    return gases < 15 ? gases : 15;
}

// The two calls are the two kernels the original launches for every g-point.
template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    const Place p = place_of(in, i);
    const int offset = in.band_of_gpt[p.igpt] * in.ncol * in.nlay;
    Float tau = Float(0.);
    for (int idx_tropo = 1; idx_tropo >= 0; --idx_tropo)
        tau += gas_optical_depths_minor(p.icol, p.ilay, in.ncol, in.nlay, p.igpt, in.ntemp, in.neta, in.idx_h2o, idx_tropo,
                                        in.atmosphere[idx_tropo], in.play, in.tlay, in.col_gas, in.fminor + 4 * offset,
                                        in.jeta + 2 * offset, in.jtemp, in.tropo);
    return Result{tau};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
