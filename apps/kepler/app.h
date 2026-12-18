// The eccentric anomaly of an orbit: calc_ecc_anom solves Kepler's equation E - e sin E = M by
// Newton's method for small eccentricities and by a closed formula for the others.
#pragma once
#include "kepler.h"

#define APP_NAME "kepler"
#define APP_BRANCHES 3
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 2, kBranches = APP_BRANCHES;

constexpr double kTolerance = 1e-9;   // the defaults of orbitize!
constexpr int kMaxIterations = 10;

struct Inputs { const double* manom; const double* ecc; };
struct Result { double eanom; };

// 0 circular, 1 Newton's method, 2 the closed formula.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const double e = in.ecc[i];
    return e == 0.0 ? 0 : e < MIKKOLA_THRESHOLD ? 1 : 2;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    return Result{calc_ecc_anom(in.manom[i], in.ecc[i], kTolerance, kMaxIterations)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
