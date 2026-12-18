// The regularized upper incomplete gamma function Q(a, x) of PyTorch, element by element.
// calc_igammac chooses one of four algorithms from a and x.
#pragma once
#include "igammac.h"

#define APP_NAME "igamma"
#define APP_BRANCHES 4
#define APP_INNER_REGROUP 0
constexpr unsigned kKeyBits = 2, kBranches = APP_BRANCHES;

struct Inputs { const double* a; const double* x; };
struct Result { double q; };

// The algorithm calc_igammac chooses: 0 the asymptotic series, 1 one minus the series of the
// lower function, 2 the continued fraction, 3 the series of the upper function.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const double a = in.a[i], x = in.x[i];
    const double absxma_a = ::fabs(x - a) / a;
    if ((a > 20.0) && (a < 200.0) && (absxma_a < 0.3)) return 0;
    if ((a > 200.0) && (absxma_a < 4.5 / ::sqrt(a))) return 0;
    if (x > 1.1) return x < a ? 1 : 2;
    if (x <= 0.5) return -0.4 / ::log(x) < a ? 1 : 3;
    return x * 1.1 < a ? 1 : 3;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup) {
    return Result{calc_igammac(in.a[i], in.x[i])};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) {
    const double a = in.a[i], x = in.x[i];
    if constexpr (K == 0) return Result{_igam_helper_asymptotic_series(a, x, 0)};
    if constexpr (K == 1) return Result{1.0 - _igam_helper_series(a, x)};
    if constexpr (K == 2) return Result{_igamc_helper_continued_fraction(a, x)};
    if constexpr (K == 3) return Result{_igamc_helper_series(a, x)};
}
