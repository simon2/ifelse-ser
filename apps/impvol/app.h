// The implied volatility of an option price ("Let's Be Rational"): the price falls into one of
// four segments, each with its own starting value, and two steps of a Householder iteration
// follow.
#pragma once
#include "lets_be_rational.h"

#define APP_NAME "impvol"
#define APP_BRANCHES 4
#define APP_INNER_REGROUP 1
constexpr unsigned kKeyBits = 2, kBranches = APP_BRANCHES;

struct Quote { double beta, x; };   // normalised price of a call at or out of the money, ln(F/K) <= 0
struct Inputs { const Quote* quotes; };
struct Result { double s; };        // volatility times the square root of the time

// The segment of the price, with the thresholds of the solver.
HD unsigned task_key(const Inputs& in, unsigned i) {
    const double beta = in.quotes[i].beta, x = in.quotes[i].x;
    const double b_max = exp(0.5*x);
    const double s_c=sqrt(fabs(2*x)), b_c = normalised_black_call(x,s_c), v_c = normalised_vega(x, s_c);
    if (beta<b_c) {
        const double s_l = s_c - b_c/v_c, b_l = normalised_black_call(x,s_l);
        return beta<b_l ? 0 : 1;
    }
    const double s_h = v_c>DBL_MIN ? s_c+(b_max-b_c)/v_c : s_c, b_h = normalised_black_call(x,s_h);
    return beta<=b_h ? 2 : 3;
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    return Result{unchecked_normalised_implied_volatility(in.quotes[i].beta, in.quotes[i].x, 1, 2, regroup)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) { return run_task(in, i, NoRegroup{}); }
