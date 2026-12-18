// Density of water and steam from temperature and pressure (IAPWS-IF97): the state is first
// assigned to one of 29 regions. The regions of liquid and vapour have one polynomial each; the
// 26 parts of the region around the critical point have a polynomial for a first value, which
// Newton's method then refines.
#pragma once
#include "if97.h"

#define APP_NAME "steam"
#define APP_BRANCHES 32
#define APP_INNER_REGROUP 1
constexpr unsigned kKeyBits = 5, kBranches = APP_BRANCHES;

struct State { double T, p; };   // K, MPa
struct Inputs { const State* states; };
struct Result { double rho; };   // kg / m^3

HD unsigned task_key(const Inputs& in, unsigned i) { return region_of(in.states[i].T, in.states[i].p); }

HD double density_in(unsigned region, double T, double p) {
    switch (region) {
        case kRegion1: return density1(T, p);
        case kRegion2: return density2(T, p);
        case kRegion5: return density5(T, p);
        case kOutside: return -1.0;
        default:       return region < kRegion3 + 26 ? density3_refined(T, p, density3(region - kRegion3, T, p)) : -1.0;
    }
}

template<class Regroup> HD Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    const State s = in.states[i];
    const unsigned region = region_of(s.T, s.p);
    regroup(region);
    return Result{density_in(region, s.T, s.p)};
}

template<unsigned K> HD Result run_branch(const Inputs& in, unsigned i) {
    return Result{density_in(K, in.states[i].T, in.states[i].p)};
}
