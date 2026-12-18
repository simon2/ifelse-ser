// A small, standalone workload. Both the CUDA kernel and raygen use these functions.
#pragma once
#include <cmath>

struct State { float x, y, z; };
struct Result { State value; unsigned work; };
struct Params {
    Result* out;
    unsigned width, height, interval;
    unsigned long long handle;   // rt_hm_ser only: acceleration structure holding the strip
};

#define HD __host__ __device__ inline
struct Plain {
    HD void operator()() const {}
};

HD State add(State a, State b, float h) {
    return {a.x + h*b.x, a.y + h*b.y, a.z + h*b.z};
}

HD State derivative(State a, float rho) {
    return {10*(a.y-a.x), a.x*(rho-a.z)-a.y, a.x*a.y-(8.0f/3)*a.z};
}

HD State rk4(State a, float rho, float h) {
    State k1 = derivative(a, rho);
    State k2 = derivative(add(a, k1, h/2), rho);
    State k3 = derivative(add(a, k2, h/2), rho);
    State k4 = derivative(add(a, k3, h), rho);
    State sum = add(add(add(k1, k2, 2), k3, 2), k4, 1);
    return add(a, sum, h/6);
}

// One initial-value problem per task. Integer ticks keep the final time identical.
struct LorenzState { State u; unsigned t, dt, attempts; };
constexpr unsigned kLorenzEnd = 8 * 4096;

HD LorenzState lorenz_begin() { return {{1, 0, 0}, 0, 128, 0}; }
HD float lorenz_rho(unsigned i) {
    const unsigned seed = (i * 2654435769u) >> 8;
    return 5 + 50 * (seed * 0x1p-24f);
}

// Compare one RK4 step with two half steps, halve on rejection, grow on small error.
HD void lorenz_attempt(LorenzState& s, float rho) {
    if (s.dt > kLorenzEnd-s.t) s.dt = kLorenzEnd-s.t;
    const float h = s.dt * (1.0f/4096);
    State full = rk4(s.u, rho, h);
    State half = rk4(rk4(s.u, rho, h/2), rho, h/2);
    float error = fmaxf(fabsf(half.x-full.x),
                        fmaxf(fabsf(half.y-full.y), fabsf(half.z-full.z)));
    ++s.attempts;
    if (error <= 1e-4f) {
        s.u = half;
        s.t += s.dt;
        if (error < 2e-6f && s.dt < 512) s.dt *= 2;
    } else if (s.dt == 1) {
        s = {{}, kLorenzEnd, 1, 0}; // failure, checked on host
    } else {
        s.dt /= 2;
    }
}

template<class Regroup>
HD Result lorenz(unsigned i, const Params& p, Regroup regroup) {
    const float rho = lorenz_rho(i);
    LorenzState s = lorenz_begin();
    unsigned since = 0;
    while (s.t < kLorenzEnd) {
        lorenz_attempt(s, rho);
        if (++since == p.interval && s.t < kLorenzEnd) {
            since = 0;
            regroup();
        }
    }
    return {s.u, s.attempts};
}

#undef HD
