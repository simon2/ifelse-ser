#pragma once
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

// What a task calls at the points inside its work where threads could be regrouped.
struct NoRegroup {
    HD void operator()(unsigned) const {}
};
