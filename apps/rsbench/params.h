#pragma once
#include "rs_kernel.h"

// Launch parameters shared by the CUDA kernels and the OptiX programs.
struct Params {
    Input in;
    SimulationData GSD;
    unsigned* order;             // sorted CUDA path only: lookup handled by each thread
    unsigned long long handle;   // rt_hm_ser only: acceleration structure holding the strips
};
