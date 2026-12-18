#pragma once
#include "photon.h"

// Launch parameters of the OptiX programs.
struct Params {
    Medium medium;
    Outcome* out;
    unsigned interval;           // hops between two regroupings
    unsigned long long handle;   // rt_hm_ser only: acceleration structure holding the strip
};
