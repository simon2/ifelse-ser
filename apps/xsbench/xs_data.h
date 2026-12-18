#pragma once
#include "xs_kernel.h"
#include <vector>

// The problem data of XSBench on the host: nuclide grids, the acceleration grid of the chosen
// lookup method, and the 12 materials of the Hoogenboom-Martin reactor model.
struct HostData {
    long n_isotopes = 0;
    long n_gridpoints = 0;
    int grid_type = UNIONIZED;
    int hash_bins = 0;
    int max_num_nucs = 0;
    std::vector<int> num_nucs;
    std::vector<double> concs;
    std::vector<int> mats;
    std::vector<double> unionized_energy_array;
    std::vector<int> index_grid;
    std::vector<NuclideGridPoint> nuclide_grid;
};

// n_isotopes: 355 for the large reactor model, 68 for the small one.
HostData grid_init(long n_isotopes, long n_gridpoints, int grid_type, int hash_bins);
