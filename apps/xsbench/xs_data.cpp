// Problem data generation of XSBench.
//
// Derived from XSBench (https://github.com/ANL-CESAR/XSBench, cuda/GridInit.cu,
// cuda/Materials.cu and cuda/XSutils.cu, revision ba08e52), Copyright (c) 2012-2021 Argonne
// National Laboratory, MIT License, see LICENSE.XSBench.
// Changes: the arrays live in std::vector members of HostData instead of malloc'ed members of
// SimulationData; printing is removed. The generated values are unchanged.
#include "xs_data.h"

#include <cstdlib>
#include <cstring>

static int double_compare(const void* a, const void* b) {
    double A = *((double*)a);
    double B = *((double*)b);

    if (A > B)
        return 1;
    else if (A < B)
        return -1;
    else
        return 0;
}

static int NGP_compare(const void* a, const void* b) {
    NuclideGridPoint A = *((NuclideGridPoint*)a);
    NuclideGridPoint B = *((NuclideGridPoint*)b);

    if (A.energy > B.energy)
        return 1;
    else if (A.energy < B.energy)
        return -1;
    else
        return 0;
}

// num_nucs represents the number of nuclides that each material contains
static std::vector<int> load_num_nucs(long n_isotopes) {
    std::vector<int> num_nucs(12);

    // Material 0 is a special case (fuel). The H-M small reactor uses
    // 34 nuclides, while H-M larges uses 300.
    if (n_isotopes == 68)
        num_nucs[0] = 34;   // HM Small is 34, H-M Large is 321
    else
        num_nucs[0] = 321;  // HM Small is 34, H-M Large is 321

    num_nucs[1] = 5;
    num_nucs[2] = 4;
    num_nucs[3] = 4;
    num_nucs[4] = 27;
    num_nucs[5] = 21;
    num_nucs[6] = 21;
    num_nucs[7] = 21;
    num_nucs[8] = 21;
    num_nucs[9] = 21;
    num_nucs[10] = 9;
    num_nucs[11] = 9;

    return num_nucs;
}

// Assigns an array of nuclide ID's to each material
static std::vector<int> load_mats(const std::vector<int>& num_nucs, long n_isotopes, int* max_num_nucs) {
    *max_num_nucs = 0;
    int num_mats = 12;
    for (int m = 0; m < num_mats; m++) {
        if (num_nucs[m] > *max_num_nucs)
            *max_num_nucs = num_nucs[m];
    }
    std::vector<int> mats_vector(num_mats * (*max_num_nucs));
    int* mats = mats_vector.data();

    // Small H-M has 34 fuel nuclides
    int mats0_Sml[] = {58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7,
                       8, 9, 10, 29, 57, 47, 48, 0, 62, 15, 33, 34, 52, 53,
                       54, 55, 56, 18, 23, 41};  // fuel
    // Large H-M has 300 fuel nuclides
    int mats0_Lrg[321] = {58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7,
                          8, 9, 10, 29, 57, 47, 48, 0, 62, 15, 33, 34, 52, 53,
                          54, 55, 56, 18, 23, 41};  // fuel
    for (int i = 0; i < 321 - 34; i++)
        mats0_Lrg[34 + i] = 68 + i;  // H-M large adds nuclides to fuel only

    // These are the non-fuel materials
    int mats1[] = {63, 64, 65, 66, 67};  // cladding
    int mats2[] = {24, 41, 4, 5};        // cold borated water
    int mats3[] = {24, 41, 4, 5};        // hot borated water
    int mats4[] = {19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 27, 28, 29,
                   30, 31, 32, 26, 49, 50, 51, 11, 12, 13, 14, 6, 16,
                   17};  // RPV
    int mats5[] = {24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25,
                   49, 50, 51, 11, 12, 13, 14};  // lower radial reflector
    int mats6[] = {24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25,
                   49, 50, 51, 11, 12, 13, 14};  // top reflector / plate
    int mats7[] = {24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25,
                   49, 50, 51, 11, 12, 13, 14};  // bottom plate
    int mats8[] = {24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25,
                   49, 50, 51, 11, 12, 13, 14};  // bottom nozzle
    int mats9[] = {24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25,
                   49, 50, 51, 11, 12, 13, 14};  // top nozzle
    int mats10[] = {24, 41, 4, 5, 63, 64, 65, 66, 67};  // top of FA's
    int mats11[] = {24, 41, 4, 5, 63, 64, 65, 66, 67};  // bottom FA's

    // H-M large v small dependency
    if (n_isotopes == 68)
        memcpy(mats, mats0_Sml, num_nucs[0] * sizeof(int));
    else
        memcpy(mats, mats0_Lrg, num_nucs[0] * sizeof(int));

    // Copy other materials
    memcpy(mats + *max_num_nucs * 1, mats1, num_nucs[1] * sizeof(int));
    memcpy(mats + *max_num_nucs * 2, mats2, num_nucs[2] * sizeof(int));
    memcpy(mats + *max_num_nucs * 3, mats3, num_nucs[3] * sizeof(int));
    memcpy(mats + *max_num_nucs * 4, mats4, num_nucs[4] * sizeof(int));
    memcpy(mats + *max_num_nucs * 5, mats5, num_nucs[5] * sizeof(int));
    memcpy(mats + *max_num_nucs * 6, mats6, num_nucs[6] * sizeof(int));
    memcpy(mats + *max_num_nucs * 7, mats7, num_nucs[7] * sizeof(int));
    memcpy(mats + *max_num_nucs * 8, mats8, num_nucs[8] * sizeof(int));
    memcpy(mats + *max_num_nucs * 9, mats9, num_nucs[9] * sizeof(int));
    memcpy(mats + *max_num_nucs * 10, mats10, num_nucs[10] * sizeof(int));
    memcpy(mats + *max_num_nucs * 11, mats11, num_nucs[11] * sizeof(int));

    return mats_vector;
}

// Randomizes the concentrations of all nuclides in a variety of materials
static std::vector<double> load_concs(const std::vector<int>& num_nucs, int max_num_nucs) {
    uint64_t seed = STARTING_SEED * STARTING_SEED;
    std::vector<double> concs(12 * max_num_nucs);

    for (int i = 0; i < 12; i++)
        for (int j = 0; j < num_nucs[i]; j++)
            concs[i * max_num_nucs + j] = LCG_random_double(&seed);

    return concs;
}

HostData grid_init(long n_isotopes, long n_gridpoints, int grid_type, int hash_bins) {
    HostData SD;
    SD.n_isotopes = n_isotopes;
    SD.n_gridpoints = n_gridpoints;
    SD.grid_type = grid_type;
    SD.hash_bins = hash_bins;

    // Set the initial seed value
    uint64_t seed = 42;

    ////////////////////////////////////////////////////////////////////
    // Initialize Nuclide Grids
    ////////////////////////////////////////////////////////////////////

    // Initialize Nuclide Grid
    const long length_nuclide_grid = n_isotopes * n_gridpoints;
    SD.nuclide_grid.resize(length_nuclide_grid);
    for (long i = 0; i < length_nuclide_grid; i++) {
        SD.nuclide_grid[i].energy = LCG_random_double(&seed);
        SD.nuclide_grid[i].total_xs = LCG_random_double(&seed);
        SD.nuclide_grid[i].elastic_xs = LCG_random_double(&seed);
        SD.nuclide_grid[i].absorbtion_xs = LCG_random_double(&seed);
        SD.nuclide_grid[i].fission_xs = LCG_random_double(&seed);
        SD.nuclide_grid[i].nu_fission_xs = LCG_random_double(&seed);
    }

    // Sort so that each nuclide has data stored in ascending energy order.
    for (long i = 0; i < n_isotopes; i++)
        qsort(&SD.nuclide_grid[i * n_gridpoints], n_gridpoints, sizeof(NuclideGridPoint), NGP_compare);

    ////////////////////////////////////////////////////////////////////
    // Initialize Acceleration Structure
    ////////////////////////////////////////////////////////////////////

    if (grid_type == UNIONIZED) {
        // Allocate space to hold the union of all nuclide energy data
        const long length_unionized_energy_array = n_isotopes * n_gridpoints;
        SD.unionized_energy_array.resize(length_unionized_energy_array);

        // Copy energy data over from the nuclide energy grid
        for (long i = 0; i < length_unionized_energy_array; i++)
            SD.unionized_energy_array[i] = SD.nuclide_grid[i].energy;

        // Sort unionized energy array
        qsort(SD.unionized_energy_array.data(), length_unionized_energy_array, sizeof(double), double_compare);

        // Allocate space to hold the acceleration grid indices
        SD.index_grid.resize(length_unionized_energy_array * n_isotopes);

        // Generates the double indexing grid
        std::vector<int> idx_low(n_isotopes, 0);
        std::vector<double> energy_high(n_isotopes);

        for (long i = 0; i < n_isotopes; i++)
            energy_high[i] = SD.nuclide_grid[i * n_gridpoints + 1].energy;

        for (long e = 0; e < length_unionized_energy_array; e++) {
            double unionized_energy = SD.unionized_energy_array[e];
            for (long i = 0; i < n_isotopes; i++) {
                if (unionized_energy < energy_high[i])
                    SD.index_grid[e * n_isotopes + i] = idx_low[i];
                else if (idx_low[i] == n_gridpoints - 2)
                    SD.index_grid[e * n_isotopes + i] = idx_low[i];
                else {
                    idx_low[i]++;
                    SD.index_grid[e * n_isotopes + i] = idx_low[i];
                    energy_high[i] = SD.nuclide_grid[i * n_gridpoints + idx_low[i] + 1].energy;
                }
            }
        }
    }

    if (grid_type == HASH) {
        SD.index_grid.resize(static_cast<long>(hash_bins) * n_isotopes);

        double du = 1.0 / hash_bins;

        // For each energy level in the hash table
        for (long e = 0; e < hash_bins; e++) {
            double energy = e * du;

            // We need to determine the bounding energy levels for all isotopes
            for (long i = 0; i < n_isotopes; i++) {
                SD.index_grid[e * n_isotopes + i] = grid_search_nuclide(n_gridpoints, energy, SD.nuclide_grid.data() + i * n_gridpoints, 0, n_gridpoints - 1);
            }
        }
    }

    ////////////////////////////////////////////////////////////////////
    // Initialize Materials and Concentrations
    ////////////////////////////////////////////////////////////////////

    // Set the number of nuclides in each material
    SD.num_nucs = load_num_nucs(n_isotopes);

    // The flattened 2D grid of material data holds a list of nuclide indices for each of the
    // 12 material types, allocated as a full square grid.
    SD.mats = load_mats(SD.num_nucs, n_isotopes, &SD.max_num_nucs);

    // The flattened 2D grid of nuclide concentration data, same layout.
    SD.concs = load_concs(SD.num_nucs, SD.max_num_nucs);

    return SD;
}
