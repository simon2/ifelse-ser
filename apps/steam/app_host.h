// States spread evenly over the range of the formulation below 800 degrees Celsius: 273.15 to
// 1073.15 K and 0.1 to 100 MPa.
#pragma once
#include "upstream/IF97.h"

struct AppData {
    unsigned n;
    std::vector<State> states;

    AppData(unsigned size, const std::string&) : n(size == 0 ? 1u << 20 : size), states(n) {
        std::mt19937_64 rng(2026);
        std::uniform_real_distribution<double> T(273.15, 1073.15), p(0.1, 100.0);
        for (auto& s : states) { s.T = T(rng); s.p = p(rng); }
    }
    Inputs host_inputs() const { return {states.data()}; }
    Inputs device_inputs() const { return {to_device(states)}; }

    // Reference: the values printed in the IAPWS release for the three large regions, and the
    // unchanged upstream library on the host for a sample of the states.
    void verify(const std::vector<Result>& r) const {
        const double table[][3] = {   // T in K, p in MPa, specific volume in m^3/kg
            {300, 3, 0.100215168e-2}, {300, 80, 0.971180894e-3}, {500, 3, 0.120241800e-2},
            {300, 0.0035, 0.394913866e2}, {700, 0.0035, 0.923015898e2}, {700, 30, 0.542946619e-2},
            {1500, 0.5, 0.138455090e1}, {1500, 30, 0.230761299e-1}, {2000, 30, 0.311385219e-1}};
        double worst_table = 0.0;
        for (const auto& t : table)
            worst_table = std::max(worst_table, std::fabs(1.0 / density_in(region_of(t[0], t[1]), t[0], t[1]) / t[2] - 1));
        double worst = 0.0;
        size_t checked = 0;
        for (unsigned i = 0; i < n; i += n / 200000 + 1, ++checked) {
            const double rho = IF97::rhomass_Tp(states[i].T, states[i].p * 1e6);
            worst = std::max(worst, std::fabs(r[i].rho / rho - 1));
        }
        std::cerr << "largest relative difference: 9 published values " << worst_table << ", " << checked
                  << " states against the upstream library " << worst << '\n';
        if (!(worst_table < 1e-8) || !(worst < 1e-9)) throw std::runtime_error("the densities are wrong");
    }
};
