// Orbits drawn from the default priors of orbitize!: the eccentricity uniform between 0 and 1,
// the phase uniform over the orbit.
#pragma once
struct AppData {
    unsigned n;
    std::vector<double> manom, ecc;

    AppData(unsigned size, const std::string&) : n(size == 0 ? 1u << 22 : size), manom(n), ecc(n) {
        std::mt19937_64 rng(2026);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (unsigned i = 0; i < n; ++i) { manom[i] = u(rng) * 2 * M_PI; ecc[i] = u(rng); }
    }
    Inputs host_inputs() const { return {manom.data(), ecc.data()}; }
    Inputs device_inputs() const { return {to_device(manom), to_device(ecc)}; }

    // Reference: the root of the equation by bisection in extended precision.
    void verify(const std::vector<Result>& r) const {
        std::vector<double> error(n), residual(n);
        host_parallel(n, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) {
                residual[i] = std::abs(r[i].eanom - ecc[i] * std::sin(r[i].eanom) - manom[i]);
                if (i % 64) continue;
                long double lo = 0, hi = 2 * 3.141592653589793238462643383279502884L;
                for (int k = 0; k < 100; ++k) {
                    const long double mid = (lo + hi) / 2;
                    (mid - ecc[i] * sinl(mid) < manom[i] ? lo : hi) = mid;
                }
                error[i] = static_cast<double>(fabsl(r[i].eanom - lo));
            }
        });
        const double worst = *std::max_element(error.begin(), error.end()), worst_residual = *std::max_element(residual.begin(), residual.end());
        std::cerr << "largest residual of the equation " << worst_residual << ", largest difference from the bisected root "
                  << worst << " (" << (n + 63) / 64 << " orbits)\n";
        if (!(worst_residual < 1e-7)) throw std::runtime_error("Kepler's equation is not solved");
    }
};
