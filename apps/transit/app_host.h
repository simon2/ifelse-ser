// The light curves of the known transiting planets: the orbits are those of the NASA Exoplanet
// Archive, and every planet gets 1000 moments in a window twice as long as its transit.
#pragma once
struct AppData {
    unsigned n = 0;
    std::vector<double> distance, planet;
    static constexpr double c1 = 0.1, c2 = 0.3;   // the example in batman's documentation

    AppData(unsigned size, const std::string& order) {
        std::ifstream f("transit/data/planets.csv");
        if (!f) throw std::runtime_error("transit/data/planets.csv is missing, run fetch.sh");
        std::string line;
        std::getline(f, line);
        std::vector<double> d, k;
        unsigned planets = 0, grazing = 0;
        constexpr unsigned moments = 1000;
        while (std::getline(f, line)) {
            // The name is quoted; six numbers follow, the last two may be empty.
            std::stringstream fields(line.substr(line.rfind('"') + 2));
            double v[6] = {0, 0, 0, 0, 0, 90};
            std::string field;
            for (double& x : v) if (std::getline(fields, field, ',') && !field.empty()) x = std::stod(field);
            const double period = v[0], a = v[1], radius = v[2], inc = v[3] * M_PI / 180, e = v[4], w = v[5] * M_PI / 180;
            const double towards = (1 - e * e) / (1 + e * std::sin(w)), b = a * std::cos(inc) * towards;
            const double chord = (1 + radius) * (1 + radius) - b * b;
            if (!(period > 0) || !(a > 1) || !(radius > 0) || e >= 1 || chord <= 0) { ++grazing; continue; }
            const double half = period / (2 * M_PI) * std::asin(std::min(1.0, std::sqrt(chord) / (a * std::sin(inc)))) * towards / std::sqrt(1 - e * e) * 2;
            for (unsigned m = 0; m < moments; ++m) {
                d.push_back(rsky((2.0 * m / (moments - 1) - 1) * half, 0.0, period, a, inc, e, w, 1));
                k.push_back(radius);
            }
            ++planets;
        }
        n = size == 0 ? static_cast<unsigned>(d.size()) : std::min<unsigned>(size, static_cast<unsigned>(d.size()));
        const auto o = task_order(n, order);
        distance.resize(n); planet.resize(n);
        for (unsigned i = 0; i < n; ++i) { distance[i] = d[o[i]]; planet[i] = k[o[i]]; }
        std::cerr << planets << " planets (" << grazing << " left out: the listed orbit misses the star), " << moments << " moments each\n";
    }
    Inputs host_inputs() const { return {distance.data(), planet.data(), c1, c2}; }
    Inputs device_inputs() const { return {to_device(distance), to_device(planet), c1, c2}; }

    // Reference: the light the planet hides, added up over narrow rings of the star. A ring of
    // radius r has the share acos((d^2 + r^2 - p^2) / (2 d r)) / pi of its length covered.
    static double reference(double d, double p) {
        constexpr int steps = 20000;
        double hidden = 0;
        const double lo = std::max(0.0, d - p), hi = std::min(1.0, d + p);
        if (hi <= lo) return 1.0;
        for (int k = 0; k < steps; ++k) {
            // Points crowd at both ends, where the integrand has infinite slope.
            const double t = M_PI * (k + 0.5) / steps, r = lo + (hi - lo) * 0.5 * (1 - std::cos(t));
            const double weight = (hi - lo) * 0.5 * std::sin(t) * M_PI / steps;
            const double c = (d * d + r * r - p * p) / (2 * d * r);
            const double share = r + d <= p ? 1.0 : std::acos(std::min(1.0, std::max(-1.0, c))) / M_PI;
            const double mu = std::sqrt(1 - r * r);
            hidden += weight * 2 * M_PI * r * share * (1 - c1 * (1 - mu) - c2 * (1 - mu) * (1 - mu));
        }
        // Inside d < p the rings up to p - d are covered whole.
        if (d < p) {
            const double r0 = std::min(1.0, p - d);
            const auto full = [](double r) { double s = 0; for (int k = 0; k < steps; ++k) { const double x = r * (k + 0.5) / steps, m = std::sqrt(1 - x * x); s += 2 * M_PI * x * (1 - c1 * (1 - m) - c2 * (1 - m) * (1 - m)) * r / steps; } return s; };
            if (lo > 0) return 1.0 - (hidden + full(std::min(r0, lo))) / (M_PI * (1 - c1 / 3 - c2 / 6));
        }
        return 1.0 - hidden / (M_PI * (1 - c1 / 3 - c2 / 6));
    }
    void verify(const std::vector<Result>& r) const {
        const unsigned every = n / 20000 + 1;
        std::vector<double> error(n);
        host_parallel(n, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) if (i % every == 0) error[i] = std::abs(r[i].flux - reference(distance[i], planet[i]));
        });
        const size_t worst = static_cast<size_t>(std::max_element(error.begin(), error.end()) - error.begin());
        std::cerr << (n + every - 1) / every << " moments against the sum over rings: largest difference " << error[worst]
                  << " (distance " << distance[worst] << ", planet " << planet[worst] << ")\n";
        if (!(error[worst] < 1e-5)) throw std::runtime_error("the brightness differs from the reference");
    }
};
