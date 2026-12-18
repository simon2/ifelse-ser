// The published test set of GeographicLib (GeodTest.dat, Charles Karney, 500000 geodesics
// with distances accurate to 0.1 pm): random pairs and eight groups of difficult ones.
#pragma once
struct AppData {
    unsigned n = 0;
    std::vector<PlacePair> pairs;
    std::vector<double> distance;
    std::vector<geod_geodesic> ellipsoid;

    AppData(unsigned size, const std::string& order) : ellipsoid(1) {
        geod_init(&ellipsoid[0], 6378137.0, 1 / 298.257223563);
        FILE* f = std::fopen("geodesic/data/GeodTest.dat", "r");
        if (!f) throw std::runtime_error("geodesic/data/GeodTest.dat is missing, run fetch.sh");
        std::vector<PlacePair> all;
        std::vector<double> s;
        double v[10];
        while (std::fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8, v + 9) == 10) {
            all.push_back({v[0], v[1], v[3], v[4]});
            s.push_back(v[6]);
        }
        std::fclose(f);
        n = size == 0 ? static_cast<unsigned>(all.size()) : std::min<unsigned>(size, static_cast<unsigned>(all.size()));
        for (unsigned i : task_order(n, order)) { pairs.push_back(all[i]); distance.push_back(s[i]); }
    }
    Inputs host_inputs() const { return {pairs.data(), ellipsoid.data()}; }
    Inputs device_inputs() const { return {to_device(pairs), to_device(ellipsoid)}; }
    void verify(const std::vector<Result>& r) const {
        double worst = 0.0, sum = 0.0;
        for (unsigned i = 0; i < n; ++i) {
            const double e = std::fabs(r[i].s12 - distance[i]);
            if (!(e < 1.0)) throw std::runtime_error("distance of pair " + std::to_string(i) + " is wrong");
            worst = std::max(worst, e);
            sum += e;
        }
        std::cerr << "distance against the published value: largest error " << worst * 1e9 << " nm, mean " << sum / n * 1e9 << " nm\n";
        if (worst > 1e-7) throw std::runtime_error("the distances are less accurate than the library states");
    }
};
