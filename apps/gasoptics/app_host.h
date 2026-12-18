// The atmospheres of prepare.py. The tasks are ordered as the original computes them: g-point
// after g-point, and for each of them column after column.
#pragma once
struct AppData {
    unsigned n = 0, all = 0;
    std::vector<int> size;                          // columns, layers, g-points, temperatures, mixtures, index of water vapour
    struct Minor { std::vector<Float> kminor; std::vector<int> limits, first_last, density, complement, idx, scaling, start; } minor[2];
    std::vector<int> band_of_gpt, jtemp, tropo, jeta;
    std::vector<Float> play, tlay, col_gas, fminor, reference;
    std::vector<unsigned> task, sample;

    template<class T> static void read(std::ifstream& f, std::vector<T>& v) {
        std::uint64_t count = 0;
        f.read(reinterpret_cast<char*>(&count), sizeof count);
        if (f) v.resize(count);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
        if (!f) throw std::runtime_error("gasoptics/data/atmosphere.bin is missing or incomplete, run fetch.sh");
    }

    AppData(unsigned limit, const std::string& order) {
        std::ifstream f("gasoptics/data/atmosphere.bin", std::ios::binary);
        read(f, size);
        for (auto& m : minor) {
            read(f, m.kminor); read(f, m.limits); read(f, m.first_last); read(f, m.density);
            read(f, m.complement); read(f, m.idx); read(f, m.scaling); read(f, m.start);
        }
        read(f, band_of_gpt); read(f, play); read(f, tlay); read(f, col_gas); read(f, jtemp); read(f, tropo);
        read(f, fminor); read(f, jeta); read(f, sample); read(f, reference);
        all = static_cast<unsigned>(size[0] * size[1] * size[2]);
        n = limit == 0 ? all : std::min(limit, all);
        if (order == "file") return;
        task = task_order(all, order);
        task.resize(n);
    }

    template<class Place> Inputs inputs(Place at) const {
        const auto tables = [&](const Minor& m) {
            return MinorTables{at(m.kminor), at(m.limits), at(m.first_last), at(m.density), at(m.complement), at(m.idx), at(m.scaling), at(m.start)};
        };
        return {task.empty() ? nullptr : at(task), size[0], size[1], size[3], size[4], size[5], {tables(minor[0]), tables(minor[1])},
                at(band_of_gpt), at(play), at(tlay), at(col_gas), at(jtemp), at(tropo), at(fminor), at(jeta)};
    }
    Inputs host_inputs() const { return inputs([](const auto& v) { return v.data(); }); }
    Inputs device_inputs() const { return inputs([](const auto& v) { return to_device(v); }); }

    // Reference: the optical depths prepare.py computed, gas by gas, for a sample of the tasks.
    void verify(const std::vector<Result>& r) const {
        std::vector<unsigned> where;
        if (!task.empty()) {
            where.assign(all, ~0u);
            for (unsigned i = 0; i < n; ++i) where[task[i]] = i;
        }
        double worst = 0;
        size_t checked = 0;
        for (size_t k = 0; k < sample.size(); ++k) {
            const unsigned i = where.empty() ? sample[k] : where[sample[k]];
            if (i >= n) continue;
            ++checked;
            const double a = r[i].tau, b = reference[k];
            if (a != b) worst = std::max(worst, std::abs(a - b) / std::max(std::abs(a), std::abs(b)));
        }
        std::cerr << size[0] << " columns, " << size[1] << " layers, " << size[2] << " g-points; " << checked
                  << " optical depths against prepare.py: largest relative difference " << worst << '\n';
        if (!(worst < 1e-9)) throw std::runtime_error("the optical depths differ from the reference");
    }
};
