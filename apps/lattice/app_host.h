// The pore space of a sandstone, with periodic boundaries and a constant force along x. The
// flow has developed for some steps before the measured one.
#pragma once
struct AppData {
    static constexpr size_t cells = size_t(kSide) * kSide * kSide;
    static constexpr float force = 1e-5f;
    static constexpr unsigned warm_up = 20;      // even, so that the measured step is an even one
    unsigned n = 0;
    std::vector<unsigned char> flags;
    std::vector<unsigned> cell;
    std::vector<fpxx> start;
    mutable fpxx* device_fi = nullptr;

    template<class L> static void step(std::vector<fpxx>& fi, const std::vector<unsigned char>& flags, unsigned long long t, float fx) {
        host_parallel(flags.size(), [&](size_t a, size_t b) {
            for (size_t k = a; k < b; ++k) L::stream_collide(static_cast<unsigned>(k), fi.data(), nullptr, nullptr, flags.data(), t, fx, 0.0f, 0.0f);
        });
    }

    AppData(unsigned size, const std::string& order) : flags(cells), start(19 * cells) {
        std::ifstream f("lattice/data/rock.bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(flags.data()), static_cast<std::streamsize>(flags.size()));
        if (!f) throw std::runtime_error("lattice/data/rock.bin is missing or incomplete, run fetch.sh");
        std::memset(static_cast<void*>(start.data()), 0, start.size() * sizeof(fpxx));   // fluid at rest
        for (unsigned t = 0; t < warm_up; ++t) step<Rock>(start, flags, t, force);
        n = size == 0 ? static_cast<unsigned>(cells) : std::min<unsigned>(size, static_cast<unsigned>(cells));
        if (order != "file") cell = task_order(n, order);
        const size_t solid = std::accumulate(flags.begin(), flags.end(), size_t{0});
        std::cerr << "rock of " << kSide << "^3 cells, pore space " << 1.0 - double(solid) / cells << '\n';
    }
    Inputs host_inputs() const { return {cell.empty() ? nullptr : cell.data(), nullptr, flags.data(), warm_up, force}; }
    Inputs device_inputs() const {
        device_fi = const_cast<fpxx*>(to_device(start));
        return {cell.empty() ? nullptr : to_device(cell), device_fi, to_device(flags), warm_up, force};
    }
    void reset_state() const {
        if (cudaMemcpy(device_fi, start.data(), start.size() * sizeof(fpxx), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("resetting the state failed");
    }
    const unsigned* state() const { return reinterpret_cast<const unsigned*>(device_fi); }
    size_t state_words() const { return start.size() * sizeof(fpxx) / 4; }

    // Two references: the flow between two plates, which is known exactly, computed on the host
    // with the same functions, and the measured step on the host against the one on the device.
    // The channel is narrow: in a wide one the rounding of the 16-bit storage outweighs the force.
    void verify(const std::vector<Result>&) const {
        constexpr unsigned width = 8;
        using Channel = Lattice<4, width + 2, 4>;
        std::vector<unsigned char> walls(4 * (width + 2) * 4);
        for (size_t k = 0; k < walls.size(); ++k) { const size_t y = k / 4 % (width + 2); walls[k] = y == 0 || y == width + 1; }
        std::vector<fpxx> fi(19 * walls.size());
        std::memset(static_cast<void*>(fi.data()), 0, fi.size() * sizeof(fpxx));
        const double fastest = 0.05;
        const float fx = static_cast<float>(8 * kViscosity * fastest / (width * width));
        constexpr unsigned steps = 4000;
        for (unsigned t = 0; t < steps; ++t)
            for (unsigned k = 0; k < walls.size(); ++k) Channel::stream_collide(k, fi.data(), nullptr, nullptr, walls.data(), t, fx, 0.0f, 0.0f);
        double worst = 0;
        for (unsigned y = 1; y <= width; ++y) {
            unsigned j[19];
            float f[19], rho, ux, uy, uz;
            Channel::neighbors(4 * y, j);
            Channel::load_f(4 * y, f, fi.data(), j, steps);
            Channel::calculate_rho_u(f, &rho, &ux, &uy, &uz);
            const double r = (y - 0.5 - width / 2.0) / (width / 2.0);
            worst = std::max(worst, std::abs(ux + 0.5 * fx / rho - fastest * (1 - r * r)) / fastest);
        }
        std::vector<fpxx> expected(start), actual(start.size());
        if (n == cells) step<Rock>(expected, flags, warm_up, force);
        if (cudaMemcpy(actual.data(), device_fi, actual.size() * sizeof(fpxx), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("reading the state failed");
        std::vector<size_t> wrong(64);
        for (size_t part = 0; part < 64; ++part)
            wrong[part] = std::memcmp(expected.data() + expected.size() / 64 * part, actual.data() + expected.size() / 64 * part, expected.size() / 64 * sizeof(fpxx)) != 0;
        const size_t bad = std::accumulate(wrong.begin(), wrong.end(), size_t{0});
        std::cerr << "flow between plates: largest difference from the parabola " << worst << " of the peak; step on host and device "
                  << (bad ? "differ" : "identical") << '\n';
        if (!(worst < 0.01) || (n == cells && bad)) throw std::runtime_error("the lattice Boltzmann step is not right");
    }
};
