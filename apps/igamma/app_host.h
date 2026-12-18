// Arguments: a and x independent, both spread evenly on a logarithmic scale from 0.1 to 1000.
#pragma once
struct AppData {
    unsigned n;
    std::vector<double> a, x;

    AppData(unsigned size, const std::string&) : n(size == 0 ? 1u << 20 : size), a(n), x(n) {
        std::mt19937_64 rng(2026);
        std::uniform_real_distribution<double> u(std::log(0.1), std::log(1000.0));
        for (unsigned i = 0; i < n; ++i) { a[i] = std::exp(u(rng)); x[i] = std::exp(u(rng)); }
    }
    Inputs host_inputs() const { return {a.data(), x.data()}; }
    Inputs device_inputs() const { return {to_device(a), to_device(x)}; }

    // Reference: the two textbook expansions in extended precision (113 bits on aarch64), the
    // series of the lower function for x < a + 1 and Lentz's continued fraction otherwise.
    static long double reference(long double a, long double x) {
        const long double front = expl(a * logl(x) - x - lgammal(a));
        const long double eps = 1e-30L;
        if (x < a + 1) {
            long double term = 1 / a, sum = term;
            for (int k = 1; k < 200000; ++k) { term *= x / (a + k); sum += term; if (term < sum * eps) break; }
            return 1 - sum * front;
        }
        long double b = x + 1 - a, c = 1e300L, d = 1 / b, h = d;
        for (int k = 1; k < 200000; ++k) {
            const long double an = -k * (k - a);
            b += 2;
            d = an * d + b; if (fabsl(d) < 1e-300L) d = 1e-300L;
            c = b + an / c; if (fabsl(c) < 1e-300L) c = 1e-300L;
            d = 1 / d;
            const long double del = d * c;
            h *= del;
            if (fabsl(del - 1) < eps) break;
        }
        return front * h;
    }
    void verify(const std::vector<Result>& r) const {
        const unsigned step = n / 20000 + 1;
        double worst = 0.0, worst_small = 0.0;
        size_t checked = 0;
        for (unsigned i = 0; i < n; i += step) {
            const long double q = reference(a[i], x[i]);
            if (!(r[i].q == r[i].q)) throw std::runtime_error("a value is not a number");
            worst = std::max(worst, static_cast<double>(fabsl(r[i].q - q)));
            if (q > 1e-250L) worst_small = std::max(worst_small, static_cast<double>(fabsl(r[i].q / q - 1)));
            ++checked;
        }
        std::cerr << checked << " values against extended precision: largest error " << worst << ", largest relative error "
                  << worst_small << '\n';
        if (worst > 1e-9) throw std::runtime_error("the values are not accurate");
    }
};
