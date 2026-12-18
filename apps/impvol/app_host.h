// Option prices computed from known volatilities: 5 to 120 percent, one week to three years,
// strikes up to four standard deviations out of the money.
#pragma once
struct AppData {
    unsigned n;
    std::vector<Quote> quotes;
    std::vector<double> s;

    AppData(unsigned size, const std::string&) : n(size == 0 ? 1u << 20 : size), quotes(n), s(n) {
        std::mt19937_64 rng(2026);
        std::uniform_real_distribution<double> sigma(0.05, 1.2), T(1.0 / 52, 3.0), z(0.01, 4.0);
        for (unsigned i = 0; i < n; ++i) {
            s[i] = sigma(rng) * std::sqrt(T(rng));
            quotes[i].x = -z(rng) * s[i];
            quotes[i].beta = normalised_black_call(quotes[i].x, s[i]);
        }
    }
    Inputs host_inputs() const { return {quotes.data()}; }
    Inputs device_inputs() const { return {to_device(quotes)}; }
    void verify(const std::vector<Result>& r) const {
        double worst = 0.0;
        for (unsigned i = 0; i < n; ++i) worst = std::max(worst, std::fabs(r[i].s / s[i] - 1));
        std::cerr << "volatility recovered from the price: largest relative error " << worst << '\n';
        if (!(worst < 1e-10)) throw std::runtime_error("the volatilities are wrong");
    }
};
