#include "math/entropic_risk.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace shogi::math {

void validate_risk_slope(double risk_slope_c) {
    if (std::isnan(risk_slope_c) || risk_slope_c < 0.0 || risk_slope_c >= shogi::kMaxRiskSlopeC) {
        throw std::invalid_argument("risk_slope_c must satisfy 0 <= c < 2");
    }
}

namespace {

double evaluate_entropic_risk_impl(const ValueDistribution& dist, const Moments& m, double beta) {
    if (!std::isfinite(beta)) {
        throw std::invalid_argument("beta must be finite");
    }

    if (std::abs(beta) < kBetaCumulantThreshold) {
        return m.mean - 0.5 * beta * m.variance + (beta * beta / 6.0) * m.kappa3;
    }

    // Compute M = max_{k: p_k > 0} (-beta * z_k) over positive-mass bins only
    // so that Dirac and extreme distributions never underflow to ln(0).
    double max_arg = -std::numeric_limits<double>::infinity();
    double sum_p = 0.0;
    bool has_positive_mass = false;

    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double p = static_cast<double>(dist.probs[k]);
        if (!std::isfinite(p) || p < 0.0) {
            throw std::invalid_argument("ValueDistribution contains negative or non-finite probability");
        }
        if (p > 0.0) {
            sum_p += p;
            const double arg = -beta * kBinSupports[k];
            if (!has_positive_mass || arg > max_arg) {
                max_arg = arg;
                has_positive_mass = true;
            }
        }
    }

    if (!has_positive_mass || !(sum_p > 0.0)) {
        throw std::invalid_argument("ValueDistribution has no positive probability mass");
    }

    double sum_exp = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double p = static_cast<double>(dist.probs[k]);
        if (p > 0.0) {
            sum_exp += p * std::exp(-beta * kBinSupports[k] - max_arg);
        }
    }

    return -(max_arg + std::log(sum_exp / sum_p)) / beta;
}

} // namespace

double entropic_risk_with_beta(const ValueDistribution& dist, double beta) {
    const Moments m = dist.moments();
    return evaluate_entropic_risk_impl(dist, m, beta);
}

double entropic_risk(const ValueDistribution& dist, double risk_slope_c) {
    validate_risk_slope(risk_slope_c);
    const Moments m = dist.moments();
    const double beta = risk_slope_c * m.mean;
    return evaluate_entropic_risk_impl(dist, m, beta);
}

} // namespace shogi::math
