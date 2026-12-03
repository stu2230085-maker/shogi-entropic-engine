#pragma once

#include "math/value_distribution.hpp"
#include "version.hpp"

namespace shogi::math {

/// Threshold |beta| below which the 3rd-order cumulant approximation is used.
inline constexpr double kBetaCumulantThreshold = 1e-3;

/// Validates that the risk slope c satisfies 0 <= c < 2 (and is finite).
/// Throws std::invalid_argument otherwise.
void validate_risk_slope(double risk_slope_c);

/// Evaluates the entropic risk measure rho_beta(nu) for an explicit inverse temperature beta.
/// Uses Log-Sum-Exp over positive-mass bins for |beta| >= 1e-3 and the 3rd-order cumulant
/// expansion mu - (beta/2)*sigma^2 + (beta^2/6)*kappa_3 for |beta| < 1e-3.
[[nodiscard]] double entropic_risk_with_beta(const ValueDistribution& dist, double beta);

/// Evaluates the zero-sum entropic risk measure rho(nu) with beta(mu) = c * mu.
/// Throws std::invalid_argument if c is NaN, c < 0, or c >= 2.
[[nodiscard]] double entropic_risk(
    const ValueDistribution& dist,
    double risk_slope_c = shogi::kDefaultRiskSlopeC);

} // namespace shogi::math
