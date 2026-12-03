#pragma once

#include <array>
#include <cstddef>

#include "version.hpp"

namespace shogi::math {

inline constexpr std::size_t kNumValueBins = shogi::kValueDistBins;

/// Midpoint support z_k = -1 + (2k + 1) / K for k = 0..63.
/// Satisfies exact mirror symmetry z_{K - 1 - k} = -z_k.
constexpr double bin_support(std::size_t k) noexcept {
    return -1.0 + (2.0 * static_cast<double>(k) + 1.0) / static_cast<double>(kNumValueBins);
}

constexpr std::array<double, kNumValueBins> make_bin_support_table() noexcept {
    std::array<double, kNumValueBins> table{};
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        table[k] = bin_support(k);
    }
    return table;
}

inline constexpr std::array<double, kNumValueBins> kBinSupports = make_bin_support_table();

/// Central moments of a discrete probability measure on [-1, 1], computed in double precision.
struct Moments {
    double mean = 0.0;      ///< mu = E[Z]
    double variance = 0.0;  ///< sigma^2 = E[(Z - mu)^2]
    double kappa3 = 0.0;    ///< kappa_3 = E[(Z - mu)^3]
};

/// 64-bin discrete probability measure nu in Delta^{63} over midpoint support [-63/64, 63/64].
struct ValueDistribution {
    std::array<float, kNumValueBins> probs{};

    constexpr ValueDistribution() noexcept = default;
    constexpr explicit ValueDistribution(const std::array<float, kNumValueBins>& p) noexcept
        : probs(p) {}

    /// Constructs a normalized probability distribution from raw logits using Log-Sum-Exp Softmax.
    static ValueDistribution from_logits(const std::array<float, kNumValueBins>& logits);

    /// Constructs a Dirac delta distribution concentrated on a single bin (throws std::out_of_range if bin >= 64).
    static ValueDistribution dirac(std::size_t bin);

    /// Constructs a uniform distribution (p_k = 1/64 for all k).
    static ValueDistribution uniform() noexcept;

    /// Returns the mirrored distribution nu^sharp where (nu^sharp)_k = p_{63 - k}.
    [[nodiscard]] ValueDistribution mirror() const noexcept;

    /// Computes mean, variance, and 3rd central moment in double precision.
    /// Throws std::invalid_argument if total probability mass is not positive or contains negative/NaN values.
    [[nodiscard]] Moments moments() const;

    [[nodiscard]] constexpr float operator[](std::size_t k) const noexcept { return probs[k]; }
    [[nodiscard]] constexpr float& operator[](std::size_t k) noexcept { return probs[k]; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return kNumValueBins; }
};

} // namespace shogi::math
