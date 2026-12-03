#include "math/value_distribution.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shogi::math {

ValueDistribution ValueDistribution::from_logits(const std::array<float, kNumValueBins>& logits) {
    double max_logit = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double v = static_cast<double>(logits[k]);
        if (std::isnan(v)) {
            throw std::invalid_argument("ValueDistribution::from_logits received NaN logit");
        }
        if (v > max_logit) {
            max_logit = v;
        }
    }
    if (!std::isfinite(max_logit)) {
        throw std::invalid_argument("ValueDistribution::from_logits requires at least one finite logit");
    }

    std::array<double, kNumValueBins> weights{};
    double sum_exp = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double w = std::exp(static_cast<double>(logits[k]) - max_logit);
        weights[k] = w;
        sum_exp += w;
    }

    ValueDistribution dist;
    const double inv_sum = 1.0 / sum_exp;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        dist.probs[k] = static_cast<float>(weights[k] * inv_sum);
    }
    return dist;
}

ValueDistribution ValueDistribution::dirac(std::size_t bin) {
    if (bin >= kNumValueBins) {
        throw std::out_of_range("ValueDistribution::dirac bin index out of range");
    }
    ValueDistribution dist;
    dist.probs[bin] = 1.0f;
    return dist;
}

ValueDistribution ValueDistribution::uniform() noexcept {
    ValueDistribution dist;
    constexpr float p = 1.0f / static_cast<float>(kNumValueBins);
    dist.probs.fill(p);
    return dist;
}

ValueDistribution ValueDistribution::mirror() const noexcept {
    ValueDistribution mirrored;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        mirrored.probs[k] = probs[kNumValueBins - 1 - k];
    }
    return mirrored;
}

Moments ValueDistribution::moments() const {
    double sum_p = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double p = static_cast<double>(probs[k]);
        if (!std::isfinite(p) || p < 0.0) {
            throw std::invalid_argument("ValueDistribution contains negative or non-finite probability");
        }
        sum_p += p;
    }
    if (!(sum_p > 0.0)) {
        throw std::invalid_argument("ValueDistribution has zero total probability mass");
    }

    const double inv_sum_p = 1.0 / sum_p;

    double mean = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double p = static_cast<double>(probs[k]) * inv_sum_p;
        mean += p * kBinSupports[k];
    }

    double variance = 0.0;
    double kappa3 = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        const double p = static_cast<double>(probs[k]) * inv_sum_p;
        const double d = kBinSupports[k] - mean;
        const double d2 = d * d;
        variance += p * d2;
        kappa3 += p * d2 * d;
    }

    return Moments{mean, variance, kappa3};
}

} // namespace shogi::math
