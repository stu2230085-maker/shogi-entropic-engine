#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "math/entropic_risk.hpp"
#include "math/value_distribution.hpp"
#include "math/variational_mcts.hpp"

namespace {

using namespace shogi::math;

// Helper to create a random ValueDistribution from logits with configurable scale.
ValueDistribution make_random_dist(std::mt19937_64& rng, double logit_scale) {
    std::normal_distribution<double> normal(0.0, logit_scale);
    std::array<float, kNumValueBins> logits{};
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        logits[k] = static_cast<float>(normal(rng));
    }
    return ValueDistribution::from_logits(logits);
}

TEST(ValueDistributionTest, MidpointSupportAndMirrorSymmetry) {
    EXPECT_EQ(kNumValueBins, 64u);
    EXPECT_DOUBLE_EQ(kBinSupports[0], -63.0 / 64.0);
    EXPECT_DOUBLE_EQ(kBinSupports[31], -1.0 / 64.0);
    EXPECT_DOUBLE_EQ(kBinSupports[32], 1.0 / 64.0);
    EXPECT_DOUBLE_EQ(kBinSupports[63], 63.0 / 64.0);

    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        EXPECT_DOUBLE_EQ(kBinSupports[k], bin_support(k));
        EXPECT_DOUBLE_EQ(kBinSupports[kNumValueBins - 1 - k], -kBinSupports[k]);
    }
}

TEST(ValueDistributionTest, FromLogitsNumericalStability) {
    std::array<float, kNumValueBins> large_logits{};
    std::array<float, kNumValueBins> small_logits{};
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        large_logits[k] = 1000.0f + static_cast<float>(k) * 0.1f;
        small_logits[k] = -1000.0f + static_cast<float>(k) * 0.1f;
    }

    const ValueDistribution d1 = ValueDistribution::from_logits(large_logits);
    const ValueDistribution d2 = ValueDistribution::from_logits(small_logits);

    double sum1 = 0.0;
    double sum2 = 0.0;
    for (std::size_t k = 0; k < kNumValueBins; ++k) {
        ASSERT_TRUE(std::isfinite(d1[k]));
        ASSERT_TRUE(std::isfinite(d2[k]));
        EXPECT_GE(d1[k], 0.0f);
        EXPECT_NEAR(d1[k], d2[k], 1e-6f);
        sum1 += d1[k];
        sum2 += d2[k];
    }
    EXPECT_NEAR(sum1, 1.0, 1e-5);
    EXPECT_NEAR(sum2, 1.0, 1e-5);
}

TEST(ValueDistributionTest, DiracUniformAndMirrorMoments) {
    for (std::size_t bin : {0u, 15u, 31u, 32u, 63u}) {
        const ValueDistribution d = ValueDistribution::dirac(bin);
        const Moments m = d.moments();
        EXPECT_DOUBLE_EQ(m.mean, kBinSupports[bin]);
        EXPECT_DOUBLE_EQ(m.variance, 0.0);
        EXPECT_DOUBLE_EQ(m.kappa3, 0.0);
    }

    const ValueDistribution u = ValueDistribution::uniform();
    const Moments mu = u.moments();
    EXPECT_NEAR(mu.mean, 0.0, 1e-15);
    EXPECT_GT(mu.variance, 0.0);
    EXPECT_NEAR(mu.kappa3, 0.0, 1e-15);

    std::mt19937_64 rng(42);
    const ValueDistribution d = make_random_dist(rng, 2.0);
    const ValueDistribution dm = d.mirror();
    const Moments m1 = d.moments();
    const Moments m2 = dm.moments();
    EXPECT_NEAR(m2.mean, -m1.mean, 1e-14);
    EXPECT_NEAR(m2.variance, m1.variance, 1e-14);
    EXPECT_NEAR(m2.kappa3, -m1.kappa3, 1e-14);
}

TEST(EntropicRiskTest, ZeroSumAntisymmetryOver2000RandomDistributions) {
    std::mt19937_64 rng(20250101);
    constexpr int kNumTrials = 2000;
    const std::array<double, 4> slopes = {0.0, 0.5, 1.5, 1.99};

    for (int i = 0; i < kNumTrials; ++i) {
        // Vary logit scale to cover near-uniform, moderate, and sharp distributions.
        const double scale = (i % 4 == 0) ? 0.05 : (i % 4 == 1) ? 1.0 : (i % 4 == 2) ? 5.0 : 20.0;
        const ValueDistribution dist = make_random_dist(rng, scale);
        const ValueDistribution mirrored = dist.mirror();

        const double c = slopes[static_cast<std::size_t>(i) % slopes.size()];
        const double rho = entropic_risk(dist, c);
        const double rho_mirror = entropic_risk(mirrored, c);

        ASSERT_TRUE(std::isfinite(rho));
        ASSERT_TRUE(std::isfinite(rho_mirror));
        EXPECT_LT(std::abs(rho_mirror + rho), 1e-6)
            << "Failed at trial " << i << " with c=" << c;
        EXPECT_GE(rho, kBinSupports[0] - 1e-12);
        EXPECT_LE(rho, kBinSupports[kNumValueBins - 1] + 1e-12);
    }
}

TEST(EntropicRiskTest, ContinuityAtCumulantThresholdBoundaries) {
    std::mt19937_64 rng(12345);
    constexpr double eps = kBetaCumulantThreshold; // 1e-3
    constexpr double delta = 1e-6;

    for (int i = 0; i < 50; ++i) {
        const ValueDistribution dist = make_random_dist(rng, 2.5);

        // Positive boundary: +1e-3 - 1e-6 (cumulant) vs +1e-3 + 1e-6 (exact Log-Sum-Exp)
        const double rho_pos_below = entropic_risk_with_beta(dist, eps - delta);
        const double rho_pos_above = entropic_risk_with_beta(dist, eps + delta);
        EXPECT_LT(std::abs(rho_pos_above - rho_pos_below), 2e-6)
            << "Discontinuity at +1e-3 for trial " << i;

        // Negative boundary: -1e-3 + 1e-6 (cumulant) vs -1e-3 - 1e-6 (exact Log-Sum-Exp)
        const double rho_neg_above = entropic_risk_with_beta(dist, -eps + delta);
        const double rho_neg_below = entropic_risk_with_beta(dist, -eps - delta);
        EXPECT_LT(std::abs(rho_neg_above - rho_neg_below), 2e-6)
            << "Discontinuity at -1e-3 for trial " << i;
    }

    // Also verify continuity through entropic_risk(dist, c) where beta = c * mu crosses +-1e-3.
    const double c = shogi::kDefaultRiskSlopeC; // 1.5
    const double target_mu_pos = eps / c;
    auto make_two_point_with_mean = [](double target_mu) {
        // p * z_63 + (1 - p) * z_0 = target_mu, where z_63 = -z_0 = 63/64.
        const double p_hi = (target_mu - kBinSupports[0]) / (kBinSupports[63] - kBinSupports[0]);
        ValueDistribution d;
        d[0] = static_cast<float>(1.0 - p_hi);
        d[63] = static_cast<float>(p_hi);
        return d;
    };

    const ValueDistribution d_pos_below = make_two_point_with_mean(target_mu_pos - delta / c);
    const ValueDistribution d_pos_above = make_two_point_with_mean(target_mu_pos + delta / c);
    EXPECT_LT(std::abs(entropic_risk(d_pos_above, c) - entropic_risk(d_pos_below, c)), 5e-6);

    const ValueDistribution d_neg_below = make_two_point_with_mean(-target_mu_pos - delta / c);
    const ValueDistribution d_neg_above = make_two_point_with_mean(-target_mu_pos + delta / c);
    EXPECT_LT(std::abs(entropic_risk(d_neg_above, c) - entropic_risk(d_neg_below, c)), 5e-6);
}

TEST(EntropicRiskTest, TranslationMonotonicityForValidRiskSlopes) {
    const std::array<double, 6> slopes = {0.0, 0.5, 1.0, 1.5, 1.9, 1.99};

    // Build a collection of distributions supported on bins [0..62] so we can shift right by +1 bin.
    std::vector<ValueDistribution> base_dists;

    // 1. Extreme high-variance 2-point distributions (worst case for Popoviciu bound).
    for (double p_right : {0.1, 0.3, 0.5, 0.7, 0.9}) {
        ValueDistribution d;
        d[0] = static_cast<float>(1.0 - p_right);
        d[62] = static_cast<float>(p_right);
        base_dists.push_back(d);
    }

    // 2. Random distributions truncated to [0..62].
    std::mt19937_64 rng(777);
    for (int i = 0; i < 50; ++i) {
        ValueDistribution d = make_random_dist(rng, 2.0);
        d[63] = 0.0f;
        base_dists.push_back(d);
    }

    for (double c : slopes) {
        for (const ValueDistribution& orig : base_dists) {
            ValueDistribution shifted;
            for (std::size_t k = 0; k < kNumValueBins - 1; ++k) {
                shifted[k + 1] = orig[k];
            }
            const double rho_orig = entropic_risk(orig, c);
            const double rho_shifted = entropic_risk(shifted, c);
            EXPECT_GT(rho_shifted, rho_orig) << "Monotonicity violated for c=" << c;
        }
    }
}

TEST(EntropicRiskTest, ExtremeDistributionsNumericalStability) {
    // Dirac distributions at bins 0, 31, 32, 63.
    for (std::size_t bin : {0u, 31u, 32u, 63u}) {
        const ValueDistribution d = ValueDistribution::dirac(bin);
        for (double c : {0.0, 1.5, 1.99}) {
            const double rho = entropic_risk(d, c);
            ASSERT_TRUE(std::isfinite(rho));
            EXPECT_NEAR(rho, kBinSupports[bin], 1e-12);
        }
        // Extreme explicit beta values.
        for (double beta : {-1000.0, -100.0, 100.0, 1000.0}) {
            const double rho = entropic_risk_with_beta(d, beta);
            ASSERT_TRUE(std::isfinite(rho));
            EXPECT_NEAR(rho, kBinSupports[bin], 1e-12);
        }
    }

    // Symmetric extreme 2-point distribution (maximum variance on midpoint support).
    ValueDistribution sym_extreme;
    sym_extreme[0] = 0.5f;
    sym_extreme[63] = 0.5f;
    const double rho_sym = entropic_risk(sym_extreme, 1.5);
    ASSERT_TRUE(std::isfinite(rho_sym));
    EXPECT_NEAR(rho_sym, 0.0, 1e-12);

    // Asymmetric extreme 2-point distributions.
    ValueDistribution asym_pos;
    asym_pos[0] = 0.1f;
    asym_pos[63] = 0.9f;
    const ValueDistribution asym_neg = asym_pos.mirror();
    const double rho_pos = entropic_risk(asym_pos, 1.5);
    const double rho_neg = entropic_risk(asym_neg, 1.5);
    ASSERT_TRUE(std::isfinite(rho_pos));
    ASSERT_TRUE(std::isfinite(rho_neg));
    EXPECT_LT(rho_pos, asym_pos.moments().mean); // Risk-averse when winning (mu > 0)
    EXPECT_GT(rho_neg, asym_neg.moments().mean); // Risk-seeking when losing (mu < 0)
    EXPECT_NEAR(rho_pos + rho_neg, 0.0, 1e-12);
}

TEST(EntropicRiskTest, LimitBetaToZeroConvergesToMean) {
    std::mt19937_64 rng(999);
    const ValueDistribution dist = make_random_dist(rng, 1.5);
    const double mu = dist.moments().mean;

    // c = 0 gives exact mean.
    EXPECT_DOUBLE_EQ(entropic_risk(dist, 0.0), mu);

    // beta -> 0 from both sides converges to mu.
    double prev_err = std::numeric_limits<double>::infinity();
    for (double beta : {1e-1, 1e-2, 1e-3, 1e-4, 1e-6}) {
        const double err_pos = std::abs(entropic_risk_with_beta(dist, beta) - mu);
        const double err_neg = std::abs(entropic_risk_with_beta(dist, -beta) - mu);
        EXPECT_LT(err_pos, prev_err);
        EXPECT_LT(err_neg, prev_err);
        prev_err = std::max(err_pos, err_neg);
    }
    EXPECT_LT(prev_err, 1e-6);
}

TEST(EntropicRiskTest, ParameterValidation) {
    const ValueDistribution u = ValueDistribution::uniform();
    EXPECT_THROW((void)entropic_risk(u, -0.01), std::invalid_argument);
    EXPECT_THROW((void)entropic_risk(u, 2.0), std::invalid_argument);
    EXPECT_THROW((void)entropic_risk(u, 2.5), std::invalid_argument);
    EXPECT_THROW((void)entropic_risk(u, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW((void)entropic_risk(u, std::numeric_limits<double>::infinity()), std::invalid_argument);

    EXPECT_NO_THROW((void)entropic_risk(u, 0.0));
    EXPECT_NO_THROW((void)entropic_risk(u, 1.999999));
}

TEST(VariationalMctsTest, TemperatureCoolingSchedule) {
    EXPECT_DOUBLE_EQ(exploration_temperature(0.0, 0.25, 16.0), 0.25);
    EXPECT_NEAR(exploration_temperature(16.0, 0.25, 16.0), 0.25 / std::sqrt(2.0), 1e-15);
    EXPECT_NEAR(exploration_temperature(48.0, 0.25, 16.0), 0.25 / 2.0, 1e-15);

    double prev = exploration_temperature(0.0);
    for (double n : {1.0, 10.0, 100.0, 10000.0}) {
        const double curr = exploration_temperature(n);
        EXPECT_LT(curr, prev);
        EXPECT_GT(curr, 0.0);
        prev = curr;
    }

    EXPECT_THROW((void)exploration_temperature(-1.0), std::invalid_argument);
    EXPECT_THROW((void)exploration_temperature(10.0, 0.0, 16.0), std::invalid_argument);
    EXPECT_THROW((void)exploration_temperature(10.0, 0.25, 0.0), std::invalid_argument);
}

TEST(VariationalMctsTest, FirstPlayUrgency) {
    const std::vector<double> priors = {0.5, 0.25, 0.25};
    const double v_leaf = 0.4;
    const double c_fpu = 0.2;

    // No visited moves -> Q_fpu == v_leaf.
    EXPECT_DOUBLE_EQ(compute_fpu(v_leaf, priors, {0u, 0u, 0u}, c_fpu), v_leaf);

    // Second move visited (prior 0.25) -> reduction = 0.2 * sqrt(0.25) = 0.1.
    EXPECT_NEAR(compute_fpu(v_leaf, priors, {0u, 3u, 0u}, c_fpu), 0.3, 1e-15);

    // All moves visited (sum = 1.0) -> reduction = c_fpu.
    EXPECT_NEAR(compute_fpu(v_leaf, priors, {1u, 1u, 1u}, c_fpu), v_leaf - c_fpu, 1e-15);
}

TEST(VariationalMctsTest, TinyTemperatureNumericalStabilityAndMaxLimit) {
    const std::vector<double> priors = {0.1, 0.3, 0.2, 0.4, 0.0};
    const std::vector<double> q_values = {-0.5, 0.72, 0.1, 0.35, 0.99}; // Note: last action has 0 prior

    // Tiny tau = 1e-5 must produce finite V_tau and valid probability distribution pi*.
    const VariationalBackupResult res = compute_variational_backup(priors, q_values, 1e-5);
    ASSERT_TRUE(std::isfinite(res.free_energy));
    EXPECT_NEAR(res.free_energy, 0.72, 1e-4);

    double sum_pi = 0.0;
    for (std::size_t i = 0; i < res.policy.size(); ++i) {
        ASSERT_TRUE(std::isfinite(res.policy[i]));
        EXPECT_GE(res.policy[i], 0.0);
        EXPECT_LE(res.policy[i], 1.0);
        sum_pi += res.policy[i];
    }
    EXPECT_NEAR(sum_pi, 1.0, 1e-12);
    EXPECT_NEAR(res.policy[1], 1.0, 1e-12); // Best positive-prior action gets all mass
    EXPECT_DOUBLE_EQ(res.policy[4], 0.0);   // Zero-prior action must remain zero

    // Limit tau -> 0+ converges monotonically to max_{a: p_a > 0} Q(s, a).
    const double max_q = 0.72;
    double prev_gap = std::numeric_limits<double>::infinity();
    for (double tau : {1.0, 0.1, 0.01, 1e-3, 1e-5, 1e-8}) {
        const VariationalBackupResult r = compute_variational_backup(priors, q_values, tau);
        ASSERT_TRUE(std::isfinite(r.free_energy));
        const double gap = max_q - r.free_energy;
        EXPECT_GE(gap, -1e-12);
        EXPECT_LT(gap, prev_gap);
        prev_gap = gap;
    }
    EXPECT_LT(prev_gap, 1e-6);
}

TEST(VariationalMctsTest, ParallelActionSelection) {
    const std::vector<double> pi = {0.5, 0.3, 0.2};

    // No visits, no virtual loss -> pick action 0 (0.5 / 1).
    EXPECT_EQ(select_action(pi, {0u, 0u, 0u}, {0u, 0u, 0u}), 0u);

    // Virtual loss on action 0 -> scores: 0.5/2=0.25, 0.3/1=0.30, 0.2/1=0.20 -> pick action 1.
    EXPECT_EQ(select_action(pi, {0u, 0u, 0u}, {1u, 0u, 0u}), 1u);

    // Visits + virtual losses: scores: 0.5/4=0.125, 0.3/3=0.10, 0.2/1=0.20 -> pick action 2.
    EXPECT_EQ(select_action(pi, {2u, 1u, 0u}, {1u, 1u, 0u}), 2u);

    // Pointer API with nullptr virtual_losses.
    const std::array<std::uint32_t, 3> visits = {1u, 0u, 0u};
    EXPECT_EQ(select_action(pi.data(), visits.data(), nullptr, pi.size()), 1u);
}

} // namespace
