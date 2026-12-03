#include "eval/dummy_evaluator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "math/value_distribution.hpp"

namespace shogi {

namespace {

// Piece values for piece types 0..14 (None, P, L, N, S, G, B, R, K, +P, +L, +N, +S, +B, +R).
inline constexpr std::array<double, 15> kBoardPieceValues = {
    0.0, 100.0, 350.0, 400.0, 550.0, 600.0, 900.0, 1050.0, 0.0,
    600.0, 600.0, 600.0, 600.0, 1150.0, 1350.0,
};

// Hand piece values for Pawn..Rook (slightly higher for drop flexibility).
inline constexpr std::array<double, 7> kHandPieceValues = {
    110.0, 380.0, 430.0, 580.0, 630.0, 950.0, 1120.0,
};

inline constexpr std::array<double, 7> kHandMaxCounts = {
    18.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0,
};

constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Maps uint64_t hash to symmetric uniform float in [-1.0, 1.0].
double hash_to_unit_signed(uint64_t x) noexcept {
    const uint64_t v = splitmix64(x) >> 11; // 53 bits
    const double u = static_cast<double>(v) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
}

} // namespace

DummyEvaluator::DummyEvaluator(uint64_t seed, float noise_scale) noexcept
    : seed_(seed), noise_scale_(noise_scale) {}

void DummyEvaluator::evaluate_batch(
    const std::vector<EvalInput>& batch,
    std::vector<EvalOutput>& outputs) {
    outputs.resize(batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i) {
        outputs[i] = evaluate_single(batch[i]);
    }
}

EvalOutput DummyEvaluator::evaluate_single(const EvalInput& input) const {
    EvalOutput out{};

    double material_diff = 0.0;
    uint64_t pos_hash = seed_ ^ (static_cast<uint64_t>(input.king_idx[0]) * 0xD6E8FEB86659FD93ULL)
                              ^ (static_cast<uint64_t>(input.king_idx[1]) * 0xA5A3564E27F8862DULL);

    // 1. Sum board material from node_feat channels 1..14 (self) and 15..28 (opp)
    for (std::size_t sq = 0; sq < kBoardSquares; ++sq) {
        const std::size_t base = sq * kNodeFeatDim;
        for (std::size_t pt = 1; pt <= 14; ++pt) {
            if (input.node_feat[base + pt] > 0.5f) {
                material_diff += kBoardPieceValues[pt];
                pos_hash ^= splitmix64((sq << 8) | pt);
                break;
            }
            if (input.node_feat[base + 14 + pt] > 0.5f) {
                material_diff -= kBoardPieceValues[pt];
                pos_hash ^= splitmix64((sq << 8) | (14 + pt));
                break;
            }
        }
    }

    // 2. Sum hand material from node_feat channel 31 (cnt / max_cnt) on tokens 81..94
    for (std::size_t hp = 0; hp < 7; ++hp) {
        const std::size_t self_base = (kBoardSquares + hp) * kNodeFeatDim;
        const double self_cnt =
            std::round(static_cast<double>(input.node_feat[self_base + 31]) * kHandMaxCounts[hp]);
        material_diff += self_cnt * kHandPieceValues[hp];
        pos_hash ^= splitmix64(0x10000ULL + (hp << 8) + static_cast<uint64_t>(self_cnt));

        const std::size_t opp_base = (kBoardSquares + 7 + hp) * kNodeFeatDim;
        const double opp_cnt =
            std::round(static_cast<double>(input.node_feat[opp_base + 31]) * kHandMaxCounts[hp]);
        material_diff -= opp_cnt * kHandPieceValues[hp];
        pos_hash ^= splitmix64(0x20000ULL + (hp << 8) + static_cast<uint64_t>(opp_cnt));
    }

    // Penalize being in check slightly
    if (input.node_feat[46] > 0.5f) {
        material_diff -= 120.0;
    }

    // Small deterministic score perturbation so equal material positions have slight variation
    const double score_noise = 15.0 * static_cast<double>(noise_scale_) * hash_to_unit_signed(pos_hash);
    const double score = material_diff + score_noise;
    const double mu_target = std::tanh(score / 1200.0);

    // 3. Construct 64-bin discrete probability measure centered near mu_target
    constexpr double kSigma = 0.25;
    constexpr double kInvTwoVar = 1.0 / (2.0 * kSigma * kSigma);
    std::array<float, kValueDistBins> value_logits{};
    for (std::size_t k = 0; k < kValueDistBins; ++k) {
        const double dz = math::kBinSupports[k] - mu_target;
        value_logits[k] = static_cast<float>(-dz * dz * kInvTwoVar);
    }
    out.value_dist = math::ValueDistribution::from_logits(value_logits).probs;

    // 4. Construct policy logits: uniform base + mild promotion/advancement bias + deterministic noise
    const int opp_king_sq = static_cast<int>(input.king_idx[1]);
    const int ok_col = opp_king_sq % 9;
    const int ok_rank = opp_king_sq / 9;

    for (std::size_t to_sq = 0; to_sq < kBoardSquares; ++to_sq) {
        const int col = static_cast<int>(to_sq % 9);
        const int rank = static_cast<int>(to_sq / 9);

        // Mild positional prior toward center and opponent king neighborhood
        const float center_bonus =
            0.04f * (4.0f - static_cast<float>(std::abs(col - 4))) / 4.0f;
        const int king_dist = std::max(std::abs(col - ok_col), std::abs(rank - ok_rank));
        const float king_prox_bonus = (king_dist <= 2) ? 0.08f : 0.0f;

        for (std::size_t label = 0; label < 27; ++label) {
            const std::size_t pid = to_sq * 27 + label;
            float logit = center_bonus + king_prox_bonus;
            if (label >= 10 && label < 20) {
                logit += 0.25f; // Prefer promotions when available
            } else if (label >= 20) {
                logit -= 0.05f; // Slightly conservative on drops by default
            }
            const float n = noise_scale_ *
                static_cast<float>(hash_to_unit_signed(pos_hash ^ static_cast<uint64_t>(pid)));
            out.policy_logits[pid] = logit + n;
        }
    }

    return out;
}

} // namespace shogi
