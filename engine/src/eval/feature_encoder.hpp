#pragma once

#include <array>
#include <cstdint>

#include "board/position.hpp"
#include "version.hpp"

namespace shogi {

// Neural network input tensor container (see docs/architecture.md Section 2.1 & Section 4).
struct EvalInput {
    std::array<float, kNumTokens * kNodeFeatDim> node_feat{};                 // (95, 64) row-major [token][ch]
    std::array<uint8_t, kNumTokens * kNumTokens * kEdgeFeatDim> edge_feat{};  // (95, 95, 12) row-major [from][to][ch]
    std::array<int64_t, 2> king_idx{0, 0};                                    // [self_king_norm_sq, opp_king_norm_sq] (0 fallback if missing)
};

// Encodes a Position into side-to-move normalized 95-token graph features.
void encode_position(const Position& pos, EvalInput& out);

} // namespace shogi
