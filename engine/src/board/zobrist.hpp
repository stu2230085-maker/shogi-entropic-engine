#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "board/types.hpp"

namespace shogi {

inline constexpr std::size_t kMaxHandCount = 19; // 0..18 (max 18 pawns in Shogi)

struct ZobristTable {
    std::array<std::array<std::array<uint64_t, kNumSquares>, kPieceTypeCount>, kColorCount> piece{};
    std::array<std::array<std::array<uint64_t, kMaxHandCount>, kHandPieceCount>, kColorCount> hand{};
    uint64_t side_white = 0;
};

const ZobristTable& zobrist() noexcept;

} // namespace shogi
