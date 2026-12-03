#pragma once

#include <optional>

#include "board/position.hpp"
#include "board/types.hpp"

namespace shogi {

// Converts a move to its 2187-class Policy ID (see docs/architecture.md Section 2.2.1).
// Returns -1 if the move is invalid or none.
int move_to_policy_id(Move m, Color side_to_move) noexcept;

// Decodes a 2187-class Policy ID back into a Move for the given position.
// Returns std::nullopt if policy_id is out of range or no valid source piece exists.
std::optional<Move> policy_id_to_move(int policy_id, const Position& pos) noexcept;

} // namespace shogi
