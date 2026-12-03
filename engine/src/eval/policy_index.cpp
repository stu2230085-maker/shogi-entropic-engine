#include "eval/policy_index.hpp"

#include <array>

#include "version.hpp"

namespace shogi {

namespace {

inline constexpr int kMoveLabelsPerSquare = 27;
inline constexpr int kDropLabelOffset = 20;
inline constexpr int kPromoteLabelOffset = 10;

// Reverse step (dc, dr) from normalized to_sq towards normalized from_sq
// for directions 0..7 in docs/architecture.md Section 2.2.1:
//   0: Up (0, -1)        -> reverse (0, +1)
//   1: Up-Left (-1, -1)  -> reverse (+1, +1)
//   2: Up-Right (+1, -1) -> reverse (-1, +1)
//   3: Left (-1, 0)      -> reverse (+1, 0)
//   4: Right (+1, 0)     -> reverse (-1, 0)
//   5: Down (0, +1)      -> reverse (0, -1)
//   6: Down-Left (-1,+1) -> reverse (+1, -1)
//   7: Down-Right (+1,+1)-> reverse (-1, -1)
inline constexpr std::array<int, 8> kRevStepCol = {0, 1, -1, 1, -1, 0, 1, -1};
inline constexpr std::array<int, 8> kRevStepRank = {1, 1, 1, 0, 0, -1, -1, -1};

constexpr bool in_board(int col, int rank) noexcept {
    return col >= 0 && col < kBoardSize && rank >= 0 && rank < kBoardSize;
}

} // namespace

int move_to_policy_id(Move m, Color side_to_move) noexcept {
    if (m.is_none()) {
        return -1;
    }

    const Square to_orig = m.to();
    if (!is_valid_square(to_orig)) {
        return -1;
    }

    const bool flip = (side_to_move == Color::White);
    const Square to_norm = flip ? rotate180(to_orig) : to_orig;

    if (m.is_drop()) {
        if (m.is_promote()) {
            return -1;
        }
        const std::size_t hp_idx = hand_piece_index(m.drop_piece());
        if (hp_idx >= kHandPieceCount) {
            return -1;
        }
        const int move_label = kDropLabelOffset + static_cast<int>(hp_idx);
        return to_norm * kMoveLabelsPerSquare + move_label;
    }

    const Square from_orig = m.from();
    if (!is_valid_square(from_orig) || from_orig == to_orig) {
        return -1;
    }

    const Square from_norm = flip ? rotate180(from_orig) : from_orig;
    const int dc = col_of(to_norm) - col_of(from_norm);
    const int dr = rank_of(to_norm) - rank_of(from_norm);

    int dir = -1;
    if (dc == 0 && dr < 0) {
        dir = 0; // Up
    } else if (dc < 0 && dr < 0 && dc == dr) {
        dir = 1; // Up-Left
    } else if (dc > 0 && dr < 0 && dc == -dr) {
        dir = 2; // Up-Right
    } else if (dc < 0 && dr == 0) {
        dir = 3; // Left
    } else if (dc > 0 && dr == 0) {
        dir = 4; // Right
    } else if (dc == 0 && dr > 0) {
        dir = 5; // Down
    } else if (dc < 0 && dr > 0 && -dc == dr) {
        dir = 6; // Down-Left
    } else if (dc > 0 && dr > 0 && dc == dr) {
        dir = 7; // Down-Right
    } else if (dc == -1 && dr == -2) {
        dir = 8; // Knight-Left
    } else if (dc == 1 && dr == -2) {
        dir = 9; // Knight-Right
    } else {
        return -1;
    }

    const int move_label = m.is_promote() ? (kPromoteLabelOffset + dir) : dir;
    return to_norm * kMoveLabelsPerSquare + move_label;
}

std::optional<Move> policy_id_to_move(int policy_id, const Position& pos) noexcept {
    if (policy_id < 0 || policy_id >= static_cast<int>(kPolicySize)) {
        return std::nullopt;
    }

    const int to_norm = policy_id / kMoveLabelsPerSquare;
    const int move_label = policy_id % kMoveLabelsPerSquare;
    const Color stm = pos.side_to_move();
    const bool flip = (stm == Color::White);
    const Square to_orig = flip ? rotate180(to_norm) : to_norm;

    if (move_label >= kDropLabelOffset) {
        const int hp_idx = move_label - kDropLabelOffset;
        if (hp_idx < 0 || hp_idx >= static_cast<int>(kHandPieceCount)) {
            return std::nullopt;
        }
        return Move::make_drop(static_cast<HandPiece>(hp_idx), to_orig);
    }

    const bool promote = (move_label >= kPromoteLabelOffset);
    const int dir = promote ? (move_label - kPromoteLabelOffset) : move_label;

    const int to_c = col_of(to_norm);
    const int to_r = rank_of(to_norm);

    if (dir == 8 || dir == 9) {
        // Knight-Left (dc=-1, dr=-2) -> from_c = to_c + 1, from_r = to_r + 2
        // Knight-Right (dc=+1, dr=-2) -> from_c = to_c - 1, from_r = to_r + 2
        const int from_c = to_c + ((dir == 8) ? 1 : -1);
        const int from_r = to_r + 2;
        if (!in_board(from_c, from_r)) {
            return std::nullopt;
        }
        const Square from_norm = square_from_col_rank(from_c, from_r);
        const Square from_orig = flip ? rotate180(from_norm) : from_norm;
        const Piece p = pos.piece_on(from_orig);
        if (is_empty(p) || piece_color(p) != stm) {
            return std::nullopt;
        }
        return Move::make_normal(from_orig, to_orig, promote);
    }

    const int step_c = kRevStepCol[static_cast<std::size_t>(dir)];
    const int step_r = kRevStepRank[static_cast<std::size_t>(dir)];
    int c = to_c + step_c;
    int r = to_r + step_r;

    while (in_board(c, r)) {
        const Square cand_norm = square_from_col_rank(c, r);
        const Square cand_orig = flip ? rotate180(cand_norm) : cand_norm;
        const Piece p = pos.piece_on(cand_orig);
        if (!is_empty(p)) {
            if (piece_color(p) != stm) {
                return std::nullopt;
            }
            return Move::make_normal(cand_orig, to_orig, promote);
        }
        c += step_c;
        r += step_r;
    }

    return std::nullopt;
}

} // namespace shogi
