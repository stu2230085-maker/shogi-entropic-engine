#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "board/bitboard.hpp"
#include "board/types.hpp"

namespace shogi {

struct UndoState {
    Piece captured_piece = Piece::None;
    uint64_t prev_hash = 0;
    int prev_ply = 1;
};

class Position {
public:
    static constexpr const char* kStartposSfen =
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

    Position();

    void set_startpos();
    bool set_sfen(std::string_view sfen);
    std::string to_sfen() const;

    Piece piece_on(Square sq) const noexcept { return board_[static_cast<std::size_t>(sq)]; }
    Color side_to_move() const noexcept { return side_to_move_; }
    int ply() const noexcept { return ply_; }
    uint64_t hash() const noexcept { return hash_; }

    uint8_t hand_count(Color c, HandPiece hp) const noexcept {
        return hand_[color_index(c)][hand_piece_index(hp)];
    }

    Square king_square(Color c) const noexcept {
        return king_sq_[color_index(c)];
    }

    Bitboard pieces() const noexcept {
        return color_bb_[0] | color_bb_[1];
    }

    Bitboard pieces(Color c) const noexcept {
        return color_bb_[color_index(c)];
    }

    Bitboard pieces(PieceType pt) const noexcept {
        return type_bb_[piece_type_index(pt)];
    }

    Bitboard pieces(Color c, PieceType pt) const noexcept {
        return color_bb_[color_index(c)] & type_bb_[piece_type_index(pt)];
    }

    Bitboard gold_movers(Color c) const noexcept {
        const Bitboard g = type_bb_[piece_type_index(PieceType::Gold)] |
                           type_bb_[piece_type_index(PieceType::ProPawn)] |
                           type_bb_[piece_type_index(PieceType::ProLance)] |
                           type_bb_[piece_type_index(PieceType::ProKnight)] |
                           type_bb_[piece_type_index(PieceType::ProSilver)];
        return color_bb_[color_index(c)] & g;
    }

    Bitboard attackers_to(Square sq, Color by, Bitboard occ) const noexcept;
    Bitboard attackers_to(Square sq, Color by) const noexcept {
        return attackers_to(sq, by, pieces());
    }

    bool is_attacked(Square sq, Color by, Bitboard occ) const noexcept {
        return attackers_to(sq, by, occ).any();
    }

    bool is_attacked(Square sq, Color by) const noexcept {
        return attackers_to(sq, by, pieces()).any();
    }

    bool in_check(Color c) const noexcept;
    bool in_check() const noexcept { return in_check(side_to_move_); }

    Bitboard checkers() const noexcept;
    Bitboard pinned_pieces(Color c) const noexcept;

    void do_move(Move m, UndoState& undo);
    void undo_move(Move m, const UndoState& undo);

    // Parses a USI move string and verifies it is a legal move in the current position.
    std::optional<Move> parse_usi_move(std::string_view usi) const;

    // Repetition (Sennichite & perpetual check repetition)
    int repetition_count() const noexcept;
    RepetitionStatus repetition_status() const noexcept;

    // Recomputes hash from scratch (useful for verification in tests).
    uint64_t compute_hash() const noexcept;

private:
    struct EmptyTag {};
    explicit Position(EmptyTag) noexcept;

    struct HistoryEntry {
        uint64_t hash = 0;
        bool in_check = false;
    };

    void clear() noexcept;
    void put_piece(Square sq, Piece p) noexcept;
    void remove_piece(Square sq) noexcept;

    std::array<Piece, kNumSquares> board_{};
    std::array<Bitboard, kColorCount> color_bb_{};
    std::array<Bitboard, kPieceTypeCount> type_bb_{};
    std::array<std::array<uint8_t, kHandPieceCount>, kColorCount> hand_{};
    std::array<Square, kColorCount> king_sq_{kSquareNone, kSquareNone};

    Color side_to_move_ = Color::Black;
    int ply_ = 1;
    uint64_t hash_ = 0;

    std::vector<HistoryEntry> history_;
};

} // namespace shogi
