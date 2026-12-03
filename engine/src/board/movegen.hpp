#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "board/position.hpp"
#include "board/types.hpp"

namespace shogi {

// Maximum legal moves in any Shogi position is 593.
inline constexpr std::size_t kMaxLegalMoves = 600;

class MoveList {
public:
    MoveList() noexcept = default;

    void clear() noexcept { size_ = 0; }
    void push_back(Move m) noexcept { moves_[size_++] = m; }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    Move operator[](std::size_t idx) const noexcept { return moves_[idx]; }
    Move& operator[](std::size_t idx) noexcept { return moves_[idx]; }

    const Move* begin() const noexcept { return moves_.data(); }
    const Move* end() const noexcept { return moves_.data() + size_; }
    Move* begin() noexcept { return moves_.data(); }
    Move* end() noexcept { return moves_.data() + size_; }

    bool contains(Move m) const noexcept {
        for (std::size_t i = 0; i < size_; ++i) {
            if (moves_[i] == m) {
                return true;
            }
        }
        return false;
    }

private:
    std::array<Move, kMaxLegalMoves> moves_{};
    std::size_t size_ = 0;
};

void generate_legal_moves(const Position& pos, MoveList& moves) noexcept;
std::vector<Move> generate_legal_moves(const Position& pos);
bool is_legal_move(const Position& pos, Move m) noexcept;

// Checks whether dropping a pawn by pos.side_to_move() on drop_sq is illegal Uchifuzume.
bool is_uchifuzume(const Position& pos, Square drop_sq) noexcept;

// Recursive legal move tree node count.
uint64_t perft(Position& pos, int depth);

} // namespace shogi
