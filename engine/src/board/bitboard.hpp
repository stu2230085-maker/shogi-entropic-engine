#pragma once

#include <array>
#include <cstdint>

#include "board/types.hpp"

namespace shogi {

namespace detail {

// Portable C++17 popcount (SWAR)
constexpr int popcount64(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
}

// Portable C++17 count trailing zeros (De Bruijn), precondition: x != 0
constexpr int ctz64(uint64_t x) noexcept {
    constexpr int kDeBruijn64[64] = {
         0,  1, 48,  2, 57, 49, 28,  3,
        61, 58, 50, 42, 38, 29, 17,  4,
        62, 55, 59, 36, 53, 51, 43, 22,
        45, 39, 33, 30, 24, 18, 12,  5,
        63, 47, 56, 27, 60, 41, 37, 16,
        54, 35, 52, 21, 44, 32, 23, 11,
        46, 26, 40, 15, 34, 20, 31, 10,
        25, 14, 19,  9, 13,  8,  7,  6
    };
    const uint64_t lsb = x & (~x + 1ULL);
    return kDeBruijn64[(lsb * 0x03F79D71B4CB0A89ULL) >> 58];
}

// Portable C++17 most significant bit index (0..63), precondition: x != 0
constexpr int msb64(uint64_t x) noexcept {
    int r = 0;
    if (x >> 32) { x >>= 32; r += 32; }
    if (x >> 16) { x >>= 16; r += 16; }
    if (x >> 8)  { x >>= 8;  r += 8;  }
    if (x >> 4)  { x >>= 4;  r += 4;  }
    if (x >> 2)  { x >>= 2;  r += 2;  }
    if (x >> 1)  { r += 1; }
    return r;
}

} // namespace detail

// 81-square bitboard: lo holds squares 0..63, hi holds squares 64..80 (17 bits).
struct Bitboard {
    static constexpr uint64_t kHiMask = (1ULL << 17) - 1ULL;

    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr Bitboard() noexcept = default;
    constexpr Bitboard(uint64_t l, uint64_t h) noexcept : lo(l), hi(h & kHiMask) {}

    static constexpr Bitboard from_square(Square sq) noexcept {
        if (sq < 64) {
            return Bitboard(1ULL << sq, 0ULL);
        }
        return Bitboard(0ULL, 1ULL << (sq - 64));
    }

    static constexpr Bitboard all() noexcept {
        return Bitboard(~0ULL, kHiMask);
    }

    constexpr bool any() const noexcept { return (lo | hi) != 0; }
    constexpr bool none() const noexcept { return (lo | hi) == 0; }
    constexpr explicit operator bool() const noexcept { return any(); }

    constexpr bool test(Square sq) const noexcept {
        if (sq < 64) {
            return (lo & (1ULL << sq)) != 0;
        }
        return (hi & (1ULL << (sq - 64))) != 0;
    }

    constexpr void set(Square sq) noexcept {
        if (sq < 64) {
            lo |= (1ULL << sq);
        } else {
            hi |= (1ULL << (sq - 64));
        }
    }

    constexpr void reset(Square sq) noexcept {
        if (sq < 64) {
            lo &= ~(1ULL << sq);
        } else {
            hi &= ~(1ULL << (sq - 64));
        }
    }

    constexpr void toggle(Square sq) noexcept {
        if (sq < 64) {
            lo ^= (1ULL << sq);
        } else {
            hi ^= (1ULL << (sq - 64));
        }
    }

    constexpr int popcount() const noexcept {
        return detail::popcount64(lo) + detail::popcount64(hi);
    }

    constexpr bool more_than_one() const noexcept {
        if (lo != 0 && hi != 0) {
            return true;
        }
        if (lo != 0) {
            return (lo & (lo - 1ULL)) != 0;
        }
        return (hi & (hi - 1ULL)) != 0;
    }

    // Precondition: any() is true
    constexpr Square lsb() const noexcept {
        if (lo != 0) {
            return detail::ctz64(lo);
        }
        return 64 + detail::ctz64(hi);
    }

    // Precondition: any() is true
    constexpr Square msb() const noexcept {
        if (hi != 0) {
            return 64 + detail::msb64(hi);
        }
        return detail::msb64(lo);
    }

    // Precondition: any() is true
    constexpr Square pop_lsb() noexcept {
        if (lo != 0) {
            const Square sq = detail::ctz64(lo);
            lo &= (lo - 1ULL);
            return sq;
        }
        const Square sq = 64 + detail::ctz64(hi);
        hi &= (hi - 1ULL);
        return sq;
    }

    constexpr Bitboard operator~() const noexcept { return Bitboard(~lo, (~hi) & kHiMask); }
    constexpr Bitboard operator&(const Bitboard& rhs) const noexcept { return Bitboard(lo & rhs.lo, hi & rhs.hi); }
    constexpr Bitboard operator|(const Bitboard& rhs) const noexcept { return Bitboard(lo | rhs.lo, hi | rhs.hi); }
    constexpr Bitboard operator^(const Bitboard& rhs) const noexcept { return Bitboard(lo ^ rhs.lo, hi ^ rhs.hi); }

    constexpr Bitboard& operator&=(const Bitboard& rhs) noexcept { lo &= rhs.lo; hi &= rhs.hi; return *this; }
    constexpr Bitboard& operator|=(const Bitboard& rhs) noexcept { lo |= rhs.lo; hi |= rhs.hi; return *this; }
    constexpr Bitboard& operator^=(const Bitboard& rhs) noexcept { lo ^= rhs.lo; hi ^= rhs.hi; return *this; }

    constexpr bool operator==(const Bitboard& rhs) const noexcept { return lo == rhs.lo && hi == rhs.hi; }
    constexpr bool operator!=(const Bitboard& rhs) const noexcept { return !(*this == rhs); }
};

enum class RayDir : uint8_t {
    North = 0, // delta -9 (negative)
    South = 1, // delta +9 (positive)
    West  = 2, // delta -1 (negative)
    East  = 3, // delta +1 (positive)
    NW    = 4, // delta -10 (negative)
    NE    = 5, // delta -8  (negative)
    SW    = 6, // delta +8  (positive)
    SE    = 7, // delta +10 (positive)
};

inline constexpr std::size_t kRayDirCount = 8;

struct AttackTables {
    std::array<Bitboard, kNumSquares> square_bb{};
    std::array<Bitboard, kBoardSize> col_bb{};
    std::array<Bitboard, kBoardSize> rank_bb{};
    std::array<std::array<Bitboard, kNumSquares>, kColorCount> pawn{};
    std::array<std::array<Bitboard, kNumSquares>, kColorCount> knight{};
    std::array<std::array<Bitboard, kNumSquares>, kColorCount> silver{};
    std::array<std::array<Bitboard, kNumSquares>, kColorCount> gold{};
    std::array<Bitboard, kNumSquares> king{};
    std::array<std::array<Bitboard, kNumSquares>, kRayDirCount> ray{};
    std::array<std::array<Bitboard, kNumSquares>, kNumSquares> between{};
    std::array<std::array<Bitboard, kNumSquares>, kNumSquares> line{};
};

const AttackTables& attack_tables() noexcept;

inline Bitboard square_bb(Square sq) noexcept {
    return attack_tables().square_bb[static_cast<std::size_t>(sq)];
}

inline Bitboard col_bb(int col) noexcept {
    return attack_tables().col_bb[static_cast<std::size_t>(col)];
}

inline Bitboard rank_bb(int rank) noexcept {
    return attack_tables().rank_bb[static_cast<std::size_t>(rank)];
}

inline Bitboard between_bb(Square sq1, Square sq2) noexcept {
    return attack_tables().between[static_cast<std::size_t>(sq1)][static_cast<std::size_t>(sq2)];
}

inline Bitboard line_bb(Square sq1, Square sq2) noexcept {
    return attack_tables().line[static_cast<std::size_t>(sq1)][static_cast<std::size_t>(sq2)];
}

inline Bitboard pawn_attacks(Color c, Square sq) noexcept {
    return attack_tables().pawn[color_index(c)][static_cast<std::size_t>(sq)];
}

inline Bitboard knight_attacks(Color c, Square sq) noexcept {
    return attack_tables().knight[color_index(c)][static_cast<std::size_t>(sq)];
}

inline Bitboard silver_attacks(Color c, Square sq) noexcept {
    return attack_tables().silver[color_index(c)][static_cast<std::size_t>(sq)];
}

inline Bitboard gold_attacks(Color c, Square sq) noexcept {
    return attack_tables().gold[color_index(c)][static_cast<std::size_t>(sq)];
}

inline Bitboard king_attacks(Square sq) noexcept {
    return attack_tables().king[static_cast<std::size_t>(sq)];
}

Bitboard lance_attacks(Color c, Square sq, Bitboard occ) noexcept;
Bitboard bishop_attacks(Square sq, Bitboard occ) noexcept;
Bitboard rook_attacks(Square sq, Bitboard occ) noexcept;
Bitboard horse_attacks(Square sq, Bitboard occ) noexcept;
Bitboard dragon_attacks(Square sq, Bitboard occ) noexcept;

Bitboard piece_attacks(Color c, PieceType pt, Square sq, Bitboard occ) noexcept;

} // namespace shogi
