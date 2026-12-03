#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace shogi {

enum class Color : uint8_t {
    Black = 0,
    White = 1,
};

inline constexpr std::size_t kColorCount = 2;

constexpr Color opponent(Color c) noexcept {
    return c == Color::Black ? Color::White : Color::Black;
}

constexpr Color operator~(Color c) noexcept {
    return opponent(c);
}

constexpr std::size_t color_index(Color c) noexcept {
    return static_cast<std::size_t>(c);
}

// 14 piece types + None (0).
// Unpromoted pieces are 1..8, promoted pieces are 9..14.
enum class PieceType : uint8_t {
    None = 0,
    Pawn = 1,
    Lance = 2,
    Knight = 3,
    Silver = 4,
    Gold = 5,
    Bishop = 6,
    Rook = 7,
    King = 8,
    ProPawn = 9,
    ProLance = 10,
    ProKnight = 11,
    ProSilver = 12,
    Horse = 13,
    Dragon = 14,
};

inline constexpr std::size_t kPieceTypeCount = 15; // 0..14

constexpr std::size_t piece_type_index(PieceType pt) noexcept {
    return static_cast<std::size_t>(pt);
}

constexpr bool is_promoted(PieceType pt) noexcept {
    return static_cast<uint8_t>(pt) >= static_cast<uint8_t>(PieceType::ProPawn);
}

constexpr bool can_promote(PieceType pt) noexcept {
    const auto v = static_cast<uint8_t>(pt);
    return (v >= static_cast<uint8_t>(PieceType::Pawn) &&
            v <= static_cast<uint8_t>(PieceType::Silver)) ||
           v == static_cast<uint8_t>(PieceType::Bishop) ||
           v == static_cast<uint8_t>(PieceType::Rook);
}

constexpr PieceType promote_piece_type(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::Pawn:   return PieceType::ProPawn;
        case PieceType::Lance:  return PieceType::ProLance;
        case PieceType::Knight: return PieceType::ProKnight;
        case PieceType::Silver: return PieceType::ProSilver;
        case PieceType::Bishop: return PieceType::Horse;
        case PieceType::Rook:   return PieceType::Dragon;
        default:                return pt;
    }
}

constexpr PieceType unpromote_piece_type(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::ProPawn:   return PieceType::Pawn;
        case PieceType::ProLance:  return PieceType::Lance;
        case PieceType::ProKnight: return PieceType::Knight;
        case PieceType::ProSilver: return PieceType::Silver;
        case PieceType::Horse:     return PieceType::Bishop;
        case PieceType::Dragon:    return PieceType::Rook;
        default:                   return pt;
    }
}

// 7 hand piece types (order matches architecture.md: Pawn..Rook).
enum class HandPiece : uint8_t {
    Pawn = 0,
    Lance = 1,
    Knight = 2,
    Silver = 3,
    Gold = 4,
    Bishop = 5,
    Rook = 6,
};

inline constexpr std::size_t kHandPieceCount = 7;

constexpr std::size_t hand_piece_index(HandPiece hp) noexcept {
    return static_cast<std::size_t>(hp);
}

constexpr PieceType hand_to_piece_type(HandPiece hp) noexcept {
    return static_cast<PieceType>(static_cast<uint8_t>(hp) + 1);
}

constexpr std::optional<HandPiece> piece_type_to_hand(PieceType pt) noexcept {
    const PieceType base = unpromote_piece_type(pt);
    const auto v = static_cast<uint8_t>(base);
    if (v >= static_cast<uint8_t>(PieceType::Pawn) &&
        v <= static_cast<uint8_t>(PieceType::Rook)) {
        return static_cast<HandPiece>(v - 1);
    }
    return std::nullopt;
}

// Colored piece: 0 = None, Black = 1..14, White = 17..30.
enum class Piece : uint8_t {
    None = 0,
    BlackPawn = 1,
    BlackLance = 2,
    BlackKnight = 3,
    BlackSilver = 4,
    BlackGold = 5,
    BlackBishop = 6,
    BlackRook = 7,
    BlackKing = 8,
    BlackProPawn = 9,
    BlackProLance = 10,
    BlackProKnight = 11,
    BlackProSilver = 12,
    BlackHorse = 13,
    BlackDragon = 14,

    WhitePawn = 17,
    WhiteLance = 18,
    WhiteKnight = 19,
    WhiteSilver = 20,
    WhiteGold = 21,
    WhiteBishop = 22,
    WhiteRook = 23,
    WhiteKing = 24,
    WhiteProPawn = 25,
    WhiteProLance = 26,
    WhiteProKnight = 27,
    WhiteProSilver = 28,
    WhiteHorse = 29,
    WhiteDragon = 30,
};

constexpr Piece make_piece(Color c, PieceType pt) noexcept {
    if (pt == PieceType::None) {
        return Piece::None;
    }
    return static_cast<Piece>((static_cast<uint8_t>(c) << 4) | static_cast<uint8_t>(pt));
}

constexpr Color piece_color(Piece p) noexcept {
    return static_cast<Color>(static_cast<uint8_t>(p) >> 4);
}

constexpr PieceType piece_type(Piece p) noexcept {
    return static_cast<PieceType>(static_cast<uint8_t>(p) & 0x0Fu);
}

constexpr bool is_empty(Piece p) noexcept {
    return p == Piece::None;
}

// Square indexing: 0..80 in SFEN / architecture.md order (9a=0, 8a=1, ..., 1a=8, 9b=9, ..., 1i=80).
using Square = int;

inline constexpr Square kNumSquares = 81;
inline constexpr Square kSquareNone = 81;
inline constexpr int kBoardSize = 9;

constexpr bool is_valid_square(Square sq) noexcept {
    return sq >= 0 && sq < kNumSquares;
}

// col: 0 (file 9) .. 8 (file 1), rank: 0 (rank 1/'a') .. 8 (rank 9/'i')
constexpr Square square_from_col_rank(int col, int rank) noexcept {
    return rank * kBoardSize + col;
}

// USI file: 1..9, USI rank: 1..9 (1='a' .. 9='i')
constexpr Square make_square(int usi_file, int usi_rank) noexcept {
    return (usi_rank - 1) * kBoardSize + (kBoardSize - usi_file);
}

constexpr int col_of(Square sq) noexcept {
    return sq % kBoardSize;
}

constexpr int rank_of(Square sq) noexcept {
    return sq / kBoardSize;
}

constexpr int usi_file_of(Square sq) noexcept {
    return kBoardSize - col_of(sq);
}

constexpr int usi_rank_of(Square sq) noexcept {
    return rank_of(sq) + 1;
}

constexpr Square rotate180(Square sq) noexcept {
    return (kNumSquares - 1) - sq;
}

constexpr bool is_promotion_zone(Color c, Square sq) noexcept {
    const int r = rank_of(sq);
    return c == Color::Black ? (r <= 2) : (r >= 6);
}

constexpr bool is_last_rank(Color c, Square sq) noexcept {
    const int r = rank_of(sq);
    return c == Color::Black ? (r == 0) : (r == 8);
}

constexpr bool is_last_two_ranks(Color c, Square sq) noexcept {
    const int r = rank_of(sq);
    return c == Color::Black ? (r <= 1) : (r >= 7);
}

inline std::string square_to_usi(Square sq) {
    if (!is_valid_square(sq)) {
        return "";
    }
    std::string s(2, ' ');
    s[0] = static_cast<char>('0' + usi_file_of(sq));
    s[1] = static_cast<char>('a' + rank_of(sq));
    return s;
}

constexpr std::optional<Square> square_from_usi(char file_ch, char rank_ch) noexcept {
    if (file_ch < '1' || file_ch > '9' || rank_ch < 'a' || rank_ch > 'i') {
        return std::nullopt;
    }
    const int usi_file = file_ch - '0';
    const int usi_rank = (rank_ch - 'a') + 1;
    return make_square(usi_file, usi_rank);
}

// Compact 16-bit Move representation:
//   bits  0..6  : to square (0..80)
//   bits  7..13 : from square (0..80) or HandPiece (0..6) if drop
//   bit   14    : is_drop
//   bit   15    : is_promote
class Move {
public:
    constexpr Move() noexcept : raw_(0) {}
    explicit constexpr Move(uint16_t raw) noexcept : raw_(raw) {}

    static constexpr Move none() noexcept { return Move(0); }

    static constexpr Move make_normal(Square from, Square to, bool promote = false) noexcept {
        return Move(static_cast<uint16_t>(
            (static_cast<uint16_t>(to) & 0x7Fu) |
            ((static_cast<uint16_t>(from) & 0x7Fu) << 7) |
            (promote ? (1u << 15) : 0u)
        ));
    }

    static constexpr Move make_drop(HandPiece hp, Square to) noexcept {
        return Move(static_cast<uint16_t>(
            (static_cast<uint16_t>(to) & 0x7Fu) |
            ((static_cast<uint16_t>(hp) & 0x7Fu) << 7) |
            (1u << 14)
        ));
    }

    constexpr uint16_t raw() const noexcept { return raw_; }
    constexpr bool is_none() const noexcept { return raw_ == 0; }
    constexpr explicit operator bool() const noexcept { return raw_ != 0; }

    constexpr Square to() const noexcept { return static_cast<Square>(raw_ & 0x7Fu); }
    constexpr Square from() const noexcept { return static_cast<Square>((raw_ >> 7) & 0x7Fu); }
    constexpr HandPiece drop_piece() const noexcept {
        return static_cast<HandPiece>((raw_ >> 7) & 0x7Fu);
    }
    constexpr bool is_drop() const noexcept { return (raw_ & (1u << 14)) != 0; }
    constexpr bool is_promote() const noexcept { return (raw_ & (1u << 15)) != 0; }

    constexpr bool operator==(Move rhs) const noexcept { return raw_ == rhs.raw_; }
    constexpr bool operator!=(Move rhs) const noexcept { return raw_ != rhs.raw_; }

    std::string to_usi() const {
        if (is_none()) {
            return "resign";
        }
        if (is_drop()) {
            static constexpr std::array<char, kHandPieceCount> kDropChars = {
                'P', 'L', 'N', 'S', 'G', 'B', 'R'
            };
            std::string s;
            s.reserve(4);
            s.push_back(kDropChars[hand_piece_index(drop_piece())]);
            s.push_back('*');
            s += square_to_usi(to());
            return s;
        }
        std::string s = square_to_usi(from()) + square_to_usi(to());
        if (is_promote()) {
            s.push_back('+');
        }
        return s;
    }

    static std::optional<Move> from_usi(std::string_view usi) noexcept {
        if (usi.size() != 4 && usi.size() != 5) {
            return std::nullopt;
        }
        if (usi[1] == '*') {
            if (usi.size() != 4) {
                return std::nullopt;
            }
            std::optional<HandPiece> hp;
            switch (usi[0]) {
                case 'P': hp = HandPiece::Pawn; break;
                case 'L': hp = HandPiece::Lance; break;
                case 'N': hp = HandPiece::Knight; break;
                case 'S': hp = HandPiece::Silver; break;
                case 'G': hp = HandPiece::Gold; break;
                case 'B': hp = HandPiece::Bishop; break;
                case 'R': hp = HandPiece::Rook; break;
                default: return std::nullopt;
            }
            const auto to_sq = square_from_usi(usi[2], usi[3]);
            if (!to_sq.has_value()) {
                return std::nullopt;
            }
            return Move::make_drop(*hp, *to_sq);
        }

        const auto from_sq = square_from_usi(usi[0], usi[1]);
        const auto to_sq = square_from_usi(usi[2], usi[3]);
        if (!from_sq.has_value() || !to_sq.has_value() || *from_sq == *to_sq) {
            return std::nullopt;
        }
        bool promote = false;
        if (usi.size() == 5) {
            if (usi[4] != '+') {
                return std::nullopt;
            }
            promote = true;
        }
        return Move::make_normal(*from_sq, *to_sq, promote);
    }

private:
    uint16_t raw_;
};

enum class RepetitionStatus : uint8_t {
    None = 0, // Fewer than 4 identical positions
    Draw = 1, // 4-fold repetition (Sennichite)
    Win = 2,  // 4-fold perpetual check by opponent -> current side wins
    Loss = 3, // 4-fold perpetual check by current side -> current side loses
};

} // namespace shogi
