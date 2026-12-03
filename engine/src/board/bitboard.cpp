#include "board/bitboard.hpp"

namespace shogi {

namespace {

bool in_bounds(int col, int rank) noexcept {
    return col >= 0 && col < kBoardSize && rank >= 0 && rank < kBoardSize;
}

Bitboard positive_ray_attacks(const AttackTables& t, RayDir dir, Square sq, Bitboard occ) noexcept {
    const auto d = static_cast<std::size_t>(dir);
    Bitboard attacks = t.ray[d][static_cast<std::size_t>(sq)];
    const Bitboard blockers = attacks & occ;
    if (blockers.any()) {
        const Square blocker = blockers.lsb();
        attacks ^= t.ray[d][static_cast<std::size_t>(blocker)];
    }
    return attacks;
}

Bitboard negative_ray_attacks(const AttackTables& t, RayDir dir, Square sq, Bitboard occ) noexcept {
    const auto d = static_cast<std::size_t>(dir);
    Bitboard attacks = t.ray[d][static_cast<std::size_t>(sq)];
    const Bitboard blockers = attacks & occ;
    if (blockers.any()) {
        const Square blocker = blockers.msb();
        attacks ^= t.ray[d][static_cast<std::size_t>(blocker)];
    }
    return attacks;
}

AttackTables build_attack_tables() noexcept {
    AttackTables t{};

    for (Square sq = 0; sq < kNumSquares; ++sq) {
        const auto s = static_cast<std::size_t>(sq);
        t.square_bb[s] = Bitboard::from_square(sq);
        t.col_bb[static_cast<std::size_t>(col_of(sq))] |= t.square_bb[s];
        t.rank_bb[static_cast<std::size_t>(rank_of(sq))] |= t.square_bb[s];
    }

    constexpr int kRayDCol[kRayDirCount]  = {  0,  0, -1,  1, -1,  1, -1,  1 };
    constexpr int kRayDRank[kRayDirCount] = { -1,  1,  0,  0, -1, -1,  1,  1 };

    for (Square sq = 0; sq < kNumSquares; ++sq) {
        const int c = col_of(sq);
        const int r = rank_of(sq);
        const auto s = static_cast<std::size_t>(sq);

        // Pawn
        if (in_bounds(c, r - 1)) t.pawn[color_index(Color::Black)][s].set(square_from_col_rank(c, r - 1));
        if (in_bounds(c, r + 1)) t.pawn[color_index(Color::White)][s].set(square_from_col_rank(c, r + 1));

        // Knight
        constexpr int kKnightDCol[2] = { -1, 1 };
        for (int dc : kKnightDCol) {
            if (in_bounds(c + dc, r - 2)) {
                t.knight[color_index(Color::Black)][s].set(square_from_col_rank(c + dc, r - 2));
            }
            if (in_bounds(c + dc, r + 2)) {
                t.knight[color_index(Color::White)][s].set(square_from_col_rank(c + dc, r + 2));
            }
        }

        // Silver
        constexpr int kSilverBlack[5][2] = { {-1, -1}, {0, -1}, {1, -1}, {-1, 1}, {1, 1} };
        for (const auto& d : kSilverBlack) {
            if (in_bounds(c + d[0], r + d[1])) {
                t.silver[color_index(Color::Black)][s].set(square_from_col_rank(c + d[0], r + d[1]));
            }
            if (in_bounds(c + d[0], r - d[1])) {
                t.silver[color_index(Color::White)][s].set(square_from_col_rank(c + d[0], r - d[1]));
            }
        }

        // Gold
        constexpr int kGoldBlack[6][2] = { {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {0, 1} };
        for (const auto& d : kGoldBlack) {
            if (in_bounds(c + d[0], r + d[1])) {
                t.gold[color_index(Color::Black)][s].set(square_from_col_rank(c + d[0], r + d[1]));
            }
            if (in_bounds(c + d[0], r - d[1])) {
                t.gold[color_index(Color::White)][s].set(square_from_col_rank(c + d[0], r - d[1]));
            }
        }

        // King
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dc == 0 && dr == 0) continue;
                if (in_bounds(c + dc, r + dr)) {
                    t.king[s].set(square_from_col_rank(c + dc, r + dr));
                }
            }
        }

        // Rays
        for (std::size_t dir = 0; dir < kRayDirCount; ++dir) {
            int nc = c + kRayDCol[dir];
            int nr = r + kRayDRank[dir];
            while (in_bounds(nc, nr)) {
                t.ray[dir][s].set(square_from_col_rank(nc, nr));
                nc += kRayDCol[dir];
                nr += kRayDRank[dir];
            }
        }
    }

    // Between and Line tables
    for (Square sq1 = 0; sq1 < kNumSquares; ++sq1) {
        const int c1 = col_of(sq1);
        const int r1 = rank_of(sq1);
        const auto s1 = static_cast<std::size_t>(sq1);

        for (Square sq2 = 0; sq2 < kNumSquares; ++sq2) {
            if (sq1 == sq2) continue;
            const int c2 = col_of(sq2);
            const int r2 = rank_of(sq2);
            const int dc = c2 - c1;
            const int dr = r2 - r1;

            int step_c = 0;
            int step_r = 0;
            if (dc == 0) {
                step_r = (dr > 0) ? 1 : -1;
            } else if (dr == 0) {
                step_c = (dc > 0) ? 1 : -1;
            } else if (dc == dr) {
                step_c = (dc > 0) ? 1 : -1;
                step_r = step_c;
            } else if (dc == -dr) {
                step_c = (dc > 0) ? 1 : -1;
                step_r = -step_c;
            } else {
                continue;
            }

            const auto s2 = static_cast<std::size_t>(sq2);

            // Strictly between sq1 and sq2
            int nc = c1 + step_c;
            int nr = r1 + step_r;
            while (nc != c2 || nr != r2) {
                t.between[s1][s2].set(square_from_col_rank(nc, nr));
                nc += step_c;
                nr += step_r;
            }

            // Full line through sq1 and sq2
            Bitboard line_mask = t.square_bb[s1];
            nc = c1 + step_c;
            nr = r1 + step_r;
            while (in_bounds(nc, nr)) {
                line_mask.set(square_from_col_rank(nc, nr));
                nc += step_c;
                nr += step_r;
            }
            nc = c1 - step_c;
            nr = r1 - step_r;
            while (in_bounds(nc, nr)) {
                line_mask.set(square_from_col_rank(nc, nr));
                nc -= step_c;
                nr -= step_r;
            }
            t.line[s1][s2] = line_mask;
        }
    }

    return t;
}

} // namespace

const AttackTables& attack_tables() noexcept {
    static const AttackTables kTables = build_attack_tables();
    return kTables;
}

Bitboard lance_attacks(Color c, Square sq, Bitboard occ) noexcept {
    const auto& t = attack_tables();
    if (c == Color::Black) {
        return negative_ray_attacks(t, RayDir::North, sq, occ);
    }
    return positive_ray_attacks(t, RayDir::South, sq, occ);
}

Bitboard bishop_attacks(Square sq, Bitboard occ) noexcept {
    const auto& t = attack_tables();
    return negative_ray_attacks(t, RayDir::NW, sq, occ) |
           negative_ray_attacks(t, RayDir::NE, sq, occ) |
           positive_ray_attacks(t, RayDir::SW, sq, occ) |
           positive_ray_attacks(t, RayDir::SE, sq, occ);
}

Bitboard rook_attacks(Square sq, Bitboard occ) noexcept {
    const auto& t = attack_tables();
    return negative_ray_attacks(t, RayDir::North, sq, occ) |
           positive_ray_attacks(t, RayDir::South, sq, occ) |
           negative_ray_attacks(t, RayDir::West, sq, occ) |
           positive_ray_attacks(t, RayDir::East, sq, occ);
}

Bitboard horse_attacks(Square sq, Bitboard occ) noexcept {
    return bishop_attacks(sq, occ) | king_attacks(sq);
}

Bitboard dragon_attacks(Square sq, Bitboard occ) noexcept {
    return rook_attacks(sq, occ) | king_attacks(sq);
}

Bitboard piece_attacks(Color c, PieceType pt, Square sq, Bitboard occ) noexcept {
    switch (pt) {
        case PieceType::Pawn:      return pawn_attacks(c, sq);
        case PieceType::Lance:     return lance_attacks(c, sq, occ);
        case PieceType::Knight:    return knight_attacks(c, sq);
        case PieceType::Silver:    return silver_attacks(c, sq);
        case PieceType::Gold:
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver: return gold_attacks(c, sq);
        case PieceType::Bishop:    return bishop_attacks(sq, occ);
        case PieceType::Rook:      return rook_attacks(sq, occ);
        case PieceType::King:      return king_attacks(sq);
        case PieceType::Horse:     return horse_attacks(sq, occ);
        case PieceType::Dragon:    return dragon_attacks(sq, occ);
        case PieceType::None:
        default:                   return Bitboard{};
    }
}

} // namespace shogi
