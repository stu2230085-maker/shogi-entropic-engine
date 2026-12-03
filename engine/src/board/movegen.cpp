#include "board/movegen.hpp"

namespace shogi {

bool is_uchifuzume(const Position& pos, Square drop_sq) noexcept {
    const Color us = pos.side_to_move();
    const Color them = ~us;
    const Square them_king = pos.king_square(them);
    if (them_king == kSquareNone) {
        return false;
    }

    // Must deliver check to the opponent's king.
    if (!pawn_attacks(us, drop_sq).test(them_king)) {
        return false;
    }

    const Bitboard drop_bb = square_bb(drop_sq);
    const Bitboard occ_after = pos.pieces() | drop_bb;

    // 1. Check if opponent's king can escape (or capture the dropped pawn if undefended).
    const Bitboard occ_no_king = occ_after ^ square_bb(them_king);
    Bitboard king_dests = king_attacks(them_king) & ~pos.pieces(them);
    while (king_dests.any()) {
        const Square to = king_dests.pop_lsb();
        if (!pos.is_attacked(to, us, occ_no_king)) {
            return false;
        }
    }

    // 2. Check if any non-king opponent piece can legally capture the dropped pawn.
    Bitboard capturers = pos.attackers_to(drop_sq, them, occ_after) & ~square_bb(them_king);
    while (capturers.any()) {
        const Square cap_sq = capturers.pop_lsb();
        // After capturing, cap_sq becomes empty while drop_sq remains occupied (by the capturer).
        const Bitboard occ_cap = occ_after ^ square_bb(cap_sq);
        if (!pos.is_attacked(them_king, us, occ_cap)) {
            return false;
        }
    }

    // No legal evasion exists -> Uchifuzume (illegal).
    return true;
}

void generate_legal_moves(const Position& pos, MoveList& moves) noexcept {
    moves.clear();

    const Color us = pos.side_to_move();
    const Color them = ~us;
    const Square ksq = pos.king_square(us);
    const Bitboard occ = pos.pieces();
    const Bitboard us_bb = pos.pieces(us);
    const Bitboard chk = pos.checkers();

    // 1. King moves (always generated, including in double check).
    if (ksq != kSquareNone) {
        const Bitboard occ_no_king = occ ^ square_bb(ksq);
        Bitboard king_dests = king_attacks(ksq) & ~us_bb;
        while (king_dests.any()) {
            const Square to = king_dests.pop_lsb();
            if (!pos.is_attacked(to, them, occ_no_king)) {
                moves.push_back(Move::make_normal(ksq, to, false));
            }
        }
    }

    // Double check: only king moves are legal.
    if (chk.more_than_one()) {
        return;
    }

    // Target squares for non-king moves and drops.
    Bitboard move_targets = ~us_bb;
    Bitboard drop_targets = ~occ;
    if (chk.any() && ksq != kSquareNone) {
        const Square checker_sq = chk.lsb();
        const Bitboard between = between_bb(ksq, checker_sq);
        move_targets = between | square_bb(checker_sq);
        drop_targets = between;
    }

    // 2. Non-king board moves.
    const Bitboard pinned = pos.pinned_pieces(us);
    Bitboard movers = (ksq != kSquareNone) ? (us_bb ^ square_bb(ksq)) : us_bb;

    while (movers.any()) {
        const Square from = movers.pop_lsb();
        const PieceType pt = piece_type(pos.piece_on(from));
        Bitboard dests = piece_attacks(us, pt, from, occ) & move_targets;
        if (pinned.test(from)) {
            dests &= line_bb(ksq, from);
        }

        const bool from_in_zone = is_promotion_zone(us, from);
        const bool promotable = can_promote(pt);

        while (dests.any()) {
            const Square to = dests.pop_lsb();
            const bool can_prom = promotable && (from_in_zone || is_promotion_zone(us, to));

            bool must_prom = false;
            if (pt == PieceType::Pawn || pt == PieceType::Lance) {
                must_prom = is_last_rank(us, to);
            } else if (pt == PieceType::Knight) {
                must_prom = is_last_two_ranks(us, to);
            }

            if (can_prom) {
                moves.push_back(Move::make_normal(from, to, true));
            }
            if (!must_prom) {
                moves.push_back(Move::make_normal(from, to, false));
            }
        }
    }

    // 3. Drop moves.
    if (drop_targets.none()) {
        return;
    }

    const Bitboard no_last_rank = ~rank_bb(us == Color::Black ? 0 : 8);
    const Bitboard no_last_two = no_last_rank & ~rank_bb(us == Color::Black ? 1 : 7);

    // Pawn drops (check dead-end, Nifu, and Uchifuzume).
    if (pos.hand_count(us, HandPiece::Pawn) > 0) {
        Bitboard nifu_mask{};
        Bitboard pawns = pos.pieces(us, PieceType::Pawn);
        while (pawns.any()) {
            nifu_mask |= col_bb(col_of(pawns.pop_lsb()));
        }
        Bitboard pawn_targets = drop_targets & no_last_rank & ~nifu_mask;
        while (pawn_targets.any()) {
            const Square to = pawn_targets.pop_lsb();
            if (!is_uchifuzume(pos, to)) {
                moves.push_back(Move::make_drop(HandPiece::Pawn, to));
            }
        }
    }

    // Lance drops (cannot drop on last rank).
    if (pos.hand_count(us, HandPiece::Lance) > 0) {
        Bitboard lance_targets = drop_targets & no_last_rank;
        while (lance_targets.any()) {
            moves.push_back(Move::make_drop(HandPiece::Lance, lance_targets.pop_lsb()));
        }
    }

    // Knight drops (cannot drop on last 2 ranks).
    if (pos.hand_count(us, HandPiece::Knight) > 0) {
        Bitboard knight_targets = drop_targets & no_last_two;
        while (knight_targets.any()) {
            moves.push_back(Move::make_drop(HandPiece::Knight, knight_targets.pop_lsb()));
        }
    }

    // Silver, Gold, Bishop, Rook drops (any empty target square).
    constexpr std::array<HandPiece, 4> kUnrestrictedDrops = {
        HandPiece::Silver, HandPiece::Gold, HandPiece::Bishop, HandPiece::Rook
    };
    for (HandPiece hp : kUnrestrictedDrops) {
        if (pos.hand_count(us, hp) > 0) {
            Bitboard targets = drop_targets;
            while (targets.any()) {
                moves.push_back(Move::make_drop(hp, targets.pop_lsb()));
            }
        }
    }
}

std::vector<Move> generate_legal_moves(const Position& pos) {
    MoveList list;
    generate_legal_moves(pos, list);
    return std::vector<Move>(list.begin(), list.end());
}

bool is_legal_move(const Position& pos, Move m) noexcept {
    if (m.is_none()) {
        return false;
    }
    MoveList list;
    generate_legal_moves(pos, list);
    return list.contains(m);
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) {
        return 1;
    }

    MoveList moves;
    generate_legal_moves(pos, moves);

    if (depth == 1) {
        return static_cast<uint64_t>(moves.size());
    }

    uint64_t nodes = 0;
    UndoState undo{};
    for (std::size_t i = 0; i < moves.size(); ++i) {
        pos.do_move(moves[i], undo);
        nodes += perft(pos, depth - 1);
        pos.undo_move(moves[i], undo);
    }
    return nodes;
}

} // namespace shogi
