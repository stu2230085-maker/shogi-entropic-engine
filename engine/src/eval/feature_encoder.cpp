#include "eval/feature_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>

#include "board/bitboard.hpp"
#include "board/movegen.hpp"
#include "board/types.hpp"

namespace shogi {

namespace {

// Maximum hand counts in order: Pawn, Lance, Knight, Silver, Gold, Bishop, Rook.
inline constexpr std::array<int, kHandPieceCount> kMaxHandCounts = {18, 4, 4, 4, 4, 2, 2};

inline constexpr std::size_t node_offset(int token, int ch) noexcept {
    return static_cast<std::size_t>(token) * kNodeFeatDim + static_cast<std::size_t>(ch);
}

inline constexpr std::size_t edge_offset(int from_tok, int to_tok, int ch) noexcept {
    return (static_cast<std::size_t>(from_tok) * kNumTokens + static_cast<std::size_t>(to_tok)) *
               kEdgeFeatDim +
           static_cast<std::size_t>(ch);
}

inline constexpr bool in_board(int col, int rank) noexcept {
    return col >= 0 && col < kBoardSize && rank >= 0 && rank < kBoardSize;
}

// Precomputed static edge channels (ch 6..10) that depend only on board/token topology.
struct StaticEdgeTable {
    std::array<uint8_t, kNumTokens * kNumTokens * kEdgeFeatDim> base{};
};

StaticEdgeTable build_static_edge_table() {
    StaticEdgeTable tbl{};

    // Geometric edges on board tokens 0..80 (ch 6..9)
    for (int from = 0; from < kNumSquares; ++from) {
        const int fc = col_of(from);
        const int fr = rank_of(from);
        for (int to = 0; to < kNumSquares; ++to) {
            if (from == to) {
                continue;
            }
            const int adc = std::abs(col_of(to) - fc);
            const int adr = std::abs(rank_of(to) - fr);

            // ch 6: 8-neighborhood
            if (std::max(adc, adr) == 1) {
                tbl.base[edge_offset(from, to, 6)] = 1;
            }
            // ch 7: Knight jump (both forward and backward)
            if (adc == 1 && adr == 2) {
                tbl.base[edge_offset(from, to, 7)] = 1;
            }
            // ch 8: Rook line
            if (adc == 0 || adr == 0) {
                tbl.base[edge_offset(from, to, 8)] = 1;
            }
            // ch 9: Bishop line
            if (adc == adr) {
                tbl.base[edge_offset(from, to, 9)] = 1;
            }
        }
    }

    // ch 10: Self-loop for all 95 tokens (0..94)
    for (int tok = 0; tok < static_cast<int>(kNumTokens); ++tok) {
        tbl.base[edge_offset(tok, tok, 10)] = 1;
    }

    return tbl;
}

const StaticEdgeTable& static_edge_table() {
    static const StaticEdgeTable kTable = build_static_edge_table();
    return kTable;
}

void mark_xray_ray(
    EvalInput& out,
    Square from_orig,
    int from_norm,
    int dc,
    int dr,
    Bitboard occ,
    bool flip,
    int ch) noexcept {
    int c = col_of(from_orig) + dc;
    int r = rank_of(from_orig) + dr;
    int blockers = 0;

    while (in_board(c, r)) {
        const Square sq_orig = square_from_col_rank(c, r);
        const bool occupied = occ.test(sq_orig);
        if (blockers == 0) {
            if (occupied) {
                blockers = 1;
            }
        } else {
            const int to_norm = flip ? rotate180(sq_orig) : sq_orig;
            out.edge_feat[edge_offset(from_norm, to_norm, ch)] = 1;
            if (occupied) {
                break;
            }
        }
        c += dc;
        r += dr;
    }
}

void fill_hand_count_features(EvalInput& out, int tok, int cnt, int max_cnt) noexcept {
    out.node_feat[node_offset(tok, 31)] =
        static_cast<float>(cnt) / static_cast<float>(max_cnt);
    out.node_feat[node_offset(tok, 32)] = (cnt >= 1) ? 1.0f : 0.0f;
    out.node_feat[node_offset(tok, 33)] = (cnt >= 2) ? 1.0f : 0.0f;
    out.node_feat[node_offset(tok, 34)] = (cnt >= 3) ? 1.0f : 0.0f;
    out.node_feat[node_offset(tok, 35)] = (cnt >= 4) ? 1.0f : 0.0f;
    out.node_feat[node_offset(tok, 36)] = (cnt >= 6) ? 1.0f : 0.0f;
    out.node_feat[node_offset(tok, 37)] = (cnt >= 9) ? 1.0f : 0.0f;
}

} // namespace

void encode_position(const Position& pos, EvalInput& out) {
    out.node_feat.fill(0.0f);
    out.edge_feat = static_edge_table().base;

    const Color self = pos.side_to_move();
    const Color opp = opponent(self);
    const bool flip = (self == Color::White);

    const auto to_norm = [flip](Square sq) noexcept -> int {
        return flip ? rotate180(sq) : sq;
    };
    const auto to_orig = [flip](int nsq) noexcept -> Square {
        return flip ? rotate180(nsq) : nsq;
    };

    // 1. King indices in normalized coordinates (fallback to 0 if missing for torch.gather safety)
    const Square self_king_orig = pos.king_square(self);
    const Square opp_king_orig = pos.king_square(opp);
    const int self_king_norm = is_valid_square(self_king_orig) ? to_norm(self_king_orig) : -1;
    const int opp_king_norm = is_valid_square(opp_king_orig) ? to_norm(opp_king_orig) : -1;
    out.king_idx[0] = (self_king_norm >= 0) ? static_cast<int64_t>(self_king_norm) : 0;
    out.king_idx[1] = (opp_king_norm >= 0) ? static_cast<int64_t>(opp_king_norm) : 0;

    const int sk_col = (self_king_norm >= 0) ? col_of(self_king_norm) : 0;
    const int sk_rank = (self_king_norm >= 0) ? rank_of(self_king_norm) : 0;
    const int ok_col = (opp_king_norm >= 0) ? col_of(opp_king_norm) : 0;
    const int ok_rank = (opp_king_norm >= 0) ? rank_of(opp_king_norm) : 0;

    // 2. Node features: board tokens 0..80
    for (int nsq = 0; nsq < kNumSquares; ++nsq) {
        const Square orig = to_orig(nsq);
        const Piece p = pos.piece_on(orig);

        if (is_empty(p)) {
            out.node_feat[node_offset(nsq, 0)] = 1.0f;
        } else {
            const int pt = static_cast<int>(piece_type_index(piece_type(p))); // 1..14
            if (piece_color(p) == self) {
                out.node_feat[node_offset(nsq, pt)] = 1.0f; // ch 1..14
            } else {
                out.node_feat[node_offset(nsq, 14 + pt)] = 1.0f; // ch 15..28
            }
        }

        // Board token flag
        out.node_feat[node_offset(nsq, 29)] = 1.0f;

        // Coordinates & king-relative distances (ch 38..45)
        const int col = col_of(nsq);
        const int rank = rank_of(nsq);
        out.node_feat[node_offset(nsq, 38)] = static_cast<float>(col) / 8.0f;
        out.node_feat[node_offset(nsq, 39)] = static_cast<float>(rank) / 8.0f;

        if (self_king_norm >= 0) {
            const int dc = col - sk_col;
            const int dr = rank - sk_rank;
            out.node_feat[node_offset(nsq, 40)] = static_cast<float>(dc) / 8.0f;
            out.node_feat[node_offset(nsq, 41)] = static_cast<float>(dr) / 8.0f;
            out.node_feat[node_offset(nsq, 42)] =
                static_cast<float>(std::max(std::abs(dc), std::abs(dr))) / 8.0f;
        }

        if (opp_king_norm >= 0) {
            const int dc = col - ok_col;
            const int dr = rank - ok_rank;
            out.node_feat[node_offset(nsq, 43)] = static_cast<float>(dc) / 8.0f;
            out.node_feat[node_offset(nsq, 44)] = static_cast<float>(dr) / 8.0f;
            out.node_feat[node_offset(nsq, 45)] =
                static_cast<float>(std::max(std::abs(dc), std::abs(dr))) / 8.0f;
        }
    }

    // 3. Node features: hand tokens 81..87 (self) and 88..94 (opp)
    int self_hand_total = 0;
    int opp_hand_total = 0;
    for (int hp = 0; hp < static_cast<int>(kHandPieceCount); ++hp) {
        const auto hand_piece = static_cast<HandPiece>(hp);
        const int max_cnt = kMaxHandCounts[static_cast<std::size_t>(hp)];

        // Self hand token 81 + hp
        const int self_tok = kNumSquares + hp;
        const int self_cnt = static_cast<int>(pos.hand_count(self, hand_piece));
        self_hand_total += self_cnt;
        out.node_feat[node_offset(self_tok, 1 + hp)] = 1.0f;
        out.node_feat[node_offset(self_tok, 30)] = 1.0f;
        fill_hand_count_features(out, self_tok, self_cnt, max_cnt);

        // Opponent hand token 88 + hp
        const int opp_tok = kNumSquares + static_cast<int>(kHandPieceCount) + hp;
        const int opp_cnt = static_cast<int>(pos.hand_count(opp, hand_piece));
        opp_hand_total += opp_cnt;
        out.node_feat[node_offset(opp_tok, 15 + hp)] = 1.0f;
        out.node_feat[node_offset(opp_tok, 30)] = 1.0f;
        fill_hand_count_features(out, opp_tok, opp_cnt, max_cnt);
    }

    // 4. Node features: global features (ch 46..51) broadcast to all 95 tokens
    const int num_checkers = pos.checkers().popcount();
    const float f_in_check = (num_checkers >= 1) ? 1.0f : 0.0f;
    const float f_double_check = (num_checkers >= 2) ? 1.0f : 0.0f;
    const float f_ply = std::min(static_cast<float>(pos.ply()), 256.0f) / 256.0f;
    const float f_is_black = (self == Color::Black) ? 1.0f : 0.0f;
    const float f_self_hand = static_cast<float>(self_hand_total) / 38.0f;
    const float f_opp_hand = static_cast<float>(opp_hand_total) / 38.0f;

    for (int tok = 0; tok < static_cast<int>(kNumTokens); ++tok) {
        out.node_feat[node_offset(tok, 46)] = f_in_check;
        out.node_feat[node_offset(tok, 47)] = f_double_check;
        out.node_feat[node_offset(tok, 48)] = f_ply;
        out.node_feat[node_offset(tok, 49)] = f_is_black;
        out.node_feat[node_offset(tok, 50)] = f_self_hand;
        out.node_feat[node_offset(tok, 51)] = f_opp_hand;
    }

    // 5. Edge features: ch 0/1 (direct attacks) and ch 2/3 (sliding X-ray / through-pin)
    const Bitboard occ = pos.pieces();
    for (int from_norm = 0; from_norm < kNumSquares; ++from_norm) {
        const Square from_orig = to_orig(from_norm);
        const Piece p = pos.piece_on(from_orig);
        if (is_empty(p)) {
            continue;
        }

        const Color c = piece_color(p);
        const PieceType pt = piece_type(p);
        const bool is_self = (c == self);
        const int direct_ch = is_self ? 0 : 1;
        const int xray_ch = is_self ? 2 : 3;

        Bitboard atk = piece_attacks(c, pt, from_orig, occ);
        while (atk.any()) {
            const Square dst_orig = atk.pop_lsb();
            const int dst_norm = to_norm(dst_orig);
            out.edge_feat[edge_offset(from_norm, dst_norm, direct_ch)] = 1;
        }

        if (pt == PieceType::Lance) {
            const int dr = (c == Color::Black) ? -1 : 1;
            mark_xray_ray(out, from_orig, from_norm, 0, dr, occ, flip, xray_ch);
        } else if (pt == PieceType::Bishop || pt == PieceType::Horse) {
            mark_xray_ray(out, from_orig, from_norm, -1, -1, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, 1, -1, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, -1, 1, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, 1, 1, occ, flip, xray_ch);
        } else if (pt == PieceType::Rook || pt == PieceType::Dragon) {
            mark_xray_ray(out, from_orig, from_norm, 0, -1, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, 0, 1, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, -1, 0, occ, flip, xray_ch);
            mark_xray_ray(out, from_orig, from_norm, 1, 0, occ, flip, xray_ch);
        }
    }

    // 6. Edge features: ch 4 (self legal drop destinations)
    MoveList legal_moves;
    generate_legal_moves(pos, legal_moves);
    for (Move m : legal_moves) {
        if (m.is_drop()) {
            const int from_tok = kNumSquares + static_cast<int>(hand_piece_index(m.drop_piece()));
            const int dst_norm = to_norm(m.to());
            out.edge_feat[edge_offset(from_tok, dst_norm, 4)] = 1;
        }
    }

    // 7. Edge features: ch 5 (opponent pseudo-legal drop destinations)
    std::array<bool, kBoardSize> opp_pawn_col{};
    Bitboard opp_pawns = pos.pieces(opp, PieceType::Pawn);
    while (opp_pawns.any()) {
        const Square sq_orig = opp_pawns.pop_lsb();
        opp_pawn_col[static_cast<std::size_t>(col_of(to_norm(sq_orig)))] = true;
    }

    for (int hp = 0; hp < static_cast<int>(kHandPieceCount); ++hp) {
        const auto hand_piece = static_cast<HandPiece>(hp);
        if (pos.hand_count(opp, hand_piece) == 0) {
            continue;
        }
        const int from_tok = kNumSquares + static_cast<int>(kHandPieceCount) + hp;
        for (int dst_norm = 0; dst_norm < kNumSquares; ++dst_norm) {
            const Square dst_orig = to_orig(dst_norm);
            if (!is_empty(pos.piece_on(dst_orig))) {
                continue;
            }
            const int dst_rank = rank_of(dst_norm);
            const int dst_col = col_of(dst_norm);
            if (hand_piece == HandPiece::Pawn) {
                if (dst_rank == 8 || opp_pawn_col[static_cast<std::size_t>(dst_col)]) {
                    continue;
                }
            } else if (hand_piece == HandPiece::Lance) {
                if (dst_rank == 8) {
                    continue;
                }
            } else if (hand_piece == HandPiece::Knight) {
                if (dst_rank >= 7) {
                    continue;
                }
            }
            out.edge_feat[edge_offset(from_tok, dst_norm, 5)] = 1;
        }
    }

    // 8. Edge features: ch 11 (king surround mask: king square and its 8 neighbors)
    const std::array<int, 2> kings = {self_king_norm, opp_king_norm};
    for (int k_norm : kings) {
        if (k_norm < 0) {
            continue;
        }
        const int kc = col_of(k_norm);
        const int kr = rank_of(k_norm);
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                const int nc = kc + dc;
                const int nr = kr + dr;
                if (in_board(nc, nr)) {
                    const int dst_norm = square_from_col_rank(nc, nr);
                    out.edge_feat[edge_offset(k_norm, dst_norm, 11)] = 1;
                }
            }
        }
    }
}

} // namespace shogi
