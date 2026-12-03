#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "board/movegen.hpp"
#include "board/position.hpp"
#include "board/types.hpp"
#include "eval/feature_encoder.hpp"
#include "eval/policy_index.hpp"
#include "version.hpp"

namespace {

using namespace shogi;

float node_at(const EvalInput& in, int tok, int ch) {
    return in.node_feat[static_cast<std::size_t>(tok) * kNodeFeatDim +
                        static_cast<std::size_t>(ch)];
}

uint8_t edge_at(const EvalInput& in, int from_tok, int to_tok, int ch) {
    return in.edge_feat[(static_cast<std::size_t>(from_tok) * kNumTokens +
                         static_cast<std::size_t>(to_tok)) *
                            kEdgeFeatDim +
                        static_cast<std::size_t>(ch)];
}

void verify_policy_roundtrip(const Position& pos) {
    const auto moves = generate_legal_moves(pos);
    std::unordered_set<int> seen_ids;
    seen_ids.reserve(moves.size());

    for (Move m : moves) {
        const int pid = move_to_policy_id(m, pos.side_to_move());
        ASSERT_GE(pid, 0) << "Move " << m.to_usi() << " produced negative policy_id";
        ASSERT_LT(pid, static_cast<int>(kPolicySize))
            << "Move " << m.to_usi() << " produced out-of-range policy_id";
        EXPECT_TRUE(seen_ids.insert(pid).second)
            << "Duplicate policy_id " << pid << " for move " << m.to_usi();

        const auto decoded = policy_id_to_move(pid, pos);
        ASSERT_TRUE(decoded.has_value())
            << "Failed to decode policy_id " << pid << " for move " << m.to_usi();
        EXPECT_EQ(*decoded, m)
            << "Round-trip mismatch: expected " << m.to_usi()
            << ", got " << decoded->to_usi();
    }
}

void verify_basic_node_invariants(const EvalInput& in) {
    // Board tokens 0..80
    for (int sq = 0; sq < kNumSquares; ++sq) {
        float onehot_sum = 0.0f;
        for (int ch = 0; ch <= 28; ++ch) {
            const float v = node_at(in, sq, ch);
            EXPECT_TRUE(v == 0.0f || v == 1.0f);
            onehot_sum += v;
        }
        EXPECT_FLOAT_EQ(onehot_sum, 1.0f) << "Board sq " << sq;
        EXPECT_FLOAT_EQ(node_at(in, sq, 29), 1.0f);
        EXPECT_FLOAT_EQ(node_at(in, sq, 30), 0.0f);
        for (int ch = 31; ch <= 37; ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, sq, ch), 0.0f);
        }
        EXPECT_FLOAT_EQ(node_at(in, sq, 38), static_cast<float>(col_of(sq)) / 8.0f);
        EXPECT_FLOAT_EQ(node_at(in, sq, 39), static_cast<float>(rank_of(sq)) / 8.0f);
        for (int ch = 52; ch < static_cast<int>(kNodeFeatDim); ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, sq, ch), 0.0f);
        }
    }

    // Hand tokens 81..94
    for (int hp = 0; hp < static_cast<int>(kHandPieceCount); ++hp) {
        const int self_tok = kNumSquares + hp;
        const int opp_tok = kNumSquares + static_cast<int>(kHandPieceCount) + hp;

        for (int ch = 0; ch <= 28; ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, self_tok, ch), (ch == 1 + hp) ? 1.0f : 0.0f);
            EXPECT_FLOAT_EQ(node_at(in, opp_tok, ch), (ch == 15 + hp) ? 1.0f : 0.0f);
        }
        EXPECT_FLOAT_EQ(node_at(in, self_tok, 29), 0.0f);
        EXPECT_FLOAT_EQ(node_at(in, self_tok, 30), 1.0f);
        EXPECT_FLOAT_EQ(node_at(in, opp_tok, 29), 0.0f);
        EXPECT_FLOAT_EQ(node_at(in, opp_tok, 30), 1.0f);

        for (int ch = 38; ch <= 45; ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, self_tok, ch), 0.0f);
            EXPECT_FLOAT_EQ(node_at(in, opp_tok, ch), 0.0f);
        }
        for (int ch = 52; ch < static_cast<int>(kNodeFeatDim); ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, self_tok, ch), 0.0f);
            EXPECT_FLOAT_EQ(node_at(in, opp_tok, ch), 0.0f);
        }
    }

    // Global channels 46..51 must be identical across all 95 tokens
    for (int tok = 1; tok < static_cast<int>(kNumTokens); ++tok) {
        for (int ch = 46; ch <= 51; ++ch) {
            EXPECT_FLOAT_EQ(node_at(in, tok, ch), node_at(in, 0, ch));
        }
    }
}

TEST(EncoderTest, PolicyIdRoundTripAndInjectivity) {
    // 1. Startpos
    Position pos;
    verify_policy_roundtrip(pos);

    // 2. Matsuri position (White to move, 207 legal moves)
    ASSERT_TRUE(pos.set_sfen(
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1"));
    verify_policy_roundtrip(pos);

    // 3. 593-move position (Black to move)
    ASSERT_TRUE(pos.set_sfen("R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1"));
    verify_policy_roundtrip(pos);

    // 4. White-to-move position with knights, promotions, and drops
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/2n3n2/9/4K4 w 2r2b4g4s2n4l18p 10"));
    verify_policy_roundtrip(pos);
}

TEST(EncoderTest, PolicyIdExactFormulasAndEdgeCases) {
    // 7g7f (Black) and 3c3d (White) are 180-degree symmetric -> identical Policy ID!
    const auto b_move = Move::from_usi("7g7f");
    const auto w_move = Move::from_usi("3c3d");
    ASSERT_TRUE(b_move.has_value());
    ASSERT_TRUE(w_move.has_value());

    const int b_id = move_to_policy_id(*b_move, Color::Black);
    const int w_id = move_to_policy_id(*w_move, Color::White);
    EXPECT_EQ(b_id, w_id);
    // 7f = col 2, rank 5 -> sq = 5*9 + 2 = 47; dir = 0 (Up), unpromoted -> label = 0
    EXPECT_EQ(b_id, 47 * 27 + 0);

    // Knight left (dir 8) and Knight right (dir 9), promoted (+10)
    const auto kn_left = Move::from_usi("5e6c+");
    const auto kn_right = Move::from_usi("5e4c+");
    ASSERT_TRUE(kn_left.has_value());
    ASSERT_TRUE(kn_right.has_value());
    // 6c = col 3, rank 2 -> sq = 21; label = 10 + 8 = 18
    EXPECT_EQ(move_to_policy_id(*kn_left, Color::Black), 21 * 27 + 18);
    // 4c = col 5, rank 2 -> sq = 23; label = 10 + 9 = 19
    EXPECT_EQ(move_to_policy_id(*kn_right, Color::Black), 23 * 27 + 19);

    // Drop: R*5e for Black -> 5e = col 4, rank 4 -> sq = 40; hp(Rook) = 6 -> label = 26
    const auto drop_r = Move::from_usi("R*5e");
    ASSERT_TRUE(drop_r.has_value());
    EXPECT_EQ(move_to_policy_id(*drop_r, Color::Black), 40 * 27 + 26);

    // Invalid moves and out-of-range policy IDs
    EXPECT_EQ(move_to_policy_id(Move::none(), Color::Black), -1);
    Position pos;
    EXPECT_FALSE(policy_id_to_move(-1, pos).has_value());
    EXPECT_FALSE(policy_id_to_move(static_cast<int>(kPolicySize), pos).has_value());
    // Board move with no piece at knight source (knight-left to 5d requires piece at 4f, empty at startpos)
    const int empty_ray_id = make_square(5, 4) * 27 + 8;
    EXPECT_FALSE(policy_id_to_move(empty_ray_id, pos).has_value());
}

TEST(EncoderTest, StartposNodeAndStaticEdgeInvariants) {
    Position pos;
    EvalInput in{};
    encode_position(pos, in);

    verify_basic_node_invariants(in);

    // King indices: Black king at 5i (col 4, rank 8 -> 76), White king at 5a (col 4, rank 0 -> 4)
    EXPECT_EQ(in.king_idx[0], 76);
    EXPECT_EQ(in.king_idx[1], 4);

    // Relative king coordinates at self king (76) and opp king (4)
    EXPECT_FLOAT_EQ(node_at(in, 76, 40), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 76, 41), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 76, 42), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 76, 43), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 76, 44), 1.0f); // (8 - 0) / 8
    EXPECT_FLOAT_EQ(node_at(in, 76, 45), 1.0f);

    // Global features at startpos (ply=1, Black, no check, no hand pieces)
    EXPECT_FLOAT_EQ(node_at(in, 0, 46), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 47), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 48), 1.0f / 256.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 49), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 50), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 51), 0.0f);

    // Static edges: self-loop on all 95 tokens
    for (int i = 0; i < static_cast<int>(kNumTokens); ++i) {
        for (int j = 0; j < static_cast<int>(kNumTokens); ++j) {
            EXPECT_EQ(edge_at(in, i, j, 10), (i == j) ? 1u : 0u);
        }
    }

    // Geometric edges on center square 5e (sq = 40, col = 4, rank = 4)
    const int center = make_square(5, 5);
    int cnt_8nbr = 0;
    int cnt_knight = 0;
    int cnt_rook = 0;
    int cnt_bishop = 0;
    for (int to = 0; to < kNumSquares; ++to) {
        cnt_8nbr += edge_at(in, center, to, 6);
        cnt_knight += edge_at(in, center, to, 7);
        cnt_rook += edge_at(in, center, to, 8);
        cnt_bishop += edge_at(in, center, to, 9);
    }
    EXPECT_EQ(cnt_8nbr, 8);
    EXPECT_EQ(cnt_knight, 4); // (+-1, +-2)
    EXPECT_EQ(cnt_rook, 16);
    EXPECT_EQ(cnt_bishop, 16);

    // King surround mask (ch 11): 5i has 5 neighbors + self = 6; 5a has 5 neighbors + self = 6
    int king_mask_total = 0;
    for (int from = 0; from < static_cast<int>(kNumTokens); ++from) {
        for (int to = 0; to < static_cast<int>(kNumTokens); ++to) {
            king_mask_total += edge_at(in, from, to, 11);
        }
    }
    EXPECT_EQ(king_mask_total, 12);
    EXPECT_EQ(edge_at(in, 76, 76, 11), 1u);
    EXPECT_EQ(edge_at(in, 76, 67, 11), 1u); // 5h
    EXPECT_EQ(edge_at(in, 4, 4, 11), 1u);
    EXPECT_EQ(edge_at(in, 4, 13, 11), 1u); // 5b
}

TEST(EncoderTest, HandCountAndGlobalFeatures) {
    Position pos;
    // Double check on Black king at 5i: White Rook on 5e + White Bishop on 3g (discovered/double check)
    // Ply = 300 (should clamp to 256/256 = 1.0)
    // Black hand: 10P, 2G, 1R (total = 13); White hand: 4P, 1B (total = 5)
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r4/9/6b2/9/4K4 b R2G10Pb4p 300"));
    EvalInput in{};
    encode_position(pos, in);

    verify_basic_node_invariants(in);

    // Double check & ply clamp & hand totals
    EXPECT_FLOAT_EQ(node_at(in, 0, 46), 1.0f); // in_check
    EXPECT_FLOAT_EQ(node_at(in, 0, 47), 1.0f); // double_check
    EXPECT_FLOAT_EQ(node_at(in, 0, 48), 1.0f); // min(300, 256) / 256
    EXPECT_FLOAT_EQ(node_at(in, 0, 49), 1.0f); // Black
    EXPECT_FLOAT_EQ(node_at(in, 0, 50), 13.0f / 38.0f);
    EXPECT_FLOAT_EQ(node_at(in, 0, 51), 5.0f / 38.0f);

    // Self Pawn hand token (81): cnt = 10, max = 18 -> all thresholds 1,2,3,4,6,9 are 1.0
    EXPECT_FLOAT_EQ(node_at(in, 81, 31), 10.0f / 18.0f);
    for (int ch = 32; ch <= 37; ++ch) {
        EXPECT_FLOAT_EQ(node_at(in, 81, ch), 1.0f);
    }

    // Self Gold hand token (85): cnt = 2, max = 4 -> >=1, >=2 are 1.0; >=3..9 are 0.0
    EXPECT_FLOAT_EQ(node_at(in, 85, 31), 2.0f / 4.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 32), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 33), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 34), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 35), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 36), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 85, 37), 0.0f);

    // Opp Pawn hand token (88): cnt = 4, max = 18 -> >=1,2,3,4 are 1.0; >=6,9 are 0.0
    EXPECT_FLOAT_EQ(node_at(in, 88, 31), 4.0f / 18.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 32), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 33), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 34), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 35), 1.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 36), 0.0f);
    EXPECT_FLOAT_EQ(node_at(in, 88, 37), 0.0f);
}

TEST(EncoderTest, DirectAttacksAndSlidingXrayPin) {
    Position pos;
    // File 5: 5a = k (3rd blocker), 5c = p (2nd blocker), 5f = P (1st blocker), 5h = R (Black rook), 5i = K
    ASSERT_TRUE(pos.set_sfen("4k4/9/4p4/9/9/4P4/9/4R4/4K4 b - 1"));
    EvalInput in{};
    encode_position(pos, in);

    const int rook_sq = make_square(5, 8); // 5h
    const int sq_5g = make_square(5, 7);
    const int sq_5f = make_square(5, 6); // 1st blocker
    const int sq_5e = make_square(5, 5);
    const int sq_5d = make_square(5, 4);
    const int sq_5c = make_square(5, 3); // 2nd blocker
    const int sq_5b = make_square(5, 2);
    const int sq_5a = make_square(5, 1); // beyond 2nd blocker

    // Direct attacks (ch 0): 5g and 5f (up to and including 1st blocker)
    EXPECT_EQ(edge_at(in, rook_sq, sq_5g, 0), 1u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5f, 0), 1u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5e, 0), 0u);

    // X-ray / through-pin (ch 2): strictly after 1st blocker up to and including 2nd blocker (5e, 5d, 5c)
    EXPECT_EQ(edge_at(in, rook_sq, sq_5g, 2), 0u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5f, 2), 0u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5e, 2), 1u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5d, 2), 1u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5c, 2), 1u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5b, 2), 0u);
    EXPECT_EQ(edge_at(in, rook_sq, sq_5a, 2), 0u);
}

TEST(EncoderTest, DropChannelsUchifuzumeNifuAndOppDeadEnd) {
    Position pos;
    // Uchifuzume setup: White king on 5a, White lances on 6a/4a, Black gold on 5c defending 5b.
    // Also Black pawn on 9g (Nifu on file 9), White pawn on 1c (opp Nifu on file 1).
    // Black has P in hand; White has P, L, N in hand.
    ASSERT_TRUE(pos.set_sfen("3lkl3/9/4G3p/9/9/9/P8/9/4K4 b Ppln 1"));
    EvalInput in{};
    encode_position(pos, in);

    // ch 4 (self pawn drop, tok 81):
    // 5b is Uchifuzume -> MUST be 0!
    EXPECT_EQ(edge_at(in, 81, make_square(5, 2), 4), 0u);
    // File 9 (e.g. 9e) is Nifu -> MUST be 0!
    EXPECT_EQ(edge_at(in, 81, make_square(9, 5), 4), 0u);
    // Rank 1 (e.g. 2a) is dead-end -> MUST be 0!
    EXPECT_EQ(edge_at(in, 81, make_square(2, 1), 4), 0u);
    // Normal empty square 3e -> MUST be 1!
    EXPECT_EQ(edge_at(in, 81, make_square(3, 5), 4), 1u);

    // ch 5 (opp drops, White moving DOWN in normalized perspective):
    // Opp Pawn (tok 88): rank 9 (i) is dead-end -> 0; file 1 (1e) is opp Nifu -> 0; 3e -> 1
    EXPECT_EQ(edge_at(in, 88, make_square(3, 9), 5), 0u);
    EXPECT_EQ(edge_at(in, 88, make_square(1, 5), 5), 0u);
    EXPECT_EQ(edge_at(in, 88, make_square(3, 5), 5), 1u);

    // Opp Lance (tok 89): rank 9 (i) is dead-end -> 0; rank 8 (h) -> 1
    EXPECT_EQ(edge_at(in, 89, make_square(3, 9), 5), 0u);
    EXPECT_EQ(edge_at(in, 89, make_square(3, 8), 5), 1u);

    // Opp Knight (tok 90): rank 8 (h) and 9 (i) are dead-end -> 0; rank 7 (g) -> 1
    EXPECT_EQ(edge_at(in, 90, make_square(3, 9), 5), 0u);
    EXPECT_EQ(edge_at(in, 90, make_square(3, 8), 5), 0u);
    EXPECT_EQ(edge_at(in, 90, make_square(3, 7), 5), 1u);
}

TEST(EncoderTest, ColorFlip180Symmetry) {
    // Black-to-move position and its exact 180-degree rotated, color-swapped twin (White-to-move).
    Position pos_b;
    Position pos_w;
    ASSERT_TRUE(pos_b.set_sfen(
        "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b P2g 15"));
    ASSERT_TRUE(pos_w.set_sfen(
        "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w 2Gp 15"));

    EvalInput in_b{};
    EvalInput in_w{};
    encode_position(pos_b, in_b);
    encode_position(pos_w, in_w);

    // King indices must be identical
    EXPECT_EQ(in_b.king_idx, in_w.king_idx);

    // Edge features must be byte-for-byte identical
    EXPECT_EQ(in_b.edge_feat, in_w.edge_feat);

    // Node features must be identical everywhere EXCEPT ch 49 (is_black)
    for (int tok = 0; tok < static_cast<int>(kNumTokens); ++tok) {
        for (int ch = 0; ch < static_cast<int>(kNodeFeatDim); ++ch) {
            if (ch == 49) {
                EXPECT_FLOAT_EQ(node_at(in_b, tok, ch), 1.0f);
                EXPECT_FLOAT_EQ(node_at(in_w, tok, ch), 0.0f);
            } else {
                EXPECT_FLOAT_EQ(node_at(in_b, tok, ch), node_at(in_w, tok, ch))
                    << "Mismatch at tok=" << tok << " ch=" << ch;
            }
        }
    }
}

TEST(EncoderTest, MissingKingHandledGracefully) {
    Position pos;
    // Position without White king (e.g., tsume-shogi or edge-case SFEN)
    ASSERT_TRUE(pos.set_sfen("9/9/9/9/4R4/9/9/9/4K4 b - 1"));
    EvalInput in{};
    encode_position(pos, in);

    EXPECT_EQ(in.king_idx[0], make_square(5, 9));
    EXPECT_EQ(in.king_idx[1], 0);

    // Opp king relative coords (ch 43..45) must all be 0.0
    for (int sq = 0; sq < kNumSquares; ++sq) {
        EXPECT_FLOAT_EQ(node_at(in, sq, 43), 0.0f);
        EXPECT_FLOAT_EQ(node_at(in, sq, 44), 0.0f);
        EXPECT_FLOAT_EQ(node_at(in, sq, 45), 0.0f);
    }

    // ch 11 (king surround mask) must NOT be set at fallback square 0 for missing opp king
    EXPECT_EQ(edge_at(in, 0, 0, 11), 0u);
    EXPECT_EQ(edge_at(in, 0, 1, 11), 0u);
    // While self king at 5i (76) still has its surround mask set
    EXPECT_EQ(edge_at(in, 76, 76, 11), 1u);
}

} // namespace
