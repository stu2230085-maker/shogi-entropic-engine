#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "board/bitboard.hpp"
#include "board/movegen.hpp"
#include "board/position.hpp"
#include "board/types.hpp"

namespace {

using namespace shogi;

bool has_usi_move(const Position& pos, const std::string& usi) {
    const auto m = Move::from_usi(usi);
    if (!m.has_value()) {
        return false;
    }
    return is_legal_move(pos, *m);
}

TEST(BoardTest, BitboardHelpersAndOperations) {
    for (int i = 0; i < 64; ++i) {
        const uint64_t bit = 1ULL << i;
        EXPECT_EQ(detail::ctz64(bit), i);
        EXPECT_EQ(detail::msb64(bit), i);
        EXPECT_EQ(detail::popcount64(bit), 1);
    }
    EXPECT_EQ(detail::popcount64(0ULL), 0);
    EXPECT_EQ(detail::popcount64(~0ULL), 64);

    Bitboard bb;
    EXPECT_TRUE(bb.none());
    EXPECT_FALSE(bb.any());
    EXPECT_EQ(bb.popcount(), 0);

    for (Square sq = 0; sq < kNumSquares; ++sq) {
        bb.set(sq);
    }
    EXPECT_EQ(bb.popcount(), 81);
    EXPECT_EQ(bb, Bitboard::all());
    EXPECT_EQ((~bb).popcount(), 0);
    EXPECT_EQ(bb.lsb(), 0);
    EXPECT_EQ(bb.msb(), 80);

    int popped = 0;
    while (bb.any()) {
        const Square sq = bb.pop_lsb();
        EXPECT_EQ(sq, popped);
        ++popped;
    }
    EXPECT_EQ(popped, 81);
}

TEST(BoardTest, SfenRoundTripAndValidation) {
    Position pos;
    EXPECT_EQ(pos.to_sfen(), Position::kStartposSfen);
    EXPECT_EQ(pos.side_to_move(), Color::Black);
    EXPECT_EQ(pos.ply(), 1);
    EXPECT_EQ(pos.hash(), pos.compute_hash());

    constexpr const char* kComplexSfen =
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 42";
    ASSERT_TRUE(pos.set_sfen(kComplexSfen));
    EXPECT_EQ(pos.to_sfen(), kComplexSfen);
    EXPECT_EQ(pos.side_to_move(), Color::White);
    EXPECT_EQ(pos.ply(), 42);
    EXPECT_EQ(pos.hand_count(Color::Black, HandPiece::Rook), 1);
    EXPECT_EQ(pos.hand_count(Color::Black, HandPiece::Gold), 1);
    EXPECT_EQ(pos.hand_count(Color::White, HandPiece::Pawn), 5);
    EXPECT_EQ(pos.hash(), pos.compute_hash());

    // Invalid SFEN should fail and preserve existing position.
    EXPECT_FALSE(pos.set_sfen("invalid sfen"));
    EXPECT_FALSE(pos.set_sfen("9/9/9/9/9/9/9/9 b - 1")); // only 8 ranks
    EXPECT_FALSE(pos.set_sfen("9/9/9/9/9/9/9/9/9 x - 1")); // bad side
    EXPECT_EQ(pos.to_sfen(), kComplexSfen);
}

TEST(BoardTest, UsiMoveRoundTrip) {
    const std::vector<std::string> valid_moves = {"7g7f", "P*5e", "8h2b+", "1a9i", "R*1i"};
    for (const auto& usi : valid_moves) {
        const auto m = Move::from_usi(usi);
        ASSERT_TRUE(m.has_value()) << "Failed to parse: " << usi;
        EXPECT_EQ(m->to_usi(), usi);
    }

    EXPECT_FALSE(Move::from_usi("").has_value());
    EXPECT_FALSE(Move::from_usi("7g7g").has_value());
    EXPECT_FALSE(Move::from_usi("K*5e").has_value());
    EXPECT_FALSE(Move::from_usi("P*5e+").has_value());
    EXPECT_FALSE(Move::from_usi("0a1a").has_value());
    EXPECT_FALSE(Move::from_usi("7g7j").has_value());
}

TEST(BoardTest, NifuRule) {
    Position pos;
    // Black has unpromoted pawn on file 5 (5g), promoted pawn (+P) on file 4 (4c), and a pawn in hand.
    ASSERT_TRUE(pos.set_sfen("4k4/9/5+P3/9/9/9/4P4/9/4K4 b P 1"));

    // File 5 already has an unpromoted Black pawn -> Nifu (illegal).
    EXPECT_FALSE(has_usi_move(pos, "P*5e"));
    EXPECT_FALSE(has_usi_move(pos, "P*5b"));

    // File 4 has a promoted Black pawn (+P) -> NOT Nifu (legal).
    EXPECT_TRUE(has_usi_move(pos, "P*4e"));

    // Empty file 3 -> legal.
    EXPECT_TRUE(has_usi_move(pos, "P*3e"));
}

TEST(BoardTest, DeadEndForcedPromotionAndDrops) {
    Position pos;
    // Black: Pawn on 1b, Lance on 2b, Knight on 3c, King on 5i; hand: P, L, N.
    // White: King on 9a.
    ASSERT_TRUE(pos.set_sfen("k8/7LP/6N2/9/9/9/9/9/4K4 b PLN 1"));

    // Forced promotion on move:
    EXPECT_TRUE(has_usi_move(pos, "1b1a+"));
    EXPECT_FALSE(has_usi_move(pos, "1b1a"));

    EXPECT_TRUE(has_usi_move(pos, "2b2a+"));
    EXPECT_FALSE(has_usi_move(pos, "2b2a"));

    EXPECT_TRUE(has_usi_move(pos, "3c4a+"));
    EXPECT_FALSE(has_usi_move(pos, "3c4a"));
    EXPECT_TRUE(has_usi_move(pos, "3c2a+"));
    EXPECT_FALSE(has_usi_move(pos, "3c2a"));

    // Dead-end drops for Black:
    EXPECT_FALSE(has_usi_move(pos, "P*5a"));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    EXPECT_FALSE(has_usi_move(pos, "L*5a"));
    EXPECT_TRUE(has_usi_move(pos, "L*5b"));

    EXPECT_FALSE(has_usi_move(pos, "N*5a"));
    EXPECT_FALSE(has_usi_move(pos, "N*5b"));
    EXPECT_TRUE(has_usi_move(pos, "N*5c"));

    // Dead-end drops for White:
    ASSERT_TRUE(pos.set_sfen("k8/9/9/9/9/9/9/9/4K4 w pln 1"));
    EXPECT_FALSE(has_usi_move(pos, "P*3i"));
    EXPECT_TRUE(has_usi_move(pos, "P*3h"));
    EXPECT_FALSE(has_usi_move(pos, "L*3i"));
    EXPECT_TRUE(has_usi_move(pos, "L*3h"));
    EXPECT_FALSE(has_usi_move(pos, "N*3i"));
    EXPECT_FALSE(has_usi_move(pos, "N*3h"));
    EXPECT_TRUE(has_usi_move(pos, "N*3g"));
}

TEST(BoardTest, PinAndDoubleCheckHandling) {
    Position pos;
    // Black king on 5i, Black gold on 5h pinned by White rook on 5a. White king on 9a.
    ASSERT_TRUE(pos.set_sfen("k3r4/9/9/9/9/9/9/4G4/4K4 b - 1"));

    // Pinned gold on 5h can move along file 5 (5h5g), cannot move off-file (5h4h, 5h6h, 5h4g, 5h6g).
    EXPECT_TRUE(has_usi_move(pos, "5h5g"));
    EXPECT_FALSE(has_usi_move(pos, "5h4h"));
    EXPECT_FALSE(has_usi_move(pos, "5h6h"));
    EXPECT_FALSE(has_usi_move(pos, "5h4g"));
    EXPECT_FALSE(has_usi_move(pos, "5h6g"));

    // Double check: Black king on 5e checked by White rook on 5a AND White bishop on 1a.
    // Black has a gold on 3d (off the 1a-5e diagonal) and a gold in hand, neither can resolve double check.
    ASSERT_TRUE(pos.set_sfen("k3r3b/9/9/6G2/4K4/9/9/9/9 b G 1"));
    const auto moves = generate_legal_moves(pos);
    ASSERT_FALSE(moves.empty());
    const Square b_king = make_square(5, 5);
    for (Move m : moves) {
        EXPECT_FALSE(m.is_drop()) << "Drops are illegal in double check: " << m.to_usi();
        EXPECT_EQ(m.from(), b_king) << "Only king moves are legal in double check: " << m.to_usi();
    }
    // King cannot step backward along rook ray (5e5f) or bishop ray (5e6f).
    EXPECT_FALSE(has_usi_move(pos, "5e5f"));
    EXPECT_FALSE(has_usi_move(pos, "5e6f"));
    // King can step to 4e, 6e, 6d, 4f.
    EXPECT_TRUE(has_usi_move(pos, "5e4e"));
    EXPECT_TRUE(has_usi_move(pos, "5e6e"));
}

TEST(BoardTest, UchifuzumeEdgeCases) {
    Position pos;

    // 1. True Uchifuzume (illegal):
    // White king on 5a, White lances on 6a/4a block escape without attacking 5b.
    // Black gold on 5c defends 5b, 4b, 6b. Dropping P*5b leaves White king with zero evasions.
    ASSERT_TRUE(pos.set_sfen("3lkl3/9/4G4/9/9/9/9/9/4K4 b P 1"));
    EXPECT_TRUE(is_uchifuzume(pos, make_square(5, 2)));
    EXPECT_FALSE(has_usi_move(pos, "P*5b"));

    // 2. Pawn drop check with king escape (legal):
    // Remove White lance on 4a -> White king can escape to 4a.
    ASSERT_TRUE(pos.set_sfen("3lk4/9/4G4/9/9/9/9/9/4K4 b P 1"));
    EXPECT_FALSE(is_uchifuzume(pos, make_square(5, 2)));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 3. Pawn drop check where king can capture dropped pawn (undefended 5b) -> legal:
    ASSERT_TRUE(pos.set_sfen("3lkl3/9/9/9/9/9/9/9/4K4 b P 1"));
    EXPECT_FALSE(is_uchifuzume(pos, make_square(5, 2)));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 4. Pawn drop check where opponent's non-king piece can legally capture (legal):
    // White rook on 9b can capture the dropped pawn on 5b.
    ASSERT_TRUE(pos.set_sfen("3lkl3/r8/4G4/9/9/9/9/9/4K4 b P 1"));
    EXPECT_FALSE(is_uchifuzume(pos, make_square(5, 2)));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 5. Pawn drop check where capturing piece is pinned (illegal!):
    // White king on 5a, White pawn on 6a, White gold on 4a (attacks 5b, pinned by Black rook on 1a),
    // Black gold on 5c defends 4b, 5b, 6b.
    ASSERT_TRUE(pos.set_sfen("3pkg2R/9/4G4/9/9/9/9/9/4K4 b P 1"));
    EXPECT_TRUE(is_uchifuzume(pos, make_square(5, 2)));
    EXPECT_FALSE(has_usi_move(pos, "P*5b"));

    // 6. Pawn push mate (突き歩詰め) IS legal!
    // Same mating net, but Black pawn is on 5c and Black golds on 4c/6c defend 5b, 4b, 6b.
    ASSERT_TRUE(pos.set_sfen("3lkl3/9/3GPG3/9/9/9/9/9/4K4 b - 1"));
    EXPECT_TRUE(has_usi_move(pos, "5c5b"));
    EXPECT_TRUE(has_usi_move(pos, "5c5b+"));
}

TEST(BoardTest, DoUndoMoveHashAndSfenConsistency) {
    Position pos;
    constexpr const char* kStart =
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
    ASSERT_TRUE(pos.set_sfen(kStart));

    const uint64_t orig_hash = pos.hash();
    const std::string orig_sfen = pos.to_sfen();

    const auto moves = generate_legal_moves(pos);
    ASSERT_EQ(moves.size(), 207u);

    UndoState undo{};
    for (Move m : moves) {
        pos.do_move(m, undo);
        EXPECT_EQ(pos.hash(), pos.compute_hash()) << "Hash mismatch after move " << m.to_usi();

        pos.undo_move(m, undo);
        EXPECT_EQ(pos.hash(), orig_hash) << "Hash not restored after undo " << m.to_usi();
        EXPECT_EQ(pos.to_sfen(), orig_sfen) << "SFEN not restored after undo " << m.to_usi();
    }
}

TEST(BoardTest, RepetitionSennichiteDraw) {
    Position pos;
    // Simple position where Black and White kings shuffle back and forth without checks.
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1"));
    EXPECT_EQ(pos.repetition_count(), 1);
    EXPECT_EQ(pos.repetition_status(), RepetitionStatus::None);

    const std::vector<std::string> cycle = {"5i4i", "5a4a", "4i5i", "4a5a"};
    UndoState undo{};

    for (int rep = 2; rep <= 4; ++rep) {
        for (const auto& usi : cycle) {
            const auto m = pos.parse_usi_move(usi);
            ASSERT_TRUE(m.has_value()) << "Illegal move: " << usi;
            pos.do_move(*m, undo);
        }
        EXPECT_EQ(pos.repetition_count(), rep);
        if (rep < 4) {
            EXPECT_EQ(pos.repetition_status(), RepetitionStatus::None);
        } else {
            EXPECT_EQ(pos.repetition_status(), RepetitionStatus::Draw);
        }
    }
}

TEST(BoardTest, PerpetualCheckRepetition) {
    Position pos;
    // White king on 5a, Black rook on 4c, Black to move:
    // 1. 4c5c (check!) 2. 5a4a 3. 5c4c (check!) 4. 4a5a -> back to initial position (Black to move).
    ASSERT_TRUE(pos.set_sfen("4k4/9/5R3/9/9/9/9/9/4K4 b - 1"));

    const std::vector<std::string> cycle = {"4c5c", "5a4a", "5c4c", "4a5a"};
    UndoState undo{};

    for (int rep = 2; rep <= 4; ++rep) {
        for (const auto& usi : cycle) {
            const auto m = pos.parse_usi_move(usi);
            ASSERT_TRUE(m.has_value()) << "Illegal move: " << usi;
            pos.do_move(*m, undo);
        }
        EXPECT_EQ(pos.repetition_count(), rep);
        if (rep < 4) {
            EXPECT_EQ(pos.repetition_status(), RepetitionStatus::None);
        } else {
            // Black (side to move) gave perpetual check on every move -> Loss for Black.
            EXPECT_EQ(pos.repetition_status(), RepetitionStatus::Loss);
        }
    }

    // One more check by Black -> now White to move sees 4th occurrence of the post-4c5c position,
    // where opponent (Black) perpetually checked -> Win for White!
    const auto extra = pos.parse_usi_move("4c5c");
    ASSERT_TRUE(extra.has_value());
    pos.do_move(*extra, undo);
    EXPECT_EQ(pos.repetition_count(), 4);
    EXPECT_EQ(pos.repetition_status(), RepetitionStatus::Win);
}

} // namespace
