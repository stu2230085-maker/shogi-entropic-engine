#include <gtest/gtest.h>

#include "board/movegen.hpp"
#include "board/position.hpp"

namespace {

using namespace shogi;

TEST(PerftTest, StartposDepth1To4) {
    Position pos;
    const std::string initial_sfen = pos.to_sfen();
    const uint64_t initial_hash = pos.hash();

    EXPECT_EQ(perft(pos, 1), 30ULL);
    EXPECT_EQ(perft(pos, 2), 900ULL);
    EXPECT_EQ(perft(pos, 3), 25470ULL);
    EXPECT_EQ(perft(pos, 4), 719731ULL);

    EXPECT_EQ(pos.to_sfen(), initial_sfen);
    EXPECT_EQ(pos.hash(), initial_hash);
}

TEST(PerftTest, MatsuriPositionDepth1) {
    Position pos;
    constexpr const char* kMatsuriSfen =
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
    ASSERT_TRUE(pos.set_sfen(kMatsuriSfen));
    EXPECT_EQ(pos.to_sfen(), kMatsuriSfen);
    // Exact full legal move count (including unpromoted bishop moves): 40 board moves + 167 drops = 207.
    EXPECT_EQ(perft(pos, 1), 207ULL);
}

TEST(PerftTest, MaxLegalMovesPosition593) {
    Position pos;
    // Famous Shogi position with the maximum possible 593 legal moves.
    constexpr const char* kMaxMovesSfen =
        "R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1";
    ASSERT_TRUE(pos.set_sfen(kMaxMovesSfen));
    EXPECT_EQ(perft(pos, 1), 593ULL);
}

} // namespace
