#include <gtest/gtest.h>
#include "version.hpp"

namespace {

TEST(SmokeTest, SpecConstantsMatchDocumentation) {
    EXPECT_EQ(shogi::kBoardSquares, 81u);
    EXPECT_EQ(shogi::kHandTokens, 14u);
    EXPECT_EQ(shogi::kNumTokens, 95u);
    EXPECT_EQ(shogi::kNodeFeatDim, 64u);
    EXPECT_EQ(shogi::kEdgeFeatDim, 12u);
    EXPECT_EQ(shogi::kPolicySize, 2187u);
    EXPECT_EQ(shogi::kValueDistBins, 64u);
    EXPECT_GE(shogi::kDefaultRiskSlopeC, 0.0);
    EXPECT_LT(shogi::kDefaultRiskSlopeC, shogi::kMaxRiskSlopeC);
}

} // namespace
