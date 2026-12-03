#pragma once

#include <cstddef>

namespace shogi {

inline constexpr const char* kEngineName = "shogi-entropic-engine";
inline constexpr const char* kEngineVersion = "0.1.0-dev";

// Architecture & math specification constants (see docs/math_spec.md & docs/architecture.md)
inline constexpr std::size_t kBoardSquares = 81;
inline constexpr std::size_t kHandTokens = 14;
inline constexpr std::size_t kNumTokens = kBoardSquares + kHandTokens; // 95
inline constexpr std::size_t kNodeFeatDim = 64;
inline constexpr std::size_t kEdgeFeatDim = 12;
inline constexpr std::size_t kPolicySize = 2187;
inline constexpr std::size_t kValueDistBins = 64;

inline constexpr double kDefaultRiskSlopeC = 1.5; // Must satisfy 0 <= c < 2
inline constexpr double kMaxRiskSlopeC = 2.0;

} // namespace shogi
