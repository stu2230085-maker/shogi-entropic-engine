#include "board/zobrist.hpp"

namespace shogi {

namespace {

// Deterministic SplitMix64 PRNG for reproducible Zobrist keys across platforms.
uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

ZobristTable build_zobrist_table() noexcept {
    ZobristTable table{};
    uint64_t seed = 0x5A061E27F0B4C8D3ULL;

    for (std::size_t c = 0; c < kColorCount; ++c) {
        for (std::size_t pt = 1; pt < kPieceTypeCount; ++pt) {
            for (std::size_t sq = 0; sq < static_cast<std::size_t>(kNumSquares); ++sq) {
                table.piece[c][pt][sq] = splitmix64(seed);
            }
        }
        for (std::size_t hp = 0; hp < kHandPieceCount; ++hp) {
            table.hand[c][hp][0] = 0ULL;
            for (std::size_t cnt = 1; cnt < kMaxHandCount; ++cnt) {
                table.hand[c][hp][cnt] = splitmix64(seed);
            }
        }
    }
    table.side_white = splitmix64(seed);
    return table;
}

} // namespace

const ZobristTable& zobrist() noexcept {
    static const ZobristTable kTable = build_zobrist_table();
    return kTable;
}

} // namespace shogi
