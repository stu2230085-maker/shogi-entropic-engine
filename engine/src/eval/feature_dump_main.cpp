#include <cstdint>
#include <iostream>
#include <string>

#include "board/movegen.hpp"
#include "board/position.hpp"
#include "eval/feature_encoder.hpp"
#include "eval/policy_index.hpp"

namespace {

template <typename T>
void write_pod(std::ostream& os, const T& val) {
    os.write(reinterpret_cast<const char*>(&val), static_cast<std::streamsize>(sizeof(T)));
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    shogi::Position pos;
    shogi::EvalInput eval_in{};
    shogi::MoveList moves;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        const bool parsed = pos.set_sfen(line);
        const uint8_t ok = parsed ? 1u : 0u;
        write_pod(std::cout, ok);

        if (!parsed) {
            continue;
        }

        shogi::encode_position(pos, eval_in);
        std::cout.write(
            reinterpret_cast<const char*>(eval_in.node_feat.data()),
            static_cast<std::streamsize>(eval_in.node_feat.size() * sizeof(float)));
        std::cout.write(
            reinterpret_cast<const char*>(eval_in.edge_feat.data()),
            static_cast<std::streamsize>(eval_in.edge_feat.size() * sizeof(uint8_t)));
        std::cout.write(
            reinterpret_cast<const char*>(eval_in.king_idx.data()),
            static_cast<std::streamsize>(eval_in.king_idx.size() * sizeof(int64_t)));

        shogi::generate_legal_moves(pos, moves);
        const auto num_moves = static_cast<uint32_t>(moves.size());
        write_pod(std::cout, num_moves);

        for (shogi::Move m : moves) {
            const auto pid = static_cast<int32_t>(shogi::move_to_policy_id(m, pos.side_to_move()));
            const std::string usi = m.to_usi();
            const auto usi_len = static_cast<uint8_t>(usi.size());
            write_pod(std::cout, pid);
            write_pod(std::cout, usi_len);
            std::cout.write(usi.data(), static_cast<std::streamsize>(usi.size()));
        }
    }

    std::cout.flush();
    return 0;
}
