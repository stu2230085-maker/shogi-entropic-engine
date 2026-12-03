#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "board/position.hpp"
#include "board/types.hpp"
#include "eval/evaluator.hpp"
#include "math/variational_mcts.hpp"
#include "version.hpp"

namespace shogi {

struct SearchOptions {
    double risk_slope_c = kDefaultRiskSlopeC;      // 0 <= c < 2 (default 1.5)
    std::size_t threads = 4;                       // Number of MCTS worker threads
    std::size_t batch_size = 16;                   // Maximum inference batch size
    double tau0 = math::kDefaultTau0;              // Initial exploration temperature (default 0.25)
    double n0 = math::kDefaultN0;                  // Cooling denominator (default 16.0)
    double fpu_reduction = math::kDefaultCFpu;     // FPU reduction coefficient (default 0.25)
    uint64_t batch_timeout_us = 250;               // Flush timeout when batch is partially full
};

struct SearchLimits {
    std::optional<uint64_t> nodes;
    std::optional<uint64_t> movetime_ms;
    uint64_t btime_ms = 0;
    uint64_t wtime_ms = 0;
    uint64_t byoyomi_ms = 0;
    uint64_t binc_ms = 0;
    uint64_t winc_ms = 0;
    bool infinite = false;
};

struct SearchInfo {
    int depth = 1;
    uint64_t nodes = 0;
    uint64_t time_ms = 0;
    uint64_t nps = 0;
    int score_cp = 0;
    double free_energy = 0.0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move best_move = Move::none();
    double free_energy = 0.0;
    int score_cp = 0;
    uint64_t nodes = 0;
    uint64_t time_ms = 0;
    uint64_t nps = 0;
    std::vector<Move> pv;
};

// Converts variational free energy V_tau in (-1, 1) (or terminal +-1.0) to centipawns.
[[nodiscard]] int free_energy_to_cp(double v) noexcept;

// Computes search time budget in milliseconds from USI time controls (empty if nodes/infinite only).
[[nodiscard]] std::optional<uint64_t> compute_time_budget_ms(
    const SearchLimits& limits,
    Color side_to_move) noexcept;

class SearchEngine {
public:
    explicit SearchEngine(IEvaluator& evaluator, SearchOptions options = {});

    void set_options(const SearchOptions& options);
    void set_evaluator(IEvaluator& evaluator) noexcept { evaluator_ = &evaluator; }
    const SearchOptions& options() const noexcept { return options_; }

    // Runs parallel batched MCTS on root_pos until limits are reached or stop() is called.
    // Thread-safety: do not call search() concurrently on the same SearchEngine instance.
    SearchResult search(
        const Position& root_pos,
        const SearchLimits& limits,
        std::atomic<bool>* external_stop = nullptr,
        const std::function<void(const SearchInfo&)>& info_callback = nullptr);

    void stop() noexcept;

private:
    IEvaluator* evaluator_;
    SearchOptions options_;
    std::atomic<bool> internal_stop_{false};
};

} // namespace shogi
