#include "search/mcts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "board/movegen.hpp"
#include "eval/feature_encoder.hpp"
#include "eval/policy_index.hpp"
#include "math/entropic_risk.hpp"
#include "math/value_distribution.hpp"

namespace shogi {

int free_energy_to_cp(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0;
    }
    if (v >= 0.9999) {
        return 30000;
    }
    if (v <= -0.9999) {
        return -30000;
    }
    const double clamped = std::clamp(v, -0.9999, 0.9999);
    return static_cast<int>(std::llround(600.0 * std::atanh(clamped)));
}

std::optional<uint64_t> compute_time_budget_ms(
    const SearchLimits& limits,
    Color side_to_move) noexcept {
    if (limits.movetime_ms.has_value()) {
        return *limits.movetime_ms;
    }
    if (limits.infinite) {
        return std::nullopt;
    }
    const uint64_t rem = (side_to_move == Color::Black) ? limits.btime_ms : limits.wtime_ms;
    const uint64_t inc = (side_to_move == Color::Black) ? limits.binc_ms : limits.winc_ms;
    if (rem > 0 || limits.byoyomi_ms > 0 || inc > 0) {
        uint64_t budget = rem / 30 + (inc * 80) / 100;
        if (limits.byoyomi_ms > 0) {
            budget += (limits.byoyomi_ms * 85) / 100;
        }
        if (budget < 10) {
            budget = std::max<uint64_t>(1, std::min<uint64_t>(10, rem + limits.byoyomi_ms));
        }
        return budget;
    }
    if (limits.nodes.has_value()) {
        return std::nullopt;
    }
    // Fallback default if bare `go` is issued with no limits.
    return uint64_t{1000};
}

namespace {

enum class NodeState : uint8_t {
    Unexpanded = 0,
    Evaluating = 1,
    Expanded = 2,
    Terminal = 3,
};

struct SearchNode {
    std::mutex mtx;
    std::atomic<NodeState> state{NodeState::Unexpanded};

    std::vector<Move> moves;
    std::vector<double> priors;
    std::vector<double> q_values;
    std::vector<double> optimal_policy;
    std::vector<uint32_t> visit_counts;
    std::vector<uint32_t> virtual_losses;
    std::vector<std::unique_ptr<SearchNode>> children;

    uint32_t total_visits = 0;
    double leaf_value = 0.0;
    double free_energy = 0.0;
};

struct PathStep {
    SearchNode* node = nullptr;
    std::size_t action_idx = 0;
};

struct EvalRequest {
    EvalInput input{};
    EvalOutput output{};
    bool done = false;
    bool aborted = false;
};

// Computes normalized prior probabilities over legal moves from policy_logits using Log-Sum-Exp.
std::vector<double> compute_legal_priors(
    const MoveList& legal_moves,
    const std::array<float, kPolicySize>& policy_logits,
    Color side_to_move) {
    const std::size_t n = legal_moves.size();
    std::vector<double> priors(n, 0.0);
    if (n == 0) {
        return priors;
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    bool any_finite = false;
    for (std::size_t i = 0; i < n; ++i) {
        const int pid = move_to_policy_id(legal_moves[i], side_to_move);
        double logit = 0.0;
        if (pid >= 0 && static_cast<std::size_t>(pid) < kPolicySize) {
            const float raw = policy_logits[static_cast<std::size_t>(pid)];
            if (std::isfinite(raw)) {
                logit = static_cast<double>(raw);
                any_finite = true;
            }
        }
        priors[i] = logit;
        if (logit > max_logit) {
            max_logit = logit;
        }
    }

    if (!any_finite) {
        std::fill(priors.begin(), priors.end(), 1.0 / static_cast<double>(n));
        return priors;
    }

    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = std::exp(priors[i] - max_logit);
        priors[i] = e;
        sum_exp += e;
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        std::fill(priors.begin(), priors.end(), 1.0 / static_cast<double>(n));
        return priors;
    }

    const double inv_sum = 1.0 / sum_exp;
    for (std::size_t i = 0; i < n; ++i) {
        // Keep a tiny floor to guarantee positive prior support in variational backup
        priors[i] = std::max(priors[i] * inv_sum, 1e-12);
    }
    double norm_sum = 0.0;
    for (double p : priors) {
        norm_sum += p;
    }
    const double inv_norm = 1.0 / norm_sum;
    for (double& p : priors) {
        p *= inv_norm;
    }
    return priors;
}

double evaluate_distribution_value(
    const std::array<float, kValueDistBins>& probs,
    double risk_slope_c) {
    math::ValueDistribution dist;
    double sum = 0.0;
    bool valid = true;
    for (std::size_t k = 0; k < kValueDistBins; ++k) {
        const float p = probs[k];
        if (!std::isfinite(p) || p < 0.0f) {
            valid = false;
            break;
        }
        dist[k] = p;
        sum += static_cast<double>(p);
    }
    if (!valid || !(sum > 0.0)) {
        dist = math::ValueDistribution::uniform();
    }
    return math::entropic_risk(dist, risk_slope_c);
}

void initialize_expanded_node(
    SearchNode& node,
    const MoveList& legal_moves,
    const EvalOutput& eval_out,
    Color side_to_move,
    const SearchOptions& options) {
    const std::size_t m = legal_moves.size();
    node.moves.assign(legal_moves.begin(), legal_moves.end());
    node.priors = compute_legal_priors(legal_moves, eval_out.policy_logits, side_to_move);
    node.leaf_value = evaluate_distribution_value(eval_out.value_dist, options.risk_slope_c);
    node.q_values.assign(m, node.leaf_value);
    node.visit_counts.assign(m, 0u);
    node.virtual_losses.assign(m, 0u);
    node.children.resize(m);
    node.optimal_policy.assign(m, 0.0);

    const double tau = math::exploration_temperature(0.0, options.tau0, options.n0);
    node.free_energy = math::compute_variational_backup(
        node.priors.data(),
        node.q_values.data(),
        m,
        tau,
        node.optimal_policy.data());
    node.total_visits = 1;
}

void rollback_virtual_losses(const std::vector<PathStep>& path) {
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        std::lock_guard<std::mutex> lk(it->node->mtx);
        if (it->node->virtual_losses[it->action_idx] > 0u) {
            it->node->virtual_losses[it->action_idx] -= 1u;
        }
    }
}

void backup_path(
    const std::vector<PathStep>& path,
    double leaf_val,
    const SearchOptions& options) {
    double child_fe = leaf_val;
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
        SearchNode* parent = path[static_cast<std::size_t>(i)].node;
        const std::size_t action_idx = path[static_cast<std::size_t>(i)].action_idx;

        std::lock_guard<std::mutex> lk(parent->mtx);
        if (parent->virtual_losses[action_idx] > 0u) {
            parent->virtual_losses[action_idx] -= 1u;
        }
        parent->visit_counts[action_idx] += 1u;
        parent->total_visits += 1u;
        parent->q_values[action_idx] = -child_fe;

        const double q_fpu = math::compute_fpu(
            parent->leaf_value,
            parent->priors,
            parent->visit_counts,
            options.fpu_reduction);
        for (std::size_t a = 0; a < parent->visit_counts.size(); ++a) {
            if (parent->visit_counts[a] == 0u) {
                parent->q_values[a] = q_fpu;
            }
        }

        const double tau = math::exploration_temperature(
            static_cast<double>(parent->total_visits),
            options.tau0,
            options.n0);
        parent->free_energy = math::compute_variational_backup(
            parent->priors.data(),
            parent->q_values.data(),
            parent->moves.size(),
            tau,
            parent->optimal_policy.data());
        child_fe = parent->free_energy;
    }
}

std::size_t pick_best_action_index(const SearchNode& root) {
    std::size_t best_idx = 0;
    uint32_t best_visits = 0;
    double best_pi = -1.0;
    double best_q = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < root.moves.size(); ++i) {
        const uint32_t v = root.visit_counts[i];
        const double pi = root.optimal_policy[i];
        const double q = root.q_values[i];
        if (v > best_visits ||
            (v == best_visits && (pi > best_pi || (pi == best_pi && q > best_q)))) {
            best_visits = v;
            best_pi = pi;
            best_q = q;
            best_idx = i;
        }
    }
    return best_idx;
}

std::vector<Move> extract_pv(SearchNode* root, int max_depth = 32) {
    std::vector<Move> pv;
    SearchNode* curr = root;
    for (int d = 0; d < max_depth && curr != nullptr; ++d) {
        std::lock_guard<std::mutex> lk(curr->mtx);
        if (curr->state.load(std::memory_order_acquire) != NodeState::Expanded ||
            curr->moves.empty()) {
            break;
        }
        const std::size_t idx = pick_best_action_index(*curr);
        pv.push_back(curr->moves[idx]);
        if (curr->visit_counts[idx] == 0u) {
            break;
        }
        curr = curr->children[idx].get();
    }
    return pv;
}

struct SharedSearchState {
    std::mutex queue_mtx;
    std::condition_variable queue_cv;
    std::condition_variable eval_done_cv;
    std::deque<EvalRequest*> pending;

    std::size_t active_workers = 0;
    std::size_t collision_waiters = 0;
    bool stop_flag = false;
    bool search_finished = false;

    std::atomic<uint64_t> nodes_completed{0};
};

} // namespace

SearchEngine::SearchEngine(IEvaluator& evaluator, SearchOptions options)
    : evaluator_(&evaluator), options_(options) {
    math::validate_risk_slope(options_.risk_slope_c);
    if (options_.threads == 0) {
        options_.threads = 1;
    }
    if (options_.batch_size == 0) {
        options_.batch_size = 1;
    }
}

void SearchEngine::set_options(const SearchOptions& options) {
    math::validate_risk_slope(options.risk_slope_c);
    options_ = options;
    if (options_.threads == 0) {
        options_.threads = 1;
    }
    if (options_.batch_size == 0) {
        options_.batch_size = 1;
    }
}

void SearchEngine::stop() noexcept {
    internal_stop_.store(true, std::memory_order_release);
}

SearchResult SearchEngine::search(
    const Position& root_pos,
    const SearchLimits& limits,
    std::atomic<bool>* external_stop,
    const std::function<void(const SearchInfo&)>& info_callback) {
    internal_stop_.store(false, std::memory_order_release);
    const auto start_time = std::chrono::steady_clock::now();

    const std::optional<uint64_t> budget_ms =
        compute_time_budget_ms(limits, root_pos.side_to_move());
    const auto deadline = budget_ms.has_value()
        ? std::optional<std::chrono::steady_clock::time_point>(
              start_time + std::chrono::milliseconds(*budget_ms))
        : std::nullopt;

    const auto should_stop_base = [&]() -> bool {
        if (internal_stop_.load(std::memory_order_acquire)) {
            return true;
        }
        if (external_stop != nullptr && external_stop->load(std::memory_order_acquire)) {
            return true;
        }
        if (deadline.has_value() && std::chrono::steady_clock::now() >= *deadline) {
            return true;
        }
        return false;
    };

    // Check legal moves at root first
    MoveList root_legal;
    generate_legal_moves(root_pos, root_legal);
    if (root_legal.empty()) {
        SearchResult res;
        res.best_move = Move::none();
        res.free_energy = -1.0;
        res.score_cp = free_energy_to_cp(res.free_energy);
        res.nodes = 0;
        res.time_ms = 0;
        res.nps = 0;
        if (info_callback) {
            SearchInfo info;
            info.depth = 0;
            info.nodes = 0;
            info.time_ms = 0;
            info.nps = 0;
            info.score_cp = res.score_cp;
            info.free_energy = res.free_energy;
            info_callback(info);
        }
        return res;
    }

    // Synchronously evaluate and expand root node
    auto root = std::make_unique<SearchNode>();
    {
        std::vector<EvalInput> root_in(1);
        encode_position(root_pos, root_in[0]);
        std::vector<EvalOutput> root_out;
        evaluator_->evaluate_batch(root_in, root_out);
        if (root_out.empty()) {
            throw std::runtime_error("IEvaluator::evaluate_batch returned empty output for root");
        }
        initialize_expanded_node(
            *root, root_legal, root_out[0], root_pos.side_to_move(), options_);
        root->state.store(NodeState::Expanded, std::memory_order_release);
    }

    SharedSearchState shared;
    shared.nodes_completed.store(1, std::memory_order_relaxed);
    const std::size_t num_workers = std::max<std::size_t>(1, options_.threads);
    shared.active_workers = num_workers;

    const auto check_node_or_stop = [&]() -> bool {
        if (should_stop_base()) {
            return true;
        }
        if (limits.nodes.has_value() &&
            shared.nodes_completed.load(std::memory_order_relaxed) >= *limits.nodes) {
            return true;
        }
        return false;
    };

    // Dedicated batch evaluator thread (avoids deadlock under any tree size or collision pattern)
    std::thread eval_thread([&]() {
        std::vector<EvalRequest*> batch_reqs;
        std::vector<EvalInput> batch_inputs;
        std::vector<EvalOutput> batch_outputs;
        const auto timeout = std::chrono::microseconds(
            std::max<uint64_t>(50, options_.batch_timeout_us));

        while (true) {
            batch_reqs.clear();
            {
                std::unique_lock<std::mutex> qlk(shared.queue_mtx);
                const auto ready_to_flush = [&]() -> bool {
                    if (shared.search_finished && shared.pending.empty()) {
                        return true;
                    }
                    if (shared.pending.size() >= options_.batch_size) {
                        return true;
                    }
                    if (!shared.pending.empty() &&
                        (shared.stop_flag || shared.search_finished ||
                         shared.pending.size() + shared.collision_waiters >=
                             shared.active_workers)) {
                        return true;
                    }
                    return false;
                };

                if (!ready_to_flush()) {
                    shared.queue_cv.wait_for(qlk, timeout, ready_to_flush);
                }

                if (shared.search_finished && shared.pending.empty()) {
                    break;
                }
                if (shared.pending.empty()) {
                    continue;
                }

                const std::size_t take = std::min(shared.pending.size(), options_.batch_size);
                batch_reqs.reserve(take);
                for (std::size_t i = 0; i < take; ++i) {
                    batch_reqs.push_back(shared.pending.front());
                    shared.pending.pop_front();
                }
            }

            batch_inputs.resize(batch_reqs.size());
            for (std::size_t i = 0; i < batch_reqs.size(); ++i) {
                batch_inputs[i] = batch_reqs[i]->input;
            }
            batch_outputs.clear();
            evaluator_->evaluate_batch(batch_inputs, batch_outputs);

            {
                std::lock_guard<std::mutex> qlk(shared.queue_mtx);
                for (std::size_t i = 0; i < batch_reqs.size(); ++i) {
                    if (i < batch_outputs.size()) {
                        batch_reqs[i]->output = batch_outputs[i];
                        batch_reqs[i]->done = true;
                    } else {
                        batch_reqs[i]->aborted = true;
                    }
                }
                shared.eval_done_cv.notify_all();
            }
        }
    });

    // Optional periodic timer/stop monitor thread to ensure stop_flag and progress info update promptly
    std::atomic<bool> monitor_exit{false};
    std::thread monitor_thread([&]() {
        uint64_t last_info_nodes = 0;
        auto last_info_time = start_time;
        while (!monitor_exit.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (check_node_or_stop()) {
                std::lock_guard<std::mutex> qlk(shared.queue_mtx);
                shared.stop_flag = true;
                shared.queue_cv.notify_all();
                shared.eval_done_cv.notify_all();
                break;
            }
            if (info_callback) {
                const auto now = std::chrono::steady_clock::now();
                const uint64_t n = shared.nodes_completed.load(std::memory_order_relaxed);
                if (now - last_info_time >= std::chrono::milliseconds(150) && n > last_info_nodes) {
                    const uint64_t elapsed_ms = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count());
                    SearchInfo info;
                    info.nodes = n;
                    info.time_ms = elapsed_ms;
                    info.nps = (elapsed_ms > 0) ? (n * 1000ULL / elapsed_ms) : n;
                    {
                        std::lock_guard<std::mutex> rlk(root->mtx);
                        info.free_energy = root->free_energy;
                    }
                    info.score_cp = free_energy_to_cp(info.free_energy);
                    info.pv = extract_pv(root.get());
                    info.depth = std::max(1, static_cast<int>(info.pv.size()));
                    info_callback(info);
                    last_info_nodes = n;
                    last_info_time = now;
                }
            }
        }
    });

    // Launch MCTS worker threads
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    for (std::size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&]() {
            std::vector<PathStep> path;
            path.reserve(64);
            std::vector<UndoState> undo_stack;
            undo_stack.reserve(64);

            while (true) {
                if (check_node_or_stop()) {
                    std::lock_guard<std::mutex> qlk(shared.queue_mtx);
                    shared.stop_flag = true;
                    shared.queue_cv.notify_all();
                    shared.eval_done_cv.notify_all();
                    break;
                }

                Position pos(root_pos);
                SearchNode* curr = root.get();
                path.clear();
                undo_stack.clear();

                while (true) {
                    std::unique_lock<std::mutex> nlk(curr->mtx);
                    const NodeState st = curr->state.load(std::memory_order_acquire);

                    if (st == NodeState::Expanded) {
                        const std::size_t num_actions = curr->moves.size();
                        if (num_actions == 0) {
                            nlk.unlock();
                            rollback_virtual_losses(path);
                            break;
                        }
                        const std::size_t action_idx = math::select_action(
                            curr->optimal_policy.data(),
                            curr->visit_counts.data(),
                            curr->virtual_losses.data(),
                            num_actions);
                        curr->virtual_losses[action_idx] += 1u;
                        const Move m = curr->moves[action_idx];
                        if (!curr->children[action_idx]) {
                            curr->children[action_idx] = std::make_unique<SearchNode>();
                        }
                        SearchNode* next = curr->children[action_idx].get();
                        nlk.unlock();

                        path.push_back(PathStep{curr, action_idx});
                        UndoState undo{};
                        pos.do_move(m, undo);
                        undo_stack.push_back(undo);
                        curr = next;
                        continue;
                    }

                    if (st == NodeState::Terminal) {
                        const double leaf_val = curr->free_energy;
                        curr->total_visits += 1u;
                        nlk.unlock();

                        shared.nodes_completed.fetch_add(1, std::memory_order_relaxed);
                        backup_path(path, leaf_val, options_);
                        break;
                    }

                    if (st == NodeState::Evaluating) {
                        nlk.unlock();
                        std::unique_lock<std::mutex> qlk(shared.queue_mtx);
                        if (shared.stop_flag || check_node_or_stop()) {
                            shared.stop_flag = true;
                            shared.queue_cv.notify_all();
                            shared.eval_done_cv.notify_all();
                            qlk.unlock();
                            rollback_virtual_losses(path);
                            break;
                        }
                        ++shared.collision_waiters;
                        shared.queue_cv.notify_all();
                        shared.eval_done_cv.wait(qlk, [&]() {
                            return shared.stop_flag ||
                                   curr->state.load(std::memory_order_acquire) != NodeState::Evaluating;
                        });
                        --shared.collision_waiters;
                        const bool aborted = shared.stop_flag &&
                            (curr->state.load(std::memory_order_acquire) == NodeState::Evaluating);
                        qlk.unlock();

                        if (aborted) {
                            rollback_virtual_losses(path);
                            break;
                        }
                        // Retry from curr now that it is Expanded or Terminal
                        continue;
                    }

                    // st == NodeState::Unexpanded: claim this leaf node
                    if (!path.empty()) {
                        const RepetitionStatus rep = pos.repetition_status();
                        if (rep != RepetitionStatus::None) {
                            double term_val = 0.0;
                            if (rep == RepetitionStatus::Win) {
                                term_val = 1.0;
                            } else if (rep == RepetitionStatus::Loss) {
                                term_val = -1.0;
                            }
                            curr->free_energy = term_val;
                            curr->total_visits = 1u;
                            curr->state.store(NodeState::Terminal, std::memory_order_release);
                            nlk.unlock();

                            shared.nodes_completed.fetch_add(1, std::memory_order_relaxed);
                            backup_path(path, term_val, options_);
                            break;
                        }
                    }

                    MoveList legal_moves;
                    generate_legal_moves(pos, legal_moves);
                    if (legal_moves.empty()) {
                        // Checkmate (or stalemate): side to move loses (-1.0)
                        constexpr double kMateLoss = -1.0;
                        curr->free_energy = kMateLoss;
                        curr->total_visits = 1u;
                        curr->state.store(NodeState::Terminal, std::memory_order_release);
                        nlk.unlock();

                        shared.nodes_completed.fetch_add(1, std::memory_order_relaxed);
                        backup_path(path, kMateLoss, options_);
                        break;
                    }

                    // Mark Evaluating and release node mutex before encoding & queueing
                    curr->state.store(NodeState::Evaluating, std::memory_order_release);
                    nlk.unlock();

                    EvalRequest req;
                    encode_position(pos, req.input);

                    {
                        std::unique_lock<std::mutex> qlk(shared.queue_mtx);
                        shared.pending.push_back(&req);
                        shared.queue_cv.notify_all();
                        shared.eval_done_cv.wait(qlk, [&]() { return req.done || req.aborted; });
                    }

                    if (req.aborted) {
                        curr->state.store(NodeState::Unexpanded, std::memory_order_release);
                        {
                            std::lock_guard<std::mutex> qlk(shared.queue_mtx);
                            shared.eval_done_cv.notify_all();
                        }
                        rollback_virtual_losses(path);
                        break;
                    }

                    double expanded_fe = 0.0;
                    {
                        std::lock_guard<std::mutex> elk(curr->mtx);
                        initialize_expanded_node(
                            *curr, legal_moves, req.output, pos.side_to_move(), options_);
                        expanded_fe = curr->free_energy;
                        curr->state.store(NodeState::Expanded, std::memory_order_release);
                    }
                    {
                        std::lock_guard<std::mutex> qlk(shared.queue_mtx);
                        shared.eval_done_cv.notify_all();
                    }

                    shared.nodes_completed.fetch_add(1, std::memory_order_relaxed);
                    backup_path(path, expanded_fe, options_);
                    break;
                }
            }

            // Worker exiting: decrement active_workers so remaining workers flush immediately
            std::lock_guard<std::mutex> qlk(shared.queue_mtx);
            if (shared.active_workers > 0) {
                --shared.active_workers;
            }
            shared.queue_cv.notify_all();
        });
    }

    for (auto& t : workers) {
        t.join();
    }

    monitor_exit.store(true, std::memory_order_release);
    monitor_thread.join();

    {
        std::lock_guard<std::mutex> qlk(shared.queue_mtx);
        shared.search_finished = true;
        shared.queue_cv.notify_all();
    }
    eval_thread.join();

    const auto end_time = std::chrono::steady_clock::now();
    const uint64_t elapsed_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count());
    const uint64_t total_nodes = shared.nodes_completed.load(std::memory_order_relaxed);

    SearchResult result;
    {
        std::lock_guard<std::mutex> rlk(root->mtx);
        const std::size_t best_idx = pick_best_action_index(*root);
        result.best_move = root->moves[best_idx];
        result.free_energy = root->free_energy;
    }
    result.score_cp = free_energy_to_cp(result.free_energy);
    result.nodes = total_nodes;
    result.time_ms = elapsed_ms;
    result.nps = (elapsed_ms > 0) ? (total_nodes * 1000ULL / elapsed_ms) : total_nodes;
    result.pv = extract_pv(root.get());

    if (info_callback) {
        SearchInfo final_info;
        final_info.depth = std::max(1, static_cast<int>(result.pv.size()));
        final_info.nodes = result.nodes;
        final_info.time_ms = result.time_ms;
        final_info.nps = result.nps;
        final_info.score_cp = result.score_cp;
        final_info.free_energy = result.free_energy;
        final_info.pv = result.pv;
        info_callback(final_info);
    }

    return result;
}

} // namespace shogi
