#pragma once

#include <atomic>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "board/position.hpp"
#include "eval/evaluator.hpp"
#include "search/mcts.hpp"

namespace shogi {

// USI protocol controller managing options, position state, and asynchronous search execution.
class UsiEngine {
public:
    explicit UsiEngine(std::ostream& out, IEvaluator* custom_evaluator = nullptr);
    ~UsiEngine();

    UsiEngine(const UsiEngine&) = delete;
    UsiEngine& operator=(const UsiEngine&) = delete;

    // Reads and processes USI commands line by line until "quit" or EOF.
    void run_loop(std::istream& in);

    // Processes a single USI command line. Returns false if "quit" was received.
    bool process_line(std::string_view line);

    // Waits for any active asynchronous `go` search to finish naturally.
    void wait_for_search();

    // Requests an active search to stop and waits for the search thread to join.
    void stop_and_join();

    const Position& position() const noexcept { return pos_; }
    const SearchOptions& options() const noexcept { return options_; }
    const std::string& model_path() const noexcept { return model_path_; }
    bool use_cuda() const noexcept { return use_cuda_; }

private:
    void handle_usi();
    void handle_isready();
    void handle_setoption(const std::vector<std::string>& tokens);
    void handle_usinewgame();
    void handle_position(const std::vector<std::string>& tokens);
    void handle_go(const std::vector<std::string>& tokens);

    void send_line(const std::string& line);
    void send_info(const SearchInfo& info);

    std::ostream& out_;
    std::mutex out_mtx_;

    bool has_custom_evaluator_ = false;
    std::unique_ptr<IEvaluator> owned_evaluator_;
    IEvaluator* evaluator_ = nullptr;
    SearchOptions options_{};
    SearchEngine search_engine_;
    Position pos_{};

    std::string model_path_;
    bool use_cuda_ = false;
    std::string loaded_model_path_;
    bool loaded_use_cuda_ = false;

    std::atomic<bool> stop_requested_{false};
    bool last_go_infinite_{false};
    std::thread search_thread_;
};

} // namespace shogi
