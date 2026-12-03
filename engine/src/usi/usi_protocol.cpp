#include "usi/usi_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "eval/dummy_evaluator.hpp"
#ifdef SHOGI_USE_ONNXRUNTIME
#include "eval/onnx_evaluator.hpp"
#endif
#include "version.hpp"

namespace shogi {

namespace {

bool parse_bool_ci(const std::string& s, bool& out) noexcept {
    if (s == "true" || s == "True" || s == "TRUE" || s == "1") {
        out = true;
        return true;
    }
    if (s == "false" || s == "False" || s == "FALSE" || s == "0") {
        out = false;
        return true;
    }
    return false;
}

std::vector<std::string> split_whitespace(std::string_view sv) {
    std::vector<std::string> tokens;
    std::size_t i = 0;
    const std::size_t n = sv.size();
    while (i < n) {
        while (i < n && (sv[i] == ' ' || sv[i] == '\t' || sv[i] == '\r' || sv[i] == '\n')) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        const std::size_t start = i;
        while (i < n && sv[i] != ' ' && sv[i] != '\t' && sv[i] != '\r' && sv[i] != '\n') {
            ++i;
        }
        tokens.emplace_back(sv.substr(start, i - start));
    }
    return tokens;
}

bool parse_u64(const std::string& s, uint64_t& out) noexcept {
    try {
        std::size_t idx = 0;
        const long long val = std::stoll(s, &idx);
        if (idx != s.size() || val < 0) {
            return false;
        }
        out = static_cast<uint64_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double(const std::string& s, double& out) noexcept {
    try {
        std::size_t idx = 0;
        const double val = std::stod(s, &idx);
        if (idx != s.size()) {
            return false;
        }
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

UsiEngine::UsiEngine(std::ostream& out, IEvaluator* custom_evaluator)
    : out_(out),
      has_custom_evaluator_(custom_evaluator != nullptr),
      owned_evaluator_(custom_evaluator == nullptr ? std::make_unique<DummyEvaluator>() : nullptr),
      evaluator_(custom_evaluator != nullptr ? custom_evaluator : owned_evaluator_.get()),
      options_{},
      search_engine_(*evaluator_, options_),
      pos_() {}

UsiEngine::~UsiEngine() {
    stop_and_join();
}

void UsiEngine::send_line(const std::string& line) {
    std::lock_guard<std::mutex> lk(out_mtx_);
    out_ << line << '\n';
    out_.flush();
}

void UsiEngine::send_info(const SearchInfo& info) {
    std::ostringstream oss;
    oss << "info depth " << info.depth
        << " nodes " << info.nodes
        << " time " << info.time_ms
        << " nps " << info.nps
        << " score cp " << info.score_cp;
    if (!info.pv.empty()) {
        oss << " pv";
        for (Move m : info.pv) {
            oss << ' ' << m.to_usi();
        }
    }
    send_line(oss.str());
}

void UsiEngine::wait_for_search() {
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UsiEngine::stop_and_join() {
    stop_requested_.store(true, std::memory_order_release);
    search_engine_.stop();
    wait_for_search();
}

void UsiEngine::run_loop(std::istream& in) {
    std::string line;
    bool got_quit = false;
    while (std::getline(in, line)) {
        if (!process_line(line)) {
            got_quit = true;
            break;
        }
    }
    if (got_quit || last_go_infinite_) {
        stop_and_join();
    } else {
        wait_for_search();
    }
}

bool UsiEngine::process_line(std::string_view line) {
    const auto tokens = split_whitespace(line);
    if (tokens.empty()) {
        return true;
    }

    const std::string& cmd = tokens[0];
    if (cmd == "usi") {
        handle_usi();
    } else if (cmd == "isready") {
        handle_isready();
    } else if (cmd == "setoption") {
        handle_setoption(tokens);
    } else if (cmd == "usinewgame") {
        handle_usinewgame();
    } else if (cmd == "position") {
        handle_position(tokens);
    } else if (cmd == "go") {
        handle_go(tokens);
    } else if (cmd == "stop") {
        stop_and_join();
    } else if (cmd == "quit") {
        stop_and_join();
        return false;
    }
    return true;
}

void UsiEngine::handle_usi() {
    std::ostringstream oss;
    oss << "id name " << kEngineName << ' ' << kEngineVersion << '\n'
        << "id author stu2230085-maker\n"
        << "option name RiskSlopeC type string default 1.5\n"
        << "option name Threads type spin default 4 min 1 max 128\n"
        << "option name BatchSize type spin default 16 min 1 max 256\n"
        << "option name Tau0 type string default 0.25\n"
        << "option name FpuReduction type string default 0.25\n"
        << "option name ModelPath type string default\n"
        << "option name UseCuda type check default false\n"
        << "option name USI_Hash type spin default 16 min 1 max 4096\n"
        << "usiok";
    send_line(oss.str());
}

void UsiEngine::handle_isready() {
    stop_and_join();
    if (!has_custom_evaluator_) {
        if (model_path_.empty()) {
            if (!loaded_model_path_.empty()) {
                owned_evaluator_ = std::make_unique<DummyEvaluator>();
                evaluator_ = owned_evaluator_.get();
                search_engine_.set_evaluator(*evaluator_);
                loaded_model_path_.clear();
                loaded_use_cuda_ = false;
            }
        } else if (model_path_ != loaded_model_path_ || use_cuda_ != loaded_use_cuda_) {
#ifdef SHOGI_USE_ONNXRUNTIME
            try {
                OnnxRuntimeOptions ort_opts;
                ort_opts.use_cuda = use_cuda_;
                auto ort_eval = std::make_unique<OnnxRuntimeEvaluator>(model_path_, ort_opts);
                owned_evaluator_ = std::move(ort_eval);
                evaluator_ = owned_evaluator_.get();
                search_engine_.set_evaluator(*evaluator_);
                loaded_model_path_ = model_path_;
                loaded_use_cuda_ = use_cuda_;
                send_line(
                    std::string("info string loaded ONNX model: ") + model_path_ +
                    (use_cuda_ ? " (CUDA)" : " (CPU)"));
            } catch (const std::exception& e) {
                send_line(std::string("info string failed to load ONNX model: ") + e.what());
            }
#else
            send_line("info string SHOGI_USE_ONNXRUNTIME is OFF; using DummyEvaluator");
#endif
        }
    }
    send_line("readyok");
}

void UsiEngine::handle_setoption(const std::vector<std::string>& tokens) {
    stop_and_join();

    std::string name;
    std::string value;
    bool reading_name = false;
    bool reading_value = false;

    for (std::size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "name") {
            reading_name = true;
            reading_value = false;
        } else if (tokens[i] == "value") {
            reading_name = false;
            reading_value = true;
        } else if (reading_name) {
            if (!name.empty()) {
                name += ' ';
            }
            name += tokens[i];
        } else if (reading_value) {
            if (!value.empty()) {
                value += ' ';
            }
            value += tokens[i];
        }
    }

    if (name == "RiskSlopeC") {
        double v = options_.risk_slope_c;
        if (parse_double(value, v)) {
            options_.risk_slope_c = std::clamp(v, 0.0, 1.99);
        }
    } else if (name == "Threads") {
        uint64_t v = options_.threads;
        if (parse_u64(value, v)) {
            options_.threads = static_cast<std::size_t>(std::clamp<uint64_t>(v, 1, 128));
        }
    } else if (name == "BatchSize") {
        uint64_t v = options_.batch_size;
        if (parse_u64(value, v)) {
            options_.batch_size = static_cast<std::size_t>(std::clamp<uint64_t>(v, 1, 256));
        }
    } else if (name == "Tau0") {
        double v = options_.tau0;
        if (parse_double(value, v)) {
            options_.tau0 = std::clamp(v, 1e-4, 10.0);
        }
    } else if (name == "FpuReduction") {
        double v = options_.fpu_reduction;
        if (parse_double(value, v)) {
            options_.fpu_reduction = std::clamp(v, 0.0, 10.0);
        }
    } else if (name == "ModelPath") {
        model_path_ = value;
    } else if (name == "UseCuda") {
        bool v = use_cuda_;
        if (parse_bool_ci(value, v)) {
            use_cuda_ = v;
        }
    } else if (name == "USI_Hash") {
        // Accepted for standard USI GUI compatibility.
    }

    search_engine_.set_options(options_);
}

void UsiEngine::handle_usinewgame() {
    stop_and_join();
    pos_.set_startpos();
}

void UsiEngine::handle_position(const std::vector<std::string>& tokens) {
    stop_and_join();
    if (tokens.size() < 2) {
        return;
    }

    std::size_t idx = 1;
    if (tokens[idx] == "startpos") {
        pos_.set_startpos();
        ++idx;
    } else if (tokens[idx] == "sfen") {
        ++idx;
        if (idx + 4 > tokens.size()) {
            send_line("info string invalid sfen command");
            return;
        }
        const std::string sfen = tokens[idx] + " " + tokens[idx + 1] + " " +
                                 tokens[idx + 2] + " " + tokens[idx + 3];
        if (!pos_.set_sfen(sfen)) {
            send_line("info string failed to parse sfen: " + sfen);
            return;
        }
        idx += 4;
    } else {
        send_line("info string unknown position token: " + tokens[idx]);
        return;
    }

    if (idx < tokens.size() && tokens[idx] == "moves") {
        ++idx;
        for (; idx < tokens.size(); ++idx) {
            const auto move_opt = pos_.parse_usi_move(tokens[idx]);
            if (!move_opt.has_value()) {
                send_line("info string illegal or invalid move in position: " + tokens[idx]);
                break;
            }
            UndoState undo{};
            pos_.do_move(*move_opt, undo);
        }
    }
}

void UsiEngine::handle_go(const std::vector<std::string>& tokens) {
    stop_and_join();

    SearchLimits limits;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        const std::string& tok = tokens[i];
        if (tok == "infinite") {
            limits.infinite = true;
        } else if (tok == "btime" && i + 1 < tokens.size()) {
            parse_u64(tokens[++i], limits.btime_ms);
        } else if (tok == "wtime" && i + 1 < tokens.size()) {
            parse_u64(tokens[++i], limits.wtime_ms);
        } else if (tok == "byoyomi" && i + 1 < tokens.size()) {
            parse_u64(tokens[++i], limits.byoyomi_ms);
        } else if (tok == "binc" && i + 1 < tokens.size()) {
            parse_u64(tokens[++i], limits.binc_ms);
        } else if (tok == "winc" && i + 1 < tokens.size()) {
            parse_u64(tokens[++i], limits.winc_ms);
        } else if (tok == "movetime" && i + 1 < tokens.size()) {
            uint64_t v = 0;
            if (parse_u64(tokens[++i], v)) {
                limits.movetime_ms = v;
            }
        } else if (tok == "nodes" && i + 1 < tokens.size()) {
            uint64_t v = 0;
            if (parse_u64(tokens[++i], v)) {
                limits.nodes = v;
            }
        }
    }

    stop_requested_.store(false, std::memory_order_release);
    last_go_infinite_ = limits.infinite;
    const Position root_copy(pos_);

    search_thread_ = std::thread([this, root_copy, limits]() {
        const SearchResult res = search_engine_.search(
            root_copy,
            limits,
            &stop_requested_,
            [this](const SearchInfo& info) { send_info(info); });

        if (res.best_move == Move::none()) {
            send_line("bestmove resign");
        } else {
            send_line("bestmove " + res.best_move.to_usi());
        }
    });
}

} // namespace shogi
