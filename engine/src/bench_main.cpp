#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "eval/dummy_evaluator.hpp"
#include "eval/evaluator.hpp"
#include "eval/feature_encoder.hpp"
#ifdef SHOGI_USE_ONNXRUNTIME
#include "eval/onnx_evaluator.hpp"
#endif
#include "search/mcts.hpp"

namespace {

using namespace shogi;

struct BenchConfig {
    std::string backend = "dummy"; // dummy | onnx-cpu | onnx-cuda
    std::string model_path;
    std::vector<std::size_t> batches = {1, 8, 16, 32, 64};
    std::size_t eval_warmup = 3;
    std::size_t eval_iters = 20;
    uint64_t mcts_nodes = 400;
    std::string sfen;
    bool markdown = false;
};

struct BenchRow {
    std::size_t batch_size = 1;
    std::size_t threads = 4;
    double eval_ms_per_batch = 0.0;
    double eval_pos_per_sec = 0.0;
    uint64_t mcts_nodes = 0;
    uint64_t mcts_time_ms = 0;
    uint64_t mcts_nps = 0;
};

std::vector<std::size_t> parse_batch_list(const std::string& csv) {
    std::vector<std::size_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        const long long v = std::stoll(item);
        if (v > 0) {
            out.push_back(static_cast<std::size_t>(v));
        }
    }
    if (out.empty()) {
        throw std::invalid_argument("Empty --batches list");
    }
    return out;
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --backend <dummy|onnx-cpu|onnx-cuda>  Evaluator backend (default: dummy)\n"
              << "  --model <path.onnx>                   Path to ONNX model (required for onnx-*)\n"
              << "  --batches <b1,b2,...>                 Batch sizes (default: 1,8,16,32,64)\n"
              << "  --eval-iters <N>                      Batch eval iterations (default: 20)\n"
              << "  --eval-warmup <N>                     Batch eval warmup iters (default: 3)\n"
              << "  --mcts-nodes <N>                      MCTS nodes per batch setting (default: 400)\n"
              << "  --sfen <sfen>                         Optional SFEN position (default: startpos)\n"
              << "  --markdown                            Print Markdown summary table\n";
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--backend" && i + 1 < argc) {
            cfg.backend = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            cfg.model_path = argv[++i];
        } else if (arg == "--batches" && i + 1 < argc) {
            cfg.batches = parse_batch_list(argv[++i]);
        } else if (arg == "--eval-iters" && i + 1 < argc) {
            cfg.eval_iters = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--eval-warmup" && i + 1 < argc) {
            cfg.eval_warmup = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--mcts-nodes" && i + 1 < argc) {
            cfg.mcts_nodes = std::stoull(argv[++i]);
        } else if (arg == "--sfen" && i + 1 < argc) {
            cfg.sfen = argv[++i];
        } else if (arg == "--markdown") {
            cfg.markdown = true;
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + arg);
        }
    }
    return cfg;
}

std::unique_ptr<IEvaluator> create_evaluator(const BenchConfig& cfg, std::string& label_out) {
    if (cfg.backend == "dummy") {
        label_out = "DummyEvaluator (CPU)";
        return std::make_unique<DummyEvaluator>();
    }
    if (cfg.backend == "onnx-cpu" || cfg.backend == "onnx-cuda") {
#ifdef SHOGI_USE_ONNXRUNTIME
        if (cfg.model_path.empty()) {
            throw std::invalid_argument("--model <path.onnx> is required for " + cfg.backend);
        }
        OnnxRuntimeOptions ort_opts;
        ort_opts.use_cuda = (cfg.backend == "onnx-cuda");
        auto ev = std::make_unique<OnnxRuntimeEvaluator>(cfg.model_path, ort_opts);
        label_out = std::string("ONNX Runtime ") +
                    (ev->is_cuda_enabled() ? "CUDA" : "CPU") +
                    (ev->is_fp16_input() ? " [FP16]" : " [FP32]");
        return ev;
#else
        throw std::runtime_error(
            "Binary was built with SHOGI_USE_ONNXRUNTIME=OFF; ONNX backends unavailable.");
#endif
    }
    throw std::invalid_argument("Unsupported --backend: " + cfg.backend);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const BenchConfig cfg = parse_args(argc, argv);

        Position pos;
        if (!cfg.sfen.empty() && !pos.set_sfen(cfg.sfen)) {
            std::cerr << "Error: invalid SFEN: " << cfg.sfen << "\n";
            return 1;
        }

        std::string backend_label;
        auto evaluator = create_evaluator(cfg, backend_label);

        EvalInput sample_input{};
        encode_position(pos, sample_input);

        std::vector<BenchRow> rows;
        rows.reserve(cfg.batches.size());

        std::cout << "=== shogi_bench (" << backend_label << ") ===\n";
        for (const std::size_t batch_size : cfg.batches) {
            std::vector<EvalInput> batch_inputs(batch_size, sample_input);
            std::vector<EvalOutput> batch_outputs;

            for (std::size_t w = 0; w < cfg.eval_warmup; ++w) {
                evaluator->evaluate_batch(batch_inputs, batch_outputs);
            }

            const auto t0 = std::chrono::steady_clock::now();
            for (std::size_t it = 0; it < cfg.eval_iters; ++it) {
                evaluator->evaluate_batch(batch_inputs, batch_outputs);
            }
            const auto t1 = std::chrono::steady_clock::now();

            const double total_sec =
                std::chrono::duration<double>(t1 - t0).count();
            const double ms_per_batch =
                (total_sec * 1000.0) / static_cast<double>(std::max<std::size_t>(1, cfg.eval_iters));
            const double pos_per_sec =
                (total_sec > 0.0)
                    ? static_cast<double>(batch_size * cfg.eval_iters) / total_sec
                    : 0.0;

            const std::size_t threads = std::max<std::size_t>(4, batch_size);
            SearchOptions opts;
            opts.threads = threads;
            opts.batch_size = batch_size;
            SearchEngine engine(*evaluator, opts);

            SearchLimits limits;
            limits.nodes = cfg.mcts_nodes;
            const SearchResult res = engine.search(pos, limits);

            BenchRow row;
            row.batch_size = batch_size;
            row.threads = threads;
            row.eval_ms_per_batch = ms_per_batch;
            row.eval_pos_per_sec = pos_per_sec;
            row.mcts_nodes = res.nodes;
            row.mcts_time_ms = res.time_ms;
            row.mcts_nps = res.nps;
            rows.push_back(row);

            std::cout << std::fixed << std::setprecision(2)
                      << "B=" << std::setw(2) << row.batch_size
                      << " | threads=" << std::setw(2) << row.threads
                      << " | eval=" << std::setw(7) << row.eval_ms_per_batch << " ms/batch ("
                      << std::setprecision(1) << row.eval_pos_per_sec << " pos/s)"
                      << " | MCTS=" << row.mcts_nodes << " nodes in " << row.mcts_time_ms
                      << " ms (" << row.mcts_nps << " NPS)\n";
        }

        if (cfg.markdown) {
            std::cout << "\n| Backend | Batch `B` | Threads | Eval Latency (ms/batch) | Eval Throughput (pos/s) | MCTS NPS |\n"
                      << "| :--- | :---: | :---: | :---: | :---: | :---: |\n";
            for (const auto& row : rows) {
                std::cout << std::fixed << std::setprecision(2)
                          << "| " << backend_label
                          << " | " << row.batch_size
                          << " | " << row.threads
                          << " | " << row.eval_ms_per_batch
                          << " | " << std::setprecision(1) << row.eval_pos_per_sec
                          << " | " << row.mcts_nps << " |\n";
            }
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Benchmark error: " << e.what() << "\n";
        return 1;
    }
}
