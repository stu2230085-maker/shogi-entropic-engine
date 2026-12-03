#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board/movegen.hpp"
#include "board/position.hpp"
#include "eval/dummy_evaluator.hpp"
#include "eval/feature_encoder.hpp"
#include "math/value_distribution.hpp"
#include "search/mcts.hpp"
#include "usi/usi_protocol.hpp"

namespace {

using namespace shogi;

TEST(SearchTest, DummyEvaluatorProducesValidDistributionAndMaterialSign) {
    DummyEvaluator eval;
    Position pos_even;
    Position pos_ahead;
    // Black is up a Rook + Gold + Bishop
    ASSERT_TRUE(pos_ahead.set_sfen("4k4/9/9/9/9/9/9/9/4K4 b RBG 1"));

    std::vector<EvalInput> inputs(2);
    encode_position(pos_even, inputs[0]);
    encode_position(pos_ahead, inputs[1]);

    std::vector<EvalOutput> outputs;
    eval.evaluate_batch(inputs, outputs);
    ASSERT_EQ(outputs.size(), 2u);

    for (const auto& out : outputs) {
        double sum = 0.0;
        for (float p : out.value_dist) {
            ASSERT_TRUE(std::isfinite(p));
            ASSERT_GE(p, 0.0f);
            sum += static_cast<double>(p);
        }
        EXPECT_NEAR(sum, 1.0, 1e-4);
        for (float l : out.policy_logits) {
            ASSERT_TRUE(std::isfinite(l));
        }
    }

    math::ValueDistribution dist_even(outputs[0].value_dist);
    math::ValueDistribution dist_ahead(outputs[1].value_dist);
    EXPECT_GT(dist_ahead.moments().mean, dist_even.moments().mean + 0.3);
}

TEST(SearchTest, MateInOneSolvedReliablyWithDummyEvaluator) {
    DummyEvaluator eval;
    SearchOptions opts;
    opts.threads = 4;
    opts.batch_size = 16;
    opts.risk_slope_c = 1.5;
    SearchEngine engine(eval, opts);

    // 1. Drop Gold mate in 1 (atama-kin):
    // White king on 5a, White pawn/lances? Even simpler:
    // White king on 5a, Black pawn on 5c defending 5b, White pieces blocking 6a/4a -> G*5b is mate!
    // SFEN: 3lkl3/9/4P4/9/9/9/9/9/4K4 b G 1
    // Note: White lances at 6a, 4a block 6a/4a; Black pawn at 5c defends 5b;
    // G*5b leaves White king no escape (6b/4b attacked by Gold on 5b, 5a->6a/4a blocked, 5b defended by P on 5c).
    {
        Position pos;
        ASSERT_TRUE(pos.set_sfen("3lkl3/9/4P4/9/9/9/9/9/4K4 b G 1"));
        SearchLimits limits;
        limits.nodes = 500;
        const SearchResult res = engine.search(pos, limits);
        EXPECT_EQ(res.best_move.to_usi(), "G*5b");
        EXPECT_GT(res.free_energy, 0.5);
        EXPECT_GT(res.score_cp, 300);
    }

    // 2. White to move unique mate in 1 (180-degree mirror of case 1: G*5h):
    // SFEN: 4k4/9/9/9/9/9/4p4/9/3LKL3 w g 1
    {
        Position pos;
        ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/4p4/9/3LKL3 w g 1"));
        SearchLimits limits;
        limits.nodes = 500;
        const SearchResult res = engine.search(pos, limits);
        EXPECT_EQ(res.best_move.to_usi(), "G*5h");
        EXPECT_GT(res.free_energy, 0.5);

        UndoState undo{};
        pos.do_move(res.best_move, undo);
        EXPECT_TRUE(generate_legal_moves(pos).empty());
    }

    // 3. Root position already mated (0 legal moves) -> Move::none()
    {
        Position pos;
        ASSERT_TRUE(pos.set_sfen("3lkl3/4G4/4P4/9/9/9/9/9/4K4 w - 1"));
        SearchLimits limits;
        limits.nodes = 100;
        const SearchResult res = engine.search(pos, limits);
        EXPECT_EQ(res.best_move, Move::none());
        EXPECT_DOUBLE_EQ(res.free_energy, -1.0);
    }
}

TEST(SearchTest, ParallelSearchNoDeadlockOnSmallTreesHighLoadAndStop) {
    DummyEvaluator eval;

    // 1. Small tree with batch_size (32) > tree size, 4 threads
    {
        SearchOptions opts;
        opts.threads = 4;
        opts.batch_size = 32;
        SearchEngine engine(eval, opts);

        // Forced single legal king evasion: Black king 5i, White rook 5a, Black lances?
        // Actually a small position with very few legal moves:
        // 4k4/9/9/9/4r4/9/9/3L1L3/3LKL3 b - 1 -> Black king in check, only 5h capture/block? Let's make 1-2 legal moves.
        Position pos;
        ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r4/9/9/3G1G3/3LKL3 b - 1"));
        SearchLimits limits;
        limits.nodes = 300;
        const SearchResult res = engine.search(pos, limits);
        EXPECT_NE(res.best_move, Move::none());
        EXPECT_TRUE(is_legal_move(pos, res.best_move));
        EXPECT_GE(res.nodes, 250u);
    }

    // 2. High load 8-thread search on complex Matsuri position
    {
        SearchOptions opts;
        opts.threads = 8;
        opts.batch_size = 16;
        SearchEngine engine(eval, opts);

        Position pos;
        ASSERT_TRUE(pos.set_sfen(
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1"));
        SearchLimits limits;
        limits.nodes = 1200;
        const SearchResult res = engine.search(pos, limits);
        EXPECT_NE(res.best_move, Move::none());
        EXPECT_TRUE(is_legal_move(pos, res.best_move));
        EXPECT_GE(res.nodes, 1200u);
        EXPECT_FALSE(res.pv.empty());
    }

    // 3. Repeated infinite search + asynchronous external stop()
    {
        SearchOptions opts;
        opts.threads = 4;
        opts.batch_size = 16;
        SearchEngine engine(eval, opts);
        Position pos;

        for (int trial = 0; trial < 3; ++trial) {
            std::atomic<bool> stop_flag{false};
            SearchLimits limits;
            limits.infinite = true;

            SearchResult res;
            std::thread t([&]() {
                res = engine.search(pos, limits, &stop_flag);
            });

            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            stop_flag.store(true, std::memory_order_release);
            t.join();

            EXPECT_NE(res.best_move, Move::none());
            EXPECT_TRUE(is_legal_move(pos, res.best_move));
            EXPECT_GE(res.nodes, 1u);
        }
    }
}

TEST(SearchTest, UsiProtocolCommandsAndSelfPlay30PlusMoves) {
    std::ostringstream out;
    UsiEngine engine(out);

    // 1. Handshake & options
    EXPECT_TRUE(engine.process_line("usi"));
    EXPECT_NE(out.str().find("id name "), std::string::npos);
    EXPECT_NE(out.str().find("option name RiskSlopeC"), std::string::npos);
    EXPECT_NE(out.str().find("option name Threads"), std::string::npos);
    EXPECT_NE(out.str().find("option name BatchSize"), std::string::npos);
    EXPECT_NE(out.str().find("option name Tau0"), std::string::npos);
    EXPECT_NE(out.str().find("option name FpuReduction"), std::string::npos);
    EXPECT_NE(out.str().find("option name ModelPath"), std::string::npos);
    EXPECT_NE(out.str().find("option name UseCuda"), std::string::npos);
    EXPECT_NE(out.str().find("usiok"), std::string::npos);

    out.str("");
    out.clear();
    EXPECT_TRUE(engine.process_line("setoption name RiskSlopeC value 1.25"));
    EXPECT_TRUE(engine.process_line("setoption name Threads value 4"));
    EXPECT_TRUE(engine.process_line("setoption name BatchSize value 8"));
    EXPECT_TRUE(engine.process_line("setoption name Tau0 value 0.30"));
    EXPECT_TRUE(engine.process_line("setoption name FpuReduction value 0.20"));
    EXPECT_TRUE(engine.process_line("setoption name UseCuda value true"));
    EXPECT_TRUE(engine.process_line("setoption name UseCuda value false"));
    EXPECT_TRUE(engine.process_line("setoption name ModelPath value "));
    EXPECT_TRUE(engine.process_line("isready"));
    EXPECT_EQ(out.str(), "readyok\n");
    EXPECT_DOUBLE_EQ(engine.options().risk_slope_c, 1.25);
    EXPECT_EQ(engine.options().threads, 4u);
    EXPECT_EQ(engine.options().batch_size, 8u);
    EXPECT_DOUBLE_EQ(engine.options().tau0, 0.30);
    EXPECT_DOUBLE_EQ(engine.options().fpu_reduction, 0.20);
    EXPECT_FALSE(engine.use_cuda());
    EXPECT_TRUE(engine.model_path().empty());

    // 2. go infinite + stop
    out.str("");
    out.clear();
    EXPECT_TRUE(engine.process_line("usinewgame"));
    EXPECT_TRUE(engine.process_line("position startpos"));
    EXPECT_TRUE(engine.process_line("go infinite"));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_TRUE(engine.process_line("stop"));
    const std::string inf_out = out.str();
    EXPECT_NE(inf_out.find("info "), std::string::npos);
    EXPECT_NE(inf_out.find("bestmove "), std::string::npos);

    // 3. Self-play game >= 36 plies verifying every move is legal and info/bestmove format is valid
    Position tracker;
    std::string pos_cmd = "position startpos moves";
    int plies_played = 0;
    constexpr int kTargetPlies = 36;

    for (int ply = 0; ply < kTargetPlies; ++ply) {
        out.str("");
        out.clear();

        if (ply == 0) {
            EXPECT_TRUE(engine.process_line("position startpos"));
        } else {
            EXPECT_TRUE(engine.process_line(pos_cmd));
        }
        EXPECT_TRUE(engine.process_line("go nodes 64"));
        engine.wait_for_search();

        const std::string resp = out.str();
        EXPECT_NE(resp.find("info depth "), std::string::npos);
        EXPECT_NE(resp.find(" nodes "), std::string::npos);
        EXPECT_NE(resp.find(" nps "), std::string::npos);
        EXPECT_NE(resp.find(" score cp "), std::string::npos);

        const std::size_t bm_pos = resp.rfind("bestmove ");
        ASSERT_NE(bm_pos, std::string::npos) << "Missing bestmove in output:\n" << resp;
        std::istringstream iss(resp.substr(bm_pos + 9));
        std::string best_usi;
        iss >> best_usi;
        ASSERT_FALSE(best_usi.empty());

        if (best_usi == "resign") {
            EXPECT_TRUE(generate_legal_moves(tracker).empty());
            break;
        }

        const auto m_opt = tracker.parse_usi_move(best_usi);
        ASSERT_TRUE(m_opt.has_value())
            << "USI returned illegal move '" << best_usi << "' at ply " << ply
            << " SFEN=" << tracker.to_sfen();

        UndoState undo{};
        tracker.do_move(*m_opt, undo);
        pos_cmd += " " + best_usi;
        ++plies_played;
    }

    EXPECT_GE(plies_played, 30);

    // 4. quit terminates run_loop cleanly
    EXPECT_FALSE(engine.process_line("quit"));
}

} // namespace
