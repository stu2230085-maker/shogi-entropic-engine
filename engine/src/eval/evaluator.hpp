#pragma once

#include <array>
#include <vector>

#include "eval/feature_encoder.hpp"
#include "version.hpp"

namespace shogi {

// Neural network output container (see docs/architecture.md Section 2.2 & Section 4).
struct EvalOutput {
    std::array<float, kPolicySize> policy_logits{};   // Raw logits for 81 * 27 moves (mask illegal before Softmax)
    std::array<float, kValueDistBins> value_dist{};   // Softmax-normalized 64-bin probability measure nu
};

// Abstract evaluator interface decoupling search from inference backend
// (DummyEvaluator, ONNX Runtime, TensorRT, etc.).
class IEvaluator {
public:
    virtual ~IEvaluator() = default;

    // Evaluates a batch of encoded positions and writes outputs resized to batch.size().
    // Implementations must be safe to call from the search evaluator thread (and preferably thread-safe).
    virtual void evaluate_batch(
        const std::vector<EvalInput>& batch,
        std::vector<EvalOutput>& outputs
    ) = 0;
};

} // namespace shogi
