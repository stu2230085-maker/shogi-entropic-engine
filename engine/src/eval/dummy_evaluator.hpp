#pragma once

#include <cstdint>
#include <vector>

#include "eval/evaluator.hpp"

namespace shogi {

// Lightweight deterministic evaluator based on side-to-move material balance
// and small pseudo-random noise, used for weightless engine verification and testing.
class DummyEvaluator final : public IEvaluator {
public:
    explicit DummyEvaluator(uint64_t seed = 0x5EED123456789ABCULL, float noise_scale = 0.05f) noexcept;

    void evaluate_batch(
        const std::vector<EvalInput>& batch,
        std::vector<EvalOutput>& outputs
    ) override;

private:
    EvalOutput evaluate_single(const EvalInput& input) const;

    uint64_t seed_;
    float noise_scale_;
};

} // namespace shogi
