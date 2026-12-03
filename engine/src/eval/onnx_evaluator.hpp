#pragma once

#include <memory>
#include <string>
#include <vector>

#include "eval/evaluator.hpp"

namespace shogi {

struct OnnxRuntimeOptions {
    bool use_cuda = false;
    int cuda_device_id = 0;
    int intra_op_threads = 0; // 0 = ONNX Runtime default
};

// ONNX Runtime C++ API evaluator supporting dynamic-batch FP32 / FP16 models on CPU or CUDA.
class OnnxRuntimeEvaluator final : public IEvaluator {
public:
    explicit OnnxRuntimeEvaluator(
        const std::string& model_path,
        OnnxRuntimeOptions options = {});
    ~OnnxRuntimeEvaluator() override;

    OnnxRuntimeEvaluator(const OnnxRuntimeEvaluator&) = delete;
    OnnxRuntimeEvaluator& operator=(const OnnxRuntimeEvaluator&) = delete;

    void evaluate_batch(
        const std::vector<EvalInput>& batch,
        std::vector<EvalOutput>& outputs
    ) override;

    bool is_fp16_input() const noexcept;
    bool is_cuda_enabled() const noexcept;
    const std::string& model_path() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace shogi
