#include "eval/onnx_evaluator.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "math/value_distribution.hpp"
#include "version.hpp"

namespace shogi {

namespace {

// IEEE 754 binary32 -> binary16 (round-to-nearest-even)
uint16_t float_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // NaN or Inf
    if (abs_bits >= 0x7F800000u) {
        if (abs_bits > 0x7F800000u) {
            // NaN: preserve quiet NaN bit
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_bits >> 13) & 0x03FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Overflow -> Inf
    if (abs_bits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow in fp16
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shift = 126u - (abs_bits >> 23);
        const uint32_t mant = 0x00800000u | (abs_bits & 0x007FFFFFu);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rounded = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    // Normal fp16
    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = (abs_bits & 0x007FFFFFu);
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = (exp | (mant >> 13)) +
                             (((mant & 0x1FFFu) > 0x1000u ||
                               ((mant & 0x1FFFu) == 0x1000u && lsb != 0u)) ? 1u : 0u);
    return static_cast<uint16_t>(sign | rounded);
}

// IEEE 754 binary16 -> binary32
float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t f_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            // Normalize subnormal
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float result = 0.0f;
    std::memcpy(&result, &f_bits, sizeof(result));
    return result;
}

// Intentional immortal singleton (no-destroy) to avoid static-destruction order
// crashes between Ort::Env and CUDA/provider shared libraries at process exit.
Ort::Env& shared_ort_env() {
    static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "shogi_entropic");
    return *env;
}

} // namespace

struct OnnxRuntimeEvaluator::Impl {
    // Must be initialized first so ONNX Runtime registers its DefaultLogger
    // before Ort::MemoryInfo, Ort::SessionOptions, or AppendExecutionProvider_CUDA runs.
    Ort::Env& env;
    std::string model_path;
    OnnxRuntimeOptions options;
    Ort::Session session{nullptr};
    Ort::MemoryInfo mem_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    bool node_is_fp16 = false;
    bool policy_is_fp16 = false;
    bool value_is_fp16 = false;
    bool cuda_enabled = false;

    std::mutex eval_mtx;
    std::vector<float> node_f32_buf;
    std::vector<uint16_t> node_f16_buf;
    std::vector<uint8_t> edge_buf;
    std::vector<int64_t> king_buf;

    Impl(const std::string& path, const OnnxRuntimeOptions& opts)
        : env(shared_ort_env()), model_path(path), options(opts) {
        if (path.empty()) {
            throw std::invalid_argument("OnnxRuntimeEvaluator requires a non-empty model_path");
        }

        Ort::SessionOptions session_opts;
        session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (opts.intra_op_threads > 0) {
            session_opts.SetIntraOpNumThreads(opts.intra_op_threads);
        }

        if (opts.use_cuda) {
            // Use the modern V2 CUDA provider options API (avoids struct layout/ABI
            // mismatch between NuGet C headers and libonnxruntime_providers_cuda.so).
            OrtCUDAProviderOptionsV2* cuda_opts_v2 = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda_opts_v2));
            try {
                const std::string dev_id_str = std::to_string(opts.cuda_device_id);
                const char* keys[] = {"device_id"};
                const char* vals[] = {dev_id_str.c_str()};
                Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(
                    cuda_opts_v2, keys, vals, 1));
                session_opts.AppendExecutionProvider_CUDA_V2(*cuda_opts_v2);
                Ort::GetApi().ReleaseCUDAProviderOptions(cuda_opts_v2);
                cuda_opts_v2 = nullptr;
            } catch (...) {
                if (cuda_opts_v2 != nullptr) {
                    Ort::GetApi().ReleaseCUDAProviderOptions(cuda_opts_v2);
                }
                throw;
            }
            cuda_enabled = true;
        }

        session = Ort::Session(env, path.c_str(), session_opts);

        if (session.GetInputCount() < 3) {
            throw std::runtime_error("ONNX model must have at least 3 inputs (node_feat, edge_feat, king_idx)");
        }
        if (session.GetOutputCount() < 2) {
            throw std::runtime_error("ONNX model must have at least 2 outputs (policy_logits, value_dist)");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t i = 0; i < session.GetInputCount(); ++i) {
            auto name_ptr = session.GetInputNameAllocated(i, allocator);
            const std::string name(name_ptr.get());
            const auto elem_type =
                session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();
            if (name == "node_feat") {
                if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    node_is_fp16 = true;
                } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    node_is_fp16 = false;
                } else {
                    throw std::runtime_error("Unsupported node_feat ONNX tensor element type");
                }
            }
        }

        for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
            auto name_ptr = session.GetOutputNameAllocated(i, allocator);
            const std::string name(name_ptr.get());
            const auto elem_type =
                session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();
            if (name == "policy_logits") {
                policy_is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            } else if (name == "value_dist") {
                value_is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            }
        }
    }
};

OnnxRuntimeEvaluator::OnnxRuntimeEvaluator(
    const std::string& model_path,
    OnnxRuntimeOptions options)
    : impl_(std::make_unique<Impl>(model_path, options)) {}

OnnxRuntimeEvaluator::~OnnxRuntimeEvaluator() = default;

bool OnnxRuntimeEvaluator::is_fp16_input() const noexcept {
    return impl_->node_is_fp16;
}

bool OnnxRuntimeEvaluator::is_cuda_enabled() const noexcept {
    return impl_->cuda_enabled;
}

const std::string& OnnxRuntimeEvaluator::model_path() const noexcept {
    return impl_->model_path;
}

void OnnxRuntimeEvaluator::evaluate_batch(
    const std::vector<EvalInput>& batch,
    std::vector<EvalOutput>& outputs) {
    if (batch.empty()) {
        outputs.clear();
        return;
    }

    std::lock_guard<std::mutex> lk(impl_->eval_mtx);

    const std::size_t b = batch.size();
    const int64_t bi = static_cast<int64_t>(b);
    constexpr std::size_t kNodeElems = kNumTokens * kNodeFeatDim;
    constexpr std::size_t kEdgeElems = kNumTokens * kNumTokens * kEdgeFeatDim;

    impl_->edge_buf.resize(b * kEdgeElems);
    impl_->king_buf.resize(b * 2);

    if (impl_->node_is_fp16) {
        impl_->node_f16_buf.resize(b * kNodeElems);
        for (std::size_t i = 0; i < b; ++i) {
            const float* src = batch[i].node_feat.data();
            uint16_t* dst = impl_->node_f16_buf.data() + i * kNodeElems;
            for (std::size_t j = 0; j < kNodeElems; ++j) {
                dst[j] = float_to_fp16(src[j]);
            }
            std::memcpy(
                impl_->edge_buf.data() + i * kEdgeElems,
                batch[i].edge_feat.data(),
                kEdgeElems);
            impl_->king_buf[i * 2 + 0] = batch[i].king_idx[0];
            impl_->king_buf[i * 2 + 1] = batch[i].king_idx[1];
        }
    } else {
        impl_->node_f32_buf.resize(b * kNodeElems);
        for (std::size_t i = 0; i < b; ++i) {
            std::memcpy(
                impl_->node_f32_buf.data() + i * kNodeElems,
                batch[i].node_feat.data(),
                kNodeElems * sizeof(float));
            std::memcpy(
                impl_->edge_buf.data() + i * kEdgeElems,
                batch[i].edge_feat.data(),
                kEdgeElems);
            impl_->king_buf[i * 2 + 0] = batch[i].king_idx[0];
            impl_->king_buf[i * 2 + 1] = batch[i].king_idx[1];
        }
    }

    const std::array<int64_t, 3> node_shape = {
        bi, static_cast<int64_t>(kNumTokens), static_cast<int64_t>(kNodeFeatDim)};
    const std::array<int64_t, 4> edge_shape = {
        bi, static_cast<int64_t>(kNumTokens), static_cast<int64_t>(kNumTokens),
        static_cast<int64_t>(kEdgeFeatDim)};
    const std::array<int64_t, 2> king_shape = {bi, 2};

    std::vector<Ort::Value> input_tensors;
    input_tensors.reserve(3);

    if (impl_->node_is_fp16) {
        input_tensors.push_back(Ort::Value::CreateTensor(
            impl_->mem_info,
            impl_->node_f16_buf.data(),
            impl_->node_f16_buf.size() * sizeof(uint16_t),
            node_shape.data(),
            node_shape.size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
    } else {
        input_tensors.push_back(Ort::Value::CreateTensor(
            impl_->mem_info,
            impl_->node_f32_buf.data(),
            impl_->node_f32_buf.size() * sizeof(float),
            node_shape.data(),
            node_shape.size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
    }

    input_tensors.push_back(Ort::Value::CreateTensor(
        impl_->mem_info,
        impl_->edge_buf.data(),
        impl_->edge_buf.size() * sizeof(uint8_t),
        edge_shape.data(),
        edge_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8));

    input_tensors.push_back(Ort::Value::CreateTensor(
        impl_->mem_info,
        impl_->king_buf.data(),
        impl_->king_buf.size() * sizeof(int64_t),
        king_shape.data(),
        king_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64));

    static constexpr const char* kInputNames[] = {"node_feat", "edge_feat", "king_idx"};
    static constexpr const char* kOutputNames[] = {"policy_logits", "value_dist"};

    auto output_tensors = impl_->session.Run(
        Ort::RunOptions{nullptr},
        kInputNames,
        input_tensors.data(),
        3,
        kOutputNames,
        2);

    const auto policy_type = output_tensors[0].GetTensorTypeAndShapeInfo().GetElementType();
    const auto value_type = output_tensors[1].GetTensorTypeAndShapeInfo().GetElementType();
    const bool out_policy_fp16 = (policy_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    const bool out_value_fp16 = (value_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

    outputs.resize(b);

    if (out_policy_fp16) {
        const uint16_t* p_raw = static_cast<const uint16_t*>(output_tensors[0].GetTensorRawData());
        for (std::size_t i = 0; i < b; ++i) {
            const uint16_t* row = p_raw + i * kPolicySize;
            for (std::size_t j = 0; j < kPolicySize; ++j) {
                outputs[i].policy_logits[j] = fp16_to_float(row[j]);
            }
        }
    } else {
        const float* p_raw = output_tensors[0].GetTensorData<float>();
        for (std::size_t i = 0; i < b; ++i) {
            std::memcpy(
                outputs[i].policy_logits.data(),
                p_raw + i * kPolicySize,
                kPolicySize * sizeof(float));
        }
    }

    std::array<float, kValueDistBins> raw_value_logits{};
    if (out_value_fp16) {
        const uint16_t* v_raw = static_cast<const uint16_t*>(output_tensors[1].GetTensorRawData());
        for (std::size_t i = 0; i < b; ++i) {
            const uint16_t* row = v_raw + i * kValueDistBins;
            for (std::size_t k = 0; k < kValueDistBins; ++k) {
                raw_value_logits[k] = fp16_to_float(row[k]);
            }
            outputs[i].value_dist = math::ValueDistribution::from_logits(raw_value_logits).probs;
        }
    } else {
        const float* v_raw = output_tensors[1].GetTensorData<float>();
        for (std::size_t i = 0; i < b; ++i) {
            std::memcpy(
                raw_value_logits.data(),
                v_raw + i * kValueDistBins,
                kValueDistBins * sizeof(float));
            outputs[i].value_dist = math::ValueDistribution::from_logits(raw_value_logits).probs;
        }
    }
}

} // namespace shogi
