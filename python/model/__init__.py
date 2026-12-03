"""PyTorch 25.2M ShogiEntropicNet model package."""

from .layers import (
    AttentionPooling,
    DenseGATv2Block,
    RMSNorm,
    SmolgenModule,
    SmolgenTransformerBlock,
    SwiGLU,
)
from .network import (
    AuxHeads,
    ModelConfig,
    PolicyHead,
    ShogiEntropicCore,
    ShogiEntropicInferenceNet,
    ShogiEntropicNet,
    ShogiEntropicOutput,
    ValueDistributionHead,
    count_parameters,
)

__all__ = [
    "AttentionPooling",
    "AuxHeads",
    "DenseGATv2Block",
    "ModelConfig",
    "PolicyHead",
    "RMSNorm",
    "ShogiEntropicCore",
    "ShogiEntropicInferenceNet",
    "ShogiEntropicNet",
    "ShogiEntropicOutput",
    "SmolgenModule",
    "SmolgenTransformerBlock",
    "SwiGLU",
    "ValueDistributionHead",
    "count_parameters",
]
