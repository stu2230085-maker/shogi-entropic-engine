"""25.2M ShogiEntropicNet architecture and inference wrapper.

Follows `docs/architecture.md`:
- Fixed 95-token input: 81 board squares + 7 self hand + 7 opp hand.
- Input embedding: Linear(64 -> 384) + learnable positional embedding (1, 95, 384).
- Front-end: 3 layers of memory-efficient Dense GATv2 (d_g=16, d_model=384).
- Back-end: 8 layers of Pre-RMSNorm Transformer with layer-shared smolgen.
- Policy Head: hand-token gate fused into 81 board tokens -> 81 * 27 = 2187 logits.
- Value Distribution Head: [h_self_king, h_opp_king, board_pool, hand_pool] (1536) -> 512 -> 64 logits.
- Aux Heads (training only): aux_potential (B, 81, 2), aux_ply (B, 32).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    AttentionPooling,
    DenseGATv2Block,
    RMSNorm,
    SmolgenTransformerBlock,
)


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameter configuration for ShogiEntropicNet (default: 25.2M)."""

    num_board_tokens: int = 81
    num_hand_tokens: int = 14
    num_tokens: int = 95
    node_feat_dim: int = 64
    edge_feat_dim: int = 12
    d_model: int = 384
    num_heads: int = 12
    d_ff: int = 1024
    gat_layers: int = 3
    gat_edge_score_dim: int = 16
    transformer_layers: int = 8
    smolgen_compress_dim: int = 16
    smolgen_hidden_dim: int = 128
    policy_moves_per_sq: int = 27
    value_bins: int = 64
    value_hidden_dim: int = 512
    aux_potential_hidden_dim: int = 128
    aux_ply_bins: int = 32
    aux_ply_hidden_dim: int = 256
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_board_tokens + self.num_hand_tokens != self.num_tokens:
            raise ValueError(
                f"num_board_tokens ({self.num_board_tokens}) + "
                f"num_hand_tokens ({self.num_hand_tokens}) != num_tokens ({self.num_tokens})"
            )
        if self.value_bins != 64:
            raise ValueError(f"value_bins must be fixed to 64 per math_spec.md, got {self.value_bins}")


class ShogiEntropicOutput(NamedTuple):
    """Training forward output tuple for ShogiEntropicNet."""

    policy_logits: torch.Tensor  # (B, 2187)
    value_dist: torch.Tensor  # (B, 64) raw logits
    aux_potential: torch.Tensor  # (B, 81, 2)
    aux_ply: torch.Tensor  # (B, 32)


class PolicyHead(nn.Module):
    """Policy head with hand-token gating fused into the 81 board tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_board_tokens = config.num_board_tokens
        self.policy_size = config.num_board_tokens * config.policy_moves_per_sq

        self.hand_pool = AttentionPooling(config.d_model)
        self.hand_gate = nn.Linear(config.d_model, config.d_model * 2, bias=True)
        self.fc1 = nn.Linear(config.d_model, config.d_model, bias=True)
        self.fc2 = nn.Linear(config.d_model, config.policy_moves_per_sq, bias=True)

    def forward(self, board_h: torch.Tensor, hand_h: torch.Tensor) -> torch.Tensor:
        # board_h: (B, 81, D), hand_h: (B, 14, D)
        hand_summary = self.hand_pool(hand_h)  # (B, D)
        gate_shift = self.hand_gate(hand_summary).unsqueeze(1)  # (B, 1, 2*D)
        gate, shift = gate_shift.chunk(2, dim=-1)
        fused = board_h * torch.sigmoid(gate) + shift
        logits = self.fc2(F.silu(self.fc1(fused)))  # (B, 81, 27)
        return logits.reshape(-1, self.policy_size)


class ValueDistributionHead(nn.Module):
    """King-node connected 64-bin Value Distribution Head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.board_pool = AttentionPooling(config.d_model)
        self.hand_pool = AttentionPooling(config.d_model)
        self.fc1 = nn.Linear(config.d_model * 4, config.value_hidden_dim, bias=True)
        self.fc2 = nn.Linear(config.value_hidden_dim, config.value_bins, bias=True)

    def build_pooled_features(
        self,
        board_h: torch.Tensor,
        hand_h: torch.Tensor,
        king_idx: torch.Tensor,
    ) -> torch.Tensor:
        # Extract king token embeddings via ONNX-friendly torch.gather
        # king_idx: (B, 2) int64 in 0..80
        self_idx = king_idx[:, 0].reshape(-1, 1, 1).expand(-1, 1, self.d_model)
        opp_idx = king_idx[:, 1].reshape(-1, 1, 1).expand(-1, 1, self.d_model)

        h_self_king = torch.gather(board_h, dim=1, index=self_idx).squeeze(1)
        h_opp_king = torch.gather(board_h, dim=1, index=opp_idx).squeeze(1)
        h_board_pool = self.board_pool(board_h)
        h_hand_pool = self.hand_pool(hand_h)

        return torch.cat([h_self_king, h_opp_king, h_board_pool, h_hand_pool], dim=-1)

    def forward(
        self,
        board_h: torch.Tensor,
        hand_h: torch.Tensor,
        king_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.build_pooled_features(board_h, hand_h, king_idx)  # (B, 1536)
        value_dist = self.fc2(F.silu(self.fc1(pooled)))  # (B, 64)
        return value_dist, pooled


class AuxHeads(nn.Module):
    """Training-only auxiliary heads (potential + remaining ply distribution)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.potential_fc1 = nn.Linear(config.d_model, config.aux_potential_hidden_dim, bias=True)
        self.potential_fc2 = nn.Linear(config.aux_potential_hidden_dim, 2, bias=True)

        self.ply_fc1 = nn.Linear(config.d_model * 4, config.aux_ply_hidden_dim, bias=True)
        self.ply_fc2 = nn.Linear(config.aux_ply_hidden_dim, config.aux_ply_bins, bias=True)

    def forward(
        self,
        board_h: torch.Tensor,
        pooled_value_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aux_potential = self.potential_fc2(F.silu(self.potential_fc1(board_h)))  # (B, 81, 2)
        aux_ply = self.ply_fc2(F.silu(self.ply_fc1(pooled_value_feat)))  # (B, 32)
        return aux_potential, aux_ply


class ShogiEntropicCore(nn.Module):
    """Core inference backbone + Policy/Value heads (excludes training Aux Heads)."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        c = self.config

        # Input embedding: Node projection (64 -> 384) + learnable positional embedding (1, 95, 384)
        self.node_proj = nn.Linear(c.node_feat_dim, c.d_model, bias=True)
        self.pos_emb = nn.Parameter(torch.empty(1, c.num_tokens, c.d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        # Front-end: Dense GATv2 x 3 layers
        self.gat_blocks = nn.ModuleList(
            [
                DenseGATv2Block(
                    num_tokens=c.num_tokens,
                    d_model=c.d_model,
                    num_heads=c.num_heads,
                    edge_feat_dim=c.edge_feat_dim,
                    edge_score_dim=c.gat_edge_score_dim,
                    d_ff=c.d_ff,
                    norm_eps=c.norm_eps,
                )
                for _ in range(c.gat_layers)
            ]
        )

        # Shared smolgen projection across all Transformer layers: 128 -> 95 * 95 = 9025
        self.shared_smolgen_proj = nn.Linear(
            c.smolgen_hidden_dim, c.num_tokens * c.num_tokens, bias=False
        )

        # Back-end: Transformer with smolgen x 8 layers
        self.transformer_blocks = nn.ModuleList(
            [
                SmolgenTransformerBlock(
                    num_tokens=c.num_tokens,
                    d_model=c.d_model,
                    num_heads=c.num_heads,
                    d_ff=c.d_ff,
                    smolgen_compress_dim=c.smolgen_compress_dim,
                    smolgen_hidden_dim=c.smolgen_hidden_dim,
                    norm_eps=c.norm_eps,
                )
                for _ in range(c.transformer_layers)
            ]
        )

        self.final_norm = RMSNorm(c.d_model, eps=c.norm_eps)
        self.policy_head = PolicyHead(c)
        self.value_head = ValueDistributionHead(c)

    def forward_features(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        king_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Convert uint8 edge_feat to node_feat.dtype inside forward
        edge_f = edge_feat.to(dtype=node_feat.dtype)

        x = self.node_proj(node_feat) + self.pos_emb
        for block in self.gat_blocks:
            x = block(x, edge_f)
        for block in self.transformer_blocks:
            x = block(x, self.shared_smolgen_proj)

        x = self.final_norm(x)
        n_board = self.config.num_board_tokens
        board_h = x[:, :n_board, :]
        hand_h = x[:, n_board:, :]

        policy_logits = self.policy_head(board_h, hand_h)
        value_dist, pooled_value_feat = self.value_head(board_h, hand_h, king_idx)
        return policy_logits, value_dist, board_h, pooled_value_feat


class ShogiEntropicInferenceNet(nn.Module):
    """Inference-only model excluding Aux Heads, returning (policy_logits, value_dist)."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        core: ShogiEntropicCore | None = None,
    ) -> None:
        super().__init__()
        if core is not None:
            self.core = core
            self.config = core.config
        else:
            self.config = config if config is not None else ModelConfig()
            self.core = ShogiEntropicCore(self.config)

    @classmethod
    def from_training_model(cls, model: ShogiEntropicNet) -> ShogiEntropicInferenceNet:
        """Create an inference wrapper sharing weights with a training ShogiEntropicNet."""
        return cls(core=model.core)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        king_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        policy_logits, value_dist, _, _ = self.core.forward_features(
            node_feat, edge_feat, king_idx
        )
        return policy_logits, value_dist


class ShogiEntropicNet(nn.Module):
    """Full 25.2M training model including Policy, Value Distribution, and Aux Heads."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        self.core = ShogiEntropicCore(self.config)
        self.aux_heads = AuxHeads(self.config)

    def to_inference_net(self) -> ShogiEntropicInferenceNet:
        """Return an inference-only view sharing weights without Aux Heads."""
        return ShogiEntropicInferenceNet.from_training_model(self)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        king_idx: torch.Tensor,
    ) -> ShogiEntropicOutput:
        policy_logits, value_dist, board_h, pooled_value_feat = self.core.forward_features(
            node_feat, edge_feat, king_idx
        )
        aux_potential, aux_ply = self.aux_heads(board_h, pooled_value_feat)
        return ShogiEntropicOutput(
            policy_logits=policy_logits,
            value_dist=value_dist,
            aux_potential=aux_potential,
            aux_ply=aux_ply,
        )


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count total (or trainable-only) scalar parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())
