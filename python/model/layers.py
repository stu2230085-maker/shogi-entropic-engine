"""Core building blocks for the 25.2M ShogiEntropicNet architecture.

Implements:
- RMSNorm (explicit ONNX-friendly formulation)
- SwiGLU feed-forward network
- AttentionPooling for fixed-length token subsets
- Memory-efficient Dense GATv2 block (edge_score_dim d_g = 16, full d = 384 value)
- Smolgen dynamic attention bias generator with layer-shared projection
- Pre-RMSNorm Transformer block with smolgen
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (ONNX-friendly explicit ops)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class AttentionPooling(nn.Module):
    """Single-head attention pooling over a fixed token sequence (B, N, D) -> (B, D)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score_proj = nn.Linear(d_model, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.score_proj(x), dim=1)  # (B, N, 1)
        return (x * weights).sum(dim=1)  # (B, D)


class DenseGATv2Block(nn.Module):
    """Memory-efficient Dense GATv2 block with Pre-RMSNorm and SwiGLU FFN.

    Computes dynamic edge-conditioned attention over all 95 x 95 pairs:
        e_ij^(h) = a_h^T LeakyReLU(W_l^(h) x_i + W_r^(h) x_j + W_e^(h) E_ij)
    with compressed edge score dimension d_g = 16 per head (12 * 16 = 192),
    while aggregating full-dimension d_model = 384 value representations.
    """

    def __init__(
        self,
        num_tokens: int = 95,
        d_model: int = 384,
        num_heads: int = 12,
        edge_feat_dim: int = 12,
        edge_score_dim: int = 16,
        d_ff: int = 1024,
        norm_eps: float = 1e-6,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.num_tokens = num_tokens
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.edge_score_dim = edge_score_dim
        self.negative_slope = negative_slope

        attn_inner_dim = num_heads * edge_score_dim

        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.w_l = nn.Linear(d_model, attn_inner_dim, bias=False)
        self.w_r = nn.Linear(d_model, attn_inner_dim, bias=False)
        self.w_e = nn.Linear(edge_feat_dim, attn_inner_dim, bias=False)
        self.w_e_in = nn.Linear(edge_feat_dim, attn_inner_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, 1, 1, num_heads, edge_score_dim))
        nn.init.xavier_uniform_(self.attn_vec.view(num_heads, edge_score_dim))

        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def _attention(self, x: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        n = self.num_tokens
        h = self.num_heads
        d_g = self.edge_score_dim

        # (B, N, H, d_g)
        h_l = self.w_l(x).reshape(-1, n, 1, h, d_g)
        h_r = self.w_r(x).reshape(-1, 1, n, h, d_g)
        # Bidirectional edge features: outgoing E[i, j] + incoming E[j, i] -> (B, N, N, H, d_g)
        h_e = (self.w_e(edge_feat) + self.w_e_in(edge_feat.transpose(1, 2))).reshape(
            -1, n, n, h, d_g
        )

        act = F.leaky_relu(h_l + h_r + h_e, negative_slope=self.negative_slope)
        # (B, N, N, H) -> (B, H, N, N)
        logits = (act * self.attn_vec).sum(dim=-1).permute(0, 3, 1, 2)
        attn = F.softmax(logits, dim=-1)

        # Full d_model value aggregation: (B, H, N, head_dim)
        v = self.w_v(x).reshape(-1, n, h, self.head_dim).permute(0, 2, 1, 3)
        out = torch.matmul(attn, v)  # (B, H, N, head_dim)
        out = out.permute(0, 2, 1, 3).reshape(-1, n, self.d_model)
        return self.w_o(out)

    def forward(self, x: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        x = x + self._attention(self.norm1(x), edge_feat)
        x = x + self.ffn(self.norm2(x))
        return x


class SmolgenModule(nn.Module):
    """Per-layer smolgen module that generates dynamic (B, H, N, N) attention biases.

    Compresses 95 tokens (d_model -> compress_dim), flattens to (95 * compress_dim = 1520),
    projects to hidden_dim (128), expands to (H * hidden_dim), and applies the
    layer-shared projection W_shared (128 -> 95 * 95 = 9025).
    """

    def __init__(
        self,
        num_tokens: int = 95,
        d_model: int = 384,
        num_heads: int = 12,
        compress_dim: int = 16,
        hidden_dim: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.compress_dim = compress_dim
        self.hidden_dim = hidden_dim

        flat_dim = num_tokens * compress_dim
        self.compress = nn.Linear(d_model, compress_dim, bias=False)
        self.fc1 = nn.Linear(flat_dim, hidden_dim, bias=False)
        self.norm1 = RMSNorm(hidden_dim, eps=norm_eps)
        self.fc2 = nn.Linear(hidden_dim, num_heads * hidden_dim, bias=False)
        self.norm2 = RMSNorm(hidden_dim, eps=norm_eps)

    def forward(self, x: torch.Tensor, shared_proj: nn.Linear) -> torch.Tensor:
        # x: (B, N, d_model)
        z = self.compress(x).reshape(-1, self.num_tokens * self.compress_dim)
        z = self.norm1(F.silu(self.fc1(z)))
        z = self.fc2(z).reshape(-1, self.num_heads, self.hidden_dim)
        z = self.norm2(F.silu(z))
        # (B, H, N * N) -> (B, H, N, N)
        bias = shared_proj(z).reshape(-1, self.num_heads, self.num_tokens, self.num_tokens)
        return bias


class SmolgenTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with smolgen attention bias and SwiGLU FFN."""

    def __init__(
        self,
        num_tokens: int = 95,
        d_model: int = 384,
        num_heads: int = 12,
        d_ff: int = 1024,
        smolgen_compress_dim: int = 16,
        smolgen_hidden_dim: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.num_tokens = num_tokens
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.smolgen = SmolgenModule(
            num_tokens=num_tokens,
            d_model=d_model,
            num_heads=num_heads,
            compress_dim=smolgen_compress_dim,
            hidden_dim=smolgen_hidden_dim,
            norm_eps=norm_eps,
        )

        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def _attention(self, x: torch.Tensor, shared_smolgen_proj: nn.Linear) -> torch.Tensor:
        n = self.num_tokens
        h = self.num_heads
        d_h = self.head_dim

        q = self.w_q(x).reshape(-1, n, h, d_h).permute(0, 2, 1, 3)
        k = self.w_k(x).reshape(-1, n, h, d_h).permute(0, 2, 1, 3)
        v = self.w_v(x).reshape(-1, n, h, d_h).permute(0, 2, 1, 3)

        smolgen_bias = self.smolgen(x, shared_smolgen_proj)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + smolgen_bias
        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(-1, n, self.d_model)
        return self.w_o(out)

    def forward(self, x: torch.Tensor, shared_smolgen_proj: nn.Linear) -> torch.Tensor:
        x = x + self._attention(self.norm1(x), shared_smolgen_proj)
        x = x + self.ffn(self.norm2(x))
        return x
