"""ONNX export and ONNX Runtime verification for ShogiEntropicInferenceNet.

Exports the inference-only model (Aux Heads excluded) with dynamic batch size B:
Inputs:
  - node_feat: (B, 95, 64) float32 or float16
  - edge_feat: (B, 95, 95, 12) uint8
  - king_idx:  (B, 2) int64
Outputs:
  - policy_logits: (B, 2187) float32 or float16
  - value_dist:    (B, 64)   float32 or float16
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from model import (
    ModelConfig,
    ShogiEntropicInferenceNet,
    ShogiEntropicNet,
    count_parameters,
)

INPUT_NAMES = ["node_feat", "edge_feat", "king_idx"]
OUTPUT_NAMES = ["policy_logits", "value_dist"]
DYNAMIC_AXES = {
    "node_feat": {0: "batch_size"},
    "edge_feat": {0: "batch_size"},
    "king_idx": {0: "batch_size"},
    "policy_logits": {0: "batch_size"},
    "value_dist": {0: "batch_size"},
}


def make_dummy_inputs(
    batch_size: int,
    *,
    precision: str = "fp32",
    config: ModelConfig | None = None,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic dummy inputs matching docs/architecture.md tensor contract."""
    c = config if config is not None else ModelConfig()
    dtype = torch.float16 if precision == "fp16" else torch.float32

    gen = torch.Generator(device="cpu").manual_seed(seed)
    node_feat = torch.randn(
        (batch_size, c.num_tokens, c.node_feat_dim),
        generator=gen,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    edge_feat = torch.randint(
        0,
        2,
        (batch_size, c.num_tokens, c.num_tokens, c.edge_feat_dim),
        generator=gen,
        dtype=torch.uint8,
    ).to(device=device)
    king_idx = torch.randint(
        0,
        c.num_board_tokens,
        (batch_size, 2),
        generator=gen,
        dtype=torch.int64,
    ).to(device=device)
    return node_feat, edge_feat, king_idx


def _prepare_inference_model(
    model: ShogiEntropicNet | ShogiEntropicInferenceNet | None,
    precision: str,
) -> ShogiEntropicInferenceNet:
    if model is None:
        inf_model = ShogiEntropicInferenceNet()
    elif isinstance(model, ShogiEntropicNet):
        inf_model = model.to_inference_net()
    elif isinstance(model, ShogiEntropicInferenceNet):
        inf_model = model
    else:
        raise TypeError(f"Unsupported model type: {type(model).__name__}")

    inf_model = inf_model.to(device="cpu")
    if precision == "fp16":
        inf_model = inf_model.half()
    elif precision == "fp32":
        inf_model = inf_model.float()
    else:
        raise ValueError(f"Unsupported precision '{precision}'. Expected 'fp32' or 'fp16'.")

    inf_model.eval()
    return inf_model


def verify_onnx_export(
    onnx_path: str | Path,
    model: ShogiEntropicNet | ShogiEntropicInferenceNet,
    *,
    batch_sizes: Sequence[int] = (1, 4),
    precision: str = "fp32",
    atol: float | None = None,
) -> dict[int, tuple[float, float]]:
    """Verify ONNX model outputs against PyTorch using onnxruntime.

    Returns:
        Mapping from batch_size to (max_abs_diff_policy, max_abs_diff_value).
    """
    import onnxruntime as ort

    if atol is None:
        atol = 1e-4 if precision == "fp32" else 1e-2

    inf_model = _prepare_inference_model(model, precision=precision)
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    diffs: dict[int, tuple[float, float]] = {}
    for b in batch_sizes:
        node_feat, edge_feat, king_idx = make_dummy_inputs(
            b,
            precision=precision,
            config=inf_model.config,
            seed=100 + b,
        )
        with torch.no_grad():
            pt_policy, pt_value = inf_model(node_feat, edge_feat, king_idx)

        ort_inputs = {
            "node_feat": node_feat.cpu().numpy(),
            "edge_feat": edge_feat.cpu().numpy(),
            "king_idx": king_idx.cpu().numpy(),
        }
        ort_policy, ort_value = session.run(OUTPUT_NAMES, ort_inputs)

        pt_policy_np = pt_policy.cpu().numpy().astype(np.float32)
        pt_value_np = pt_value.cpu().numpy().astype(np.float32)
        ort_policy_np = np.asarray(ort_policy, dtype=np.float32)
        ort_value_np = np.asarray(ort_value, dtype=np.float32)

        if ort_policy_np.shape != pt_policy_np.shape:
            raise AssertionError(
                f"policy_logits shape mismatch for B={b}: "
                f"ORT {ort_policy_np.shape} vs PyTorch {pt_policy_np.shape}"
            )
        if ort_value_np.shape != pt_value_np.shape:
            raise AssertionError(
                f"value_dist shape mismatch for B={b}: "
                f"ORT {ort_value_np.shape} vs PyTorch {pt_value_np.shape}"
            )

        max_diff_policy = float(np.max(np.abs(pt_policy_np - ort_policy_np)))
        max_diff_value = float(np.max(np.abs(pt_value_np - ort_value_np)))
        diffs[b] = (max_diff_policy, max_diff_value)

        if not np.allclose(pt_policy_np, ort_policy_np, atol=atol, rtol=1e-4):
            raise AssertionError(
                f"policy_logits numerical mismatch for B={b}: "
                f"max_abs_diff={max_diff_policy:.6e} > atol={atol:.6e}"
            )
        if not np.allclose(pt_value_np, ort_value_np, atol=atol, rtol=1e-4):
            raise AssertionError(
                f"value_dist numerical mismatch for B={b}: "
                f"max_abs_diff={max_diff_value:.6e} > atol={atol:.6e}"
            )

    return diffs


def export_to_onnx(
    output_path: str | Path,
    model: ShogiEntropicNet | ShogiEntropicInferenceNet | None = None,
    *,
    precision: str = "fp32",
    opset: int = 17,
    verify: bool = False,
    verify_batch_sizes: Sequence[int] = (1, 4),
    atol: float | None = None,
) -> Path:
    """Export ShogiEntropicInferenceNet (no Aux Heads) to ONNX with dynamic batch size."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inf_model = _prepare_inference_model(model, precision=precision)
    dummy_inputs = make_dummy_inputs(
        batch_size=2,
        precision=precision,
        config=inf_model.config,
        seed=0,
    )

    export_kwargs: dict[str, object] = {
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "dynamic_axes": DYNAMIC_AXES,
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # Force legacy TorchScript exporter on PyTorch >=2.5 so dynamic_axes works
    # reliably without requiring onnxscript.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            inf_model,
            dummy_inputs,
            str(out_path),
            **export_kwargs,
        )

    if verify:
        verify_onnx_export(
            out_path,
            inf_model,
            batch_sizes=verify_batch_sizes,
            precision=precision,
            atol=atol,
        )

    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export 25.2M ShogiEntropicNet inference model to ONNX."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .onnx file path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional PyTorch state_dict checkpoint (.pt/.pth) to load before export.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16"],
        default="fp32",
        help="Export precision for node_feat and model weights (default: fp32).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run ONNX Runtime verification against PyTorch for B=1 and B=4.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    net = ShogiEntropicNet()
    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state_dict)

    inf_net = net.to_inference_net()
    print(
        f"Exporting ShogiEntropicInferenceNet "
        f"({count_parameters(inf_net) / 1e6:.2f}M params, precision={args.precision}, opset={args.opset}) "
        f"-> {args.output}"
    )

    out_path = export_to_onnx(
        output_path=args.output,
        model=inf_net,
        precision=args.precision,
        opset=args.opset,
        verify=False,
    )

    if args.verify:
        diffs = verify_onnx_export(
            out_path,
            inf_net,
            batch_sizes=(1, 4),
            precision=args.precision,
        )
        for b, (p_diff, v_diff) in diffs.items():
            print(
                f"Verified B={b}: max_abs_diff policy={p_diff:.3e}, value_dist={v_diff:.3e}"
            )


if __name__ == "__main__":
    main()
