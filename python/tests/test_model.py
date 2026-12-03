"""Unit tests for the 25.2M ShogiEntropicNet model and ONNX export."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from export_onnx import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    export_to_onnx,
    make_dummy_inputs,
    verify_onnx_export,
)
from model import (
    ShogiEntropicInferenceNet,
    ShogiEntropicNet,
    count_parameters,
)


@pytest.fixture(scope="module")
def training_model() -> ShogiEntropicNet:
    torch.manual_seed(0)
    model = ShogiEntropicNet()
    model.eval()
    return model


def test_parameter_counts(training_model: ShogiEntropicNet) -> None:
    train_params = count_parameters(training_model)
    inf_model = training_model.to_inference_net()
    inf_params = count_parameters(inf_model)
    aux_params = count_parameters(training_model.aux_heads)

    assert 24_500_000 <= train_params <= 26_000_000, (
        f"Training param count {train_params:,} outside [24.5M, 26.0M]"
    )
    assert 24_000_000 <= inf_params <= 25_500_000, (
        f"Inference param count {inf_params:,} outside [24.0M, 25.5M]"
    )
    assert train_params == inf_params + aux_params
    assert aux_params > 400_000


@pytest.mark.parametrize("batch_size", [1, 4])
def test_forward_shapes_training_and_inference(
    training_model: ShogiEntropicNet,
    batch_size: int,
) -> None:
    node_feat, edge_feat, king_idx = make_dummy_inputs(batch_size, seed=batch_size)
    assert node_feat.dtype == torch.float32
    assert edge_feat.dtype == torch.uint8
    assert king_idx.dtype == torch.int64

    inf_model = training_model.to_inference_net()

    with torch.no_grad():
        train_out = training_model(node_feat, edge_feat, king_idx)
        inf_policy, inf_value = inf_model(node_feat, edge_feat, king_idx)

    assert train_out.policy_logits.shape == (batch_size, 2187)
    assert train_out.value_dist.shape == (batch_size, 64)
    assert train_out.aux_potential.shape == (batch_size, 81, 2)
    assert train_out.aux_ply.shape == (batch_size, 32)

    assert inf_policy.shape == (batch_size, 2187)
    assert inf_value.shape == (batch_size, 64)

    for tensor in (
        train_out.policy_logits,
        train_out.value_dist,
        train_out.aux_potential,
        train_out.aux_ply,
    ):
        assert torch.isfinite(tensor).all()

    assert torch.equal(train_out.policy_logits, inf_policy)
    assert torch.equal(train_out.value_dist, inf_value)


def test_king_idx_affects_value_head(training_model: ShogiEntropicNet) -> None:
    node_feat, edge_feat, _ = make_dummy_inputs(batch_size=1, seed=7)
    king_idx_a = torch.tensor([[4, 76]], dtype=torch.int64)
    king_idx_b = torch.tensor([[40, 12]], dtype=torch.int64)

    inf_model = training_model.to_inference_net()
    with torch.no_grad():
        pol_a, val_a = inf_model(node_feat, edge_feat, king_idx_a)
        pol_b, val_b = inf_model(node_feat, edge_feat, king_idx_b)

    assert torch.equal(pol_a, pol_b)
    assert not torch.allclose(val_a, val_b)


def test_onnx_export_and_ort_verification(
    training_model: ShogiEntropicNet,
    tmp_path: Path,
) -> None:
    ort = pytest.importorskip("onnxruntime")

    onnx_path = tmp_path / "shogi_entropic_fp32.onnx"
    inf_model: ShogiEntropicInferenceNet = training_model.to_inference_net()

    export_to_onnx(
        output_path=onnx_path,
        model=inf_model,
        precision="fp32",
        opset=17,
        verify=False,
    )
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [inp.name for inp in session.get_inputs()] == INPUT_NAMES
    assert [out.name for out in session.get_outputs()] == OUTPUT_NAMES

    diffs = verify_onnx_export(
        onnx_path=onnx_path,
        model=inf_model,
        batch_sizes=(1, 4),
        precision="fp32",
        atol=1e-4,
    )
    assert set(diffs.keys()) == {1, 4}
    for b, (policy_diff, value_diff) in diffs.items():
        assert policy_diff < 1e-4, f"B={b} policy diff {policy_diff} >= 1e-4"
        assert value_diff < 1e-4, f"B={b} value diff {value_diff} >= 1e-4"


def test_gatv2_bidirectional_edges_affect_output() -> None:
    from model.layers import DenseGATv2Block

    torch.manual_seed(11)
    block = DenseGATv2Block()
    block.eval()

    x = torch.randn(1, 95, 384)
    edge_a = torch.zeros(1, 95, 95, 12)
    edge_b = edge_a.clone()
    # Flip an incoming edge targeting node 76 from node 10: E[10, 76]
    edge_b[0, 10, 76, 1] = 1.0

    with torch.no_grad():
        out_a = block(x, edge_a)
        out_b = block(x, edge_b)

    # Node 76 must see the incoming edge immediately in a single block via w_e_in
    assert not torch.allclose(out_a[:, 76, :], out_b[:, 76, :])
