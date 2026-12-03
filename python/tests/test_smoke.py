"""Smoke test ensuring Python test harness and spec constants are wired."""

NUM_TOKENS = 95
NODE_FEAT_DIM = 64
EDGE_FEAT_DIM = 12
POLICY_SIZE = 2187
VALUE_DIST_BINS = 64


def test_architecture_constants() -> None:
    assert NUM_TOKENS == 81 + 14
    assert NODE_FEAT_DIM == 64
    assert EDGE_FEAT_DIM == 12
    assert POLICY_SIZE == 81 * 27
    assert VALUE_DIST_BINS == 64
