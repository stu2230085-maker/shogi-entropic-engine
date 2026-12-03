"""Pure Python + NumPy Shogi SFEN parser, legal move generator, and feature encoder."""

from .feature_encoder import (
    EDGE_CHANNELS,
    HAND_PIECE_CHARS,
    HAND_PIECE_MAX_COUNTS,
    NODE_CHANNELS,
    NUM_BOARD_SQUARES,
    NUM_HAND_TYPES,
    NUM_TOKENS,
    POLICY_SIZE,
    ParsedPosition,
    encode_sfen,
    legal_moves_with_policy_ids,
    parse_sfen,
    policy_id_to_usi,
    usi_to_policy_id,
)

__all__ = [
    "EDGE_CHANNELS",
    "HAND_PIECE_CHARS",
    "HAND_PIECE_MAX_COUNTS",
    "NODE_CHANNELS",
    "NUM_BOARD_SQUARES",
    "NUM_HAND_TYPES",
    "NUM_TOKENS",
    "POLICY_SIZE",
    "ParsedPosition",
    "encode_sfen",
    "legal_moves_with_policy_ids",
    "parse_sfen",
    "policy_id_to_usi",
    "usi_to_policy_id",
]
