"""Independent Python feature encoder tests & C++ cross-consistency suite (Issue #5).

Verifies:
1. Pure Python + NumPy encoder shapes, dtypes, channel invariants, Policy ID
   injectivity, round-trip inversion, mirror symmetry, and Shogi rules
   (Nifu, dead-end drops, forced promotions, pins, double check, Uchifuzume,
   Matsuri, and 593-move position).
2. Bit-for-bit cross-consistency against the C++17 ``shogi_feature_dump`` binary
   across >= 22 diverse SFENs (``node_feat``, ``edge_feat``, ``king_idx``, and
   exact ``(usi, policy_id)`` legal move sets).
3. End-to-end tensor contract smoke check with ``ShogiEntropicInferenceNet``.
"""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from data.feature_encoder import (
    EDGE_CHANNELS,
    NODE_CHANNELS,
    NUM_TOKENS,
    POLICY_SIZE,
    encode_sfen,
    legal_moves_with_policy_ids,
    parse_sfen,
    policy_id_to_usi,
    usi_to_policy_id,
)

# ---------------------------------------------------------------------------
# Diverse SFEN corpus (>= 22 positions covering all Shogi & encoder edge cases)
# ---------------------------------------------------------------------------
TEST_SFENS: list[tuple[str, str]] = [
    (
        "startpos_black",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    ),
    (
        "after_7g7f_white",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
    ),
    (
        "both_hands_many_pawns_black",
        "4k4/9/4p4/9/9/9/4P4/9/4K4 b 9P2L2N2S2GBR6p2l2n2s2gbr 45",
    ),
    (
        "both_hands_many_pawns_white",
        "4k4/9/4p4/9/9/9/4P4/9/4K4 w 9P2L2N2S2GBR6p2l2n2s2gbr 46",
    ),
    (
        "all_promoted_pieces_black",
        "4k4/+p+l+n+s+b+r3/9/9/9/9/9/3+R+B+S+N+L+P/4K4 b - 120",
    ),
    (
        "all_promoted_pieces_white",
        "4k4/+p+l+n+s+b+r3/9/9/9/9/9/3+R+B+S+N+L+P/4K4 w - 121",
    ),
    (
        "single_check_black",
        "4k4/9/9/9/4r4/9/9/9/4K4 b PGS 30",
    ),
    (
        "single_check_white",
        "4k4/9/9/7B1/9/9/9/9/4K4 w pgs 31",
    ),
    (
        "double_check_black",
        "4k4/9/9/9/4r4/9/3n5/9/4K4 b PGS 40",
    ),
    (
        "double_check_white",
        "4k4/9/9/7B1/4R4/9/9/9/4K4 w pgs 41",
    ),
    (
        "pins_black",
        "4l3k/9/9/4G2b1/6N2/9/r1S1K4/9/9 b - 55",
    ),
    (
        "pins_white",
        "9/9/4k1s1R/9/2n6/1B2g4/9/9/K3L4 w - 56",
    ),
    (
        "xray_sliders_unpromoted_black",
        "l3k3l/g1r3b1g/S1P2p2S/9/1s1n1N1s1/9/G2P2p1G/1B3R3/L3K3L b - 60",
    ),
    (
        "xray_sliders_promoted_white",
        "l3k3l/g1+r3+b1g/S1P2p2S/9/1s1n1N1s1/9/G2P2p1G/1+B3+R3/L3K3L w - 61",
    ),
    (
        "uchifuzume_black",
        "7lk/7l1/8G/9/9/9/9/9/4K4 b P 70",
    ),
    (
        "uchifuzume_white",
        "4k4/9/9/9/9/9/g8/1L7/KL7 w p 71",
    ),
    (
        "uchifuzume_pinned_capturer_black",
        "7lk/7g1/8G/5B3/9/9/9/9/4K4 b P 72",
    ),
    (
        "non_uchifuzume_escape_black",
        "7lk/9/8L/9/9/9/9/9/4K4 b P 73",
    ),
    (
        "non_uchifuzume_capture_black",
        "7lk/7g1/8G/9/9/9/9/9/4K4 b P 74",
    ),
    (
        "nifu_deadend_forced_promo_black",
        "4k4/1P1L5/2N3+P2/9/P1P1P4/9/9/9/4K4 b PLN 80",
    ),
    (
        "nifu_deadend_forced_promo_white",
        "4k4/9/9/9/4p1p1p/9/2+p3n2/5l1p1/4K4 w pln 81",
    ),
    (
        "matsuri_position",
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    ),
    (
        "max_593_moves_position",
        "R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1",
    ),
    (
        "high_ply_over_256",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 350",
    ),
    (
        "mirror_pair_black",
        "l2gk2nl/1r4s2/p1pp1p1pp/4p1p2/2B4P1/2P3P2/PP1PPP2P/1S3R3/LN1GK2NL b Gb2p 42",
    ),
    (
        "mirror_pair_white",
        "ln2kg1nl/3r3s1/p2ppp1pp/2p3p2/1p4b2/2P1P4/PP1P1PP1P/2S4R1/LN2KG2L w gB2P 42",
    ),
    (
        "single_king_missing_opp_black",
        "9/9/9/9/4R4/9/9/9/4K4 b - 1",
    ),
]

assert len(TEST_SFENS) >= 22


# ---------------------------------------------------------------------------
# Binary reader for C++ shogi_feature_dump CLI
# ---------------------------------------------------------------------------
def _find_cpp_dump_binary() -> Path:
    env_path = os.environ.get("SHOGI_FEATURE_DUMP_BIN")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "build" / "shogi_feature_dump"


def _run_cpp_feature_dump(
    bin_path: Path,
    sfens: list[str],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int]]]]:
    """Invoke ``shogi_feature_dump`` with SFENs on stdin and parse binary output."""
    stdin_payload = ("\n".join(sfens) + "\n").encode("ascii")
    proc = subprocess.run(
        [str(bin_path)],
        input=stdin_payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    buf = memoryview(proc.stdout)
    offset = 0
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int]]]] = []

    node_bytes = NUM_TOKENS * NODE_CHANNELS * 4
    edge_bytes = NUM_TOKENS * NUM_TOKENS * EDGE_CHANNELS
    king_bytes = 2 * 8

    for idx, sfen in enumerate(sfens):
        (ok,) = struct.unpack_from("<B", buf, offset)
        offset += 1
        assert ok == 1, f"C++ shogi_feature_dump failed to parse SFEN #{idx}: {sfen!r}"

        node_feat = (
            np.frombuffer(buf[offset : offset + node_bytes], dtype="<f4")
            .reshape((NUM_TOKENS, NODE_CHANNELS))
            .copy()
        )
        offset += node_bytes

        edge_feat = (
            np.frombuffer(buf[offset : offset + edge_bytes], dtype=np.uint8)
            .reshape((NUM_TOKENS, NUM_TOKENS, EDGE_CHANNELS))
            .copy()
        )
        offset += edge_bytes

        king_idx = (
            np.frombuffer(buf[offset : offset + king_bytes], dtype="<i8")
            .reshape((2,))
            .copy()
        )
        offset += king_bytes

        (num_moves,) = struct.unpack_from("<I", buf, offset)
        offset += 4

        moves: list[tuple[str, int]] = []
        for _ in range(num_moves):
            policy_id, usi_len = struct.unpack_from("<iB", buf, offset)
            offset += 5
            usi = bytes(buf[offset : offset + usi_len]).decode("ascii")
            offset += usi_len
            moves.append((usi, policy_id))

        results.append((node_feat, edge_feat, king_idx, moves))

    assert offset == len(buf), f"Trailing {len(buf) - offset} unread bytes from C++ dump"
    return results


# ---------------------------------------------------------------------------
# Pure Python encoder & Shogi rule tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,sfen", TEST_SFENS, ids=[x[0] for x in TEST_SFENS])
def test_python_encoder_shapes_dtypes_and_policy_roundtrip(
    name: str,
    sfen: str,
) -> None:
    node_feat, edge_feat, king_idx = encode_sfen(sfen)

    assert node_feat.shape == (NUM_TOKENS, NODE_CHANNELS)
    assert node_feat.dtype == np.float32
    assert np.isfinite(node_feat).all()
    # Reserved padding channels 52..63 must be strictly zero
    assert np.all(node_feat[:, 52:] == 0.0)

    assert edge_feat.shape == (NUM_TOKENS, NUM_TOKENS, EDGE_CHANNELS)
    assert edge_feat.dtype == np.uint8
    assert set(np.unique(edge_feat).tolist()).issubset({0, 1})

    assert king_idx.shape == (2,)
    assert king_idx.dtype == np.int64
    assert 0 <= king_idx[0] < 81 and 0 <= king_idx[1] < 81

    # Policy injectivity & round-trip inversion for every legal move
    pos = parse_sfen(sfen)
    moves = legal_moves_with_policy_ids(sfen)
    seen_pids: set[int] = set()
    for usi, pid in moves:
        assert 0 <= pid < POLICY_SIZE
        assert pid not in seen_pids, f"Duplicate policy_id {pid} in {name}"
        seen_pids.add(pid)
        assert usi_to_policy_id(usi, pos.side_to_move) == pid
        assert policy_id_to_usi(pid, sfen) == usi


def test_known_move_counts_and_special_rules() -> None:
    sfen_map = dict(TEST_SFENS)

    # Startpos & after 7g7f both have 30 legal moves
    assert len(legal_moves_with_policy_ids(sfen_map["startpos_black"])) == 30
    assert len(legal_moves_with_policy_ids(sfen_map["after_7g7f_white"])) == 30

    # Famous 593-move position
    assert len(legal_moves_with_policy_ids(sfen_map["max_593_moves_position"])) == 593

    # Uchifuzume: P*1b must be illegal in Black uchifuzume & pinned-capturer uchifuzume
    for key in ("uchifuzume_black", "uchifuzume_pinned_capturer_black"):
        usis = {u for u, _ in legal_moves_with_policy_ids(sfen_map[key])}
        assert "P*1b" not in usis
        # And ch 4 in edge_feat must also exclude 1b (sq = 1*9 + 8 = 17)
        _, edge_feat, _ = encode_sfen(sfen_map[key])
        assert edge_feat[81, 17, 4] == 0

    # White Uchifuzume: P*9h must be illegal
    usis_w = {u for u, _ in legal_moves_with_policy_ids(sfen_map["uchifuzume_white"])}
    assert "P*9h" not in usis_w

    # Non-Uchifuzume pawn drop checks: P*1b MUST be legal
    for key in ("non_uchifuzume_escape_black", "non_uchifuzume_capture_black"):
        usis = {u for u, _ in legal_moves_with_policy_ids(sfen_map[key])}
        assert "P*1b" in usis
        _, edge_feat, _ = encode_sfen(sfen_map[key])
        assert edge_feat[81, 17, 4] == 1

    # High ply clamping (> 256 -> 1.0)
    node_high, _, _ = encode_sfen(sfen_map["high_ply_over_256"])
    assert np.all(node_high[:, 48] == np.float32(1.0))

    # Double check flags (ch 46 and ch 47)
    for key in ("double_check_black", "double_check_white"):
        nf, _, _ = encode_sfen(sfen_map[key])
        assert np.all(nf[:, 46] == np.float32(1.0))
        assert np.all(nf[:, 47] == np.float32(1.0))

    # Single check flags (ch 46 == 1, ch 47 == 0)
    for key in ("single_check_black", "single_check_white"):
        nf, _, _ = encode_sfen(sfen_map[key])
        assert np.all(nf[:, 46] == np.float32(1.0))
        assert np.all(nf[:, 47] == np.float32(0.0))


def test_mirror_symmetry_180_degree_color_flip() -> None:
    sfen_map = dict(TEST_SFENS)
    nf_b, ef_b, ki_b = encode_sfen(sfen_map["mirror_pair_black"])
    nf_w, ef_w, ki_w = encode_sfen(sfen_map["mirror_pair_white"])

    # Channel 49 is original side-to-move (1.0 for Black, 0.0 for White)
    assert np.all(nf_b[:, 49] == np.float32(1.0))
    assert np.all(nf_w[:, 49] == np.float32(0.0))

    # Every other channel of node_feat, all of edge_feat, and king_idx must be identical
    nf_w_patched = nf_w.copy()
    nf_w_patched[:, 49] = np.float32(1.0)
    assert np.array_equal(nf_b, nf_w_patched)
    assert np.array_equal(ef_b, ef_w)
    assert np.array_equal(ki_b, ki_w)

    # Legal policy IDs must be identical sets under 180-degree color flip
    pids_b = {pid for _, pid in legal_moves_with_policy_ids(sfen_map["mirror_pair_black"])}
    pids_w = {pid for _, pid in legal_moves_with_policy_ids(sfen_map["mirror_pair_white"])}
    assert pids_b == pids_w


# ---------------------------------------------------------------------------
# C++ <-> Python bit-for-bit cross-consistency test
# ---------------------------------------------------------------------------
def test_cpp_python_cross_consistency() -> None:
    bin_path = _find_cpp_dump_binary()
    if not bin_path.exists():
        pytest.skip(
            f"C++ dump binary not found at {bin_path}; build `shogi_feature_dump` "
            "or set SHOGI_FEATURE_DUMP_BIN to run C++ <-> Python cross-consistency."
        )

    sfens = [sfen for _, sfen in TEST_SFENS]
    cpp_records = _run_cpp_feature_dump(bin_path, sfens)
    assert len(cpp_records) == len(TEST_SFENS)

    for (name, sfen), (cpp_nf, cpp_ef, cpp_ki, cpp_moves) in zip(
        TEST_SFENS, cpp_records, strict=True
    ):
        py_nf, py_ef, py_ki = encode_sfen(sfen)
        py_moves = legal_moves_with_policy_ids(sfen)

        assert np.array_equal(py_nf, cpp_nf), (
            f"[{name}] node_feat mismatch: max abs diff = "
            f"{float(np.max(np.abs(py_nf - cpp_nf)))}, "
            f"first diff idx = {np.argwhere(py_nf != cpp_nf)[0].tolist()}"
        )
        assert np.array_equal(py_ef, cpp_ef), (
            f"[{name}] edge_feat mismatch: diff count = {int(np.sum(py_ef != cpp_ef))}, "
            f"first diff idx = {np.argwhere(py_ef != cpp_ef)[0].tolist()}"
        )
        assert np.array_equal(py_ki, cpp_ki), (
            f"[{name}] king_idx mismatch: py={py_ki.tolist()} vs cpp={cpp_ki.tolist()}"
        )

        py_set = set(py_moves)
        cpp_set = set(cpp_moves)
        assert len(py_moves) == len(py_set), f"[{name}] duplicate Python legal moves"
        assert len(cpp_moves) == len(cpp_set), f"[{name}] duplicate C++ legal moves"
        assert py_set == cpp_set, (
            f"[{name}] legal move set mismatch: "
            f"only_in_py={sorted(py_set - cpp_set)[:10]}, "
            f"only_in_cpp={sorted(cpp_set - py_set)[:10]}"
        )


# ---------------------------------------------------------------------------
# End-to-end tensor contract smoke check with ShogiEntropicInferenceNet
# ---------------------------------------------------------------------------
def test_inference_net_accepts_encoded_tensors() -> None:
    torch = pytest.importorskip("torch")
    from model import ShogiEntropicNet

    batch_sfens = [
        TEST_SFENS[0][1],  # startpos_black
        TEST_SFENS[1][1],  # after_7g7f_white
        TEST_SFENS[21][1],  # matsuri_position
        TEST_SFENS[-1][1],  # single_king_missing_opp_black
    ]
    encoded = [encode_sfen(s) for s in batch_sfens]
    node_batch = torch.from_numpy(np.stack([e[0] for e in encoded], axis=0))
    edge_batch = torch.from_numpy(np.stack([e[1] for e in encoded], axis=0))
    king_batch = torch.from_numpy(np.stack([e[2] for e in encoded], axis=0))

    assert node_batch.shape == (4, NUM_TOKENS, NODE_CHANNELS)
    assert node_batch.dtype == torch.float32
    assert edge_batch.shape == (4, NUM_TOKENS, NUM_TOKENS, EDGE_CHANNELS)
    assert edge_batch.dtype == torch.uint8
    assert king_batch.shape == (4, 2)
    assert king_batch.dtype == torch.int64

    torch.manual_seed(0)
    inf_net = ShogiEntropicNet().to_inference_net()
    inf_net.eval()

    with torch.no_grad():
        policy_logits, value_dist = inf_net(node_batch, edge_batch, king_batch)

    assert policy_logits.shape == (4, POLICY_SIZE)
    assert value_dist.shape == (4, 64)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value_dist).all()
