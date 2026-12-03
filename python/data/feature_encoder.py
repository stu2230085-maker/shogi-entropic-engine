"""Pure Python + NumPy independent Shogi feature encoder and legal move generator.

Strictly implements the tensor contract and Policy ID encoding defined in
``docs/architecture.md`` (Sections 1, 2.1.1, 2.1.2, and 2.2.1) with zero
external Shogi library dependencies (only Python stdlib + NumPy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# Tensor contract constants (docs/architecture.md Section 1 & 2)
# ---------------------------------------------------------------------------
NUM_BOARD_SQUARES: Final[int] = 81
NUM_HAND_TYPES: Final[int] = 7
NUM_TOKENS: Final[int] = 95  # 81 board + 7 self hand + 7 opp hand
NODE_CHANNELS: Final[int] = 64
EDGE_CHANNELS: Final[int] = 12
POLICY_SIZE: Final[int] = 2187  # 81 * 27

# Piece type encoding (1..14) matching node_feat channels 1..14 (self) and 15..28 (opp)
EMPTY: Final[int] = 0
PAWN: Final[int] = 1
LANCE: Final[int] = 2
KNIGHT: Final[int] = 3
SILVER: Final[int] = 4
GOLD: Final[int] = 5
BISHOP: Final[int] = 6
ROOK: Final[int] = 7
KING: Final[int] = 8
PRO_PAWN: Final[int] = 9
PRO_LANCE: Final[int] = 10
PRO_KNIGHT: Final[int] = 11
PRO_SILVER: Final[int] = 12
HORSE: Final[int] = 13
DRAGON: Final[int] = 14

OPP_OFFSET: Final[int] = 14

HAND_PIECE_CHARS: Final[tuple[str, ...]] = ("P", "L", "N", "S", "G", "B", "R")
HAND_PIECE_MAX_COUNTS: Final[tuple[int, ...]] = (18, 4, 4, 4, 4, 2, 2)
_HAND_CHAR_TO_HP: Final[dict[str, int]] = {c: i for i, c in enumerate(HAND_PIECE_CHARS)}

_SFEN_UNPROMOTED_TO_PT: Final[dict[str, int]] = {
    "P": PAWN,
    "L": LANCE,
    "N": KNIGHT,
    "S": SILVER,
    "G": GOLD,
    "B": BISHOP,
    "R": ROOK,
    "K": KING,
}

_SFEN_PROMOTED_TO_PT: Final[dict[str, int]] = {
    "P": PRO_PAWN,
    "L": PRO_LANCE,
    "N": PRO_KNIGHT,
    "S": PRO_SILVER,
    "B": HORSE,
    "R": DRAGON,
}

_PROMOTABLE_TO_PROMOTED: Final[dict[int, int]] = {
    PAWN: PRO_PAWN,
    LANCE: PRO_LANCE,
    KNIGHT: PRO_KNIGHT,
    SILVER: PRO_SILVER,
    BISHOP: HORSE,
    ROOK: DRAGON,
}

# Step deltas (dc, dr) in normalized board coordinates:
# col: 0 (9-file) .. 8 (1-file), rank: 0 (1-rank / 'a') .. 8 (9-rank / 'i').
# Self moves upward (dr < 0); Opp moves downward (dr > 0).
_GOLD_DELTAS_SELF: Final[tuple[tuple[int, int], ...]] = (
    (-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1),
)
_GOLD_DELTAS_OPP: Final[tuple[tuple[int, int], ...]] = (
    (-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0), (0, -1),
)
_SILVER_DELTAS_SELF: Final[tuple[tuple[int, int], ...]] = (
    (-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1),
)
_SILVER_DELTAS_OPP: Final[tuple[tuple[int, int], ...]] = (
    (-1, 1), (0, 1), (1, 1), (-1, -1), (1, -1),
)
_KING_DELTAS: Final[tuple[tuple[int, int], ...]] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
_ORTHO_DIRS: Final[tuple[tuple[int, int], ...]] = ((0, -1), (0, 1), (-1, 0), (1, 0))
_DIAG_DIRS: Final[tuple[tuple[int, int], ...]] = ((-1, -1), (1, -1), (-1, 1), (1, 1))

_STEP_DELTAS_SELF: Final[dict[int, tuple[tuple[int, int], ...]]] = {
    PAWN: ((0, -1),),
    KNIGHT: ((-1, -2), (1, -2)),
    SILVER: _SILVER_DELTAS_SELF,
    GOLD: _GOLD_DELTAS_SELF,
    KING: _KING_DELTAS,
    PRO_PAWN: _GOLD_DELTAS_SELF,
    PRO_LANCE: _GOLD_DELTAS_SELF,
    PRO_KNIGHT: _GOLD_DELTAS_SELF,
    PRO_SILVER: _GOLD_DELTAS_SELF,
    HORSE: _ORTHO_DIRS,
    DRAGON: _DIAG_DIRS,
}

_STEP_DELTAS_OPP: Final[dict[int, tuple[tuple[int, int], ...]]] = {
    PAWN: ((0, 1),),
    KNIGHT: ((-1, 2), (1, 2)),
    SILVER: _SILVER_DELTAS_OPP,
    GOLD: _GOLD_DELTAS_OPP,
    KING: _KING_DELTAS,
    PRO_PAWN: _GOLD_DELTAS_OPP,
    PRO_LANCE: _GOLD_DELTAS_OPP,
    PRO_KNIGHT: _GOLD_DELTAS_OPP,
    PRO_SILVER: _GOLD_DELTAS_OPP,
    HORSE: _ORTHO_DIRS,
    DRAGON: _DIAG_DIRS,
}

_SLIDE_DIRS_SELF: Final[dict[int, tuple[tuple[int, int], ...]]] = {
    LANCE: ((0, -1),),
    BISHOP: _DIAG_DIRS,
    ROOK: _ORTHO_DIRS,
    HORSE: _DIAG_DIRS,
    DRAGON: _ORTHO_DIRS,
}

_SLIDE_DIRS_OPP: Final[dict[int, tuple[tuple[int, int], ...]]] = {
    LANCE: ((0, 1),),
    BISHOP: _DIAG_DIRS,
    ROOK: _ORTHO_DIRS,
    HORSE: _DIAG_DIRS,
    DRAGON: _ORTHO_DIRS,
}

# Policy direction reverse deltas (dc, dr) from to_sq back toward from_sq
# dir 0..7 are rays; dir 8..9 are single knight jumps.
_POLICY_DIR_REVERSE: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),    # 0: Up -> reverse Down
    (1, 1),    # 1: Up-Left -> reverse Down-Right
    (-1, 1),   # 2: Up-Right -> reverse Down-Left
    (1, 0),    # 3: Left -> reverse Right
    (-1, 0),   # 4: Right -> reverse Left
    (0, -1),   # 5: Down -> reverse Up
    (1, -1),   # 6: Down-Left -> reverse Up-Right
    (-1, -1),  # 7: Down-Right -> reverse Up-Left
    (1, 2),    # 8: Knight-Left (-1, -2) -> reverse (+1, +2)
    (-1, 2),   # 9: Knight-Right (+1, -2) -> reverse (-1, +2)
)


# ---------------------------------------------------------------------------
# Precomputed static geometric edge channels (channels 6, 7, 8, 9, 10)
# ---------------------------------------------------------------------------
def _build_static_edge_template() -> np.ndarray:
    tmpl = np.zeros((NUM_TOKENS, NUM_TOKENS, EDGE_CHANNELS), dtype=np.uint8)
    for f in range(NUM_BOARD_SQUARES):
        fc, fr = f % 9, f // 9
        for t in range(NUM_BOARD_SQUARES):
            if f == t:
                continue
            tc, tr = t % 9, t // 9
            adc = abs(fc - tc)
            adr = abs(fr - tr)
            if max(adc, adr) == 1:
                tmpl[f, t, 6] = 1
            if adc == 1 and adr == 2:
                tmpl[f, t, 7] = 1
            if fc == tc or fr == tr:
                tmpl[f, t, 8] = 1
            if adc == adr:
                tmpl[f, t, 9] = 1
    for i in range(NUM_TOKENS):
        tmpl[i, i, 10] = 1
    return tmpl


_STATIC_EDGE_TEMPLATE: Final[np.ndarray] = _build_static_edge_template()


# ---------------------------------------------------------------------------
# Coordinate & SFEN helpers
# ---------------------------------------------------------------------------
def usi_sq_to_idx(sq_str: str) -> int:
    """Convert USI square string (e.g. '7g') to board index 0..80."""
    if len(sq_str) != 2:
        raise ValueError(f"Invalid USI square: {sq_str!r}")
    file_ch, rank_ch = sq_str[0], sq_str[1]
    if file_ch < "1" or file_ch > "9" or rank_ch < "a" or rank_ch > "i":
        raise ValueError(f"Invalid USI square: {sq_str!r}")
    col = 9 - (ord(file_ch) - ord("0"))
    rank = ord(rank_ch) - ord("a")
    return rank * 9 + col


def idx_to_usi_sq(sq: int) -> str:
    """Convert board index 0..80 to USI square string (e.g. '7g')."""
    if sq < 0 or sq >= NUM_BOARD_SQUARES:
        raise ValueError(f"Board square out of range: {sq}")
    col = sq % 9
    rank = sq // 9
    file_ch = chr(ord("0") + (9 - col))
    rank_ch = chr(ord("a") + rank)
    return f"{file_ch}{rank_ch}"


@dataclass(frozen=True)
class ParsedPosition:
    """Parsed SFEN position in original (un-normalized) coordinates.

    ``board`` has length 81 with values:
      - ``0``: empty
      - ``1..14``: Black piece (P, L, N, S, G, B, R, K, +P, +L, +N, +S, +B, +R)
      - ``15..28``: White piece (14 + piece_type)
    """

    board: tuple[int, ...]
    side_to_move: str  # 'b' or 'w'
    black_hand: tuple[int, ...]  # length 7: P, L, N, S, G, B, R
    white_hand: tuple[int, ...]  # length 7: P, L, N, S, G, B, R
    ply: int = 1


def parse_sfen(sfen: str) -> ParsedPosition:
    """Parse an SFEN string into a :class:`ParsedPosition`."""
    tokens = sfen.strip().split()
    if len(tokens) < 3 or len(tokens) > 4:
        raise ValueError(f"SFEN must have 3 or 4 space-separated fields, got: {sfen!r}")

    board_str, side_str, hand_str = tokens[0], tokens[1], tokens[2]
    if side_str not in ("b", "w"):
        raise ValueError(f"Invalid side to move in SFEN: {side_str!r}")

    # 1. Parse board
    rank_strs = board_str.split("/")
    if len(rank_strs) != 9:
        raise ValueError(f"SFEN board must have 9 ranks, got {len(rank_strs)}: {sfen!r}")

    board = [EMPTY] * NUM_BOARD_SQUARES
    for rank, rstr in enumerate(rank_strs):
        col = 0
        i = 0
        n = len(rstr)
        while i < n:
            ch = rstr[i]
            if "1" <= ch <= "9":
                col += ord(ch) - ord("0")
                i += 1
            elif ch == "+":
                i += 1
                if i >= n:
                    raise ValueError(f"Trailing '+' in SFEN rank {rank}: {rstr!r}")
                pch = rstr[i]
                upper = pch.upper()
                if upper not in _SFEN_PROMOTED_TO_PT:
                    raise ValueError(f"Invalid promoted piece '+{pch}' in SFEN: {sfen!r}")
                pt = _SFEN_PROMOTED_TO_PT[upper]
                val = pt if pch.isupper() else (OPP_OFFSET + pt)
                if col >= 9:
                    raise ValueError(f"Rank {rank} overflow in SFEN: {sfen!r}")
                board[rank * 9 + col] = val
                col += 1
                i += 1
            else:
                upper = ch.upper()
                if upper not in _SFEN_UNPROMOTED_TO_PT:
                    raise ValueError(f"Invalid piece '{ch}' in SFEN: {sfen!r}")
                pt = _SFEN_UNPROMOTED_TO_PT[upper]
                val = pt if ch.isupper() else (OPP_OFFSET + pt)
                if col >= 9:
                    raise ValueError(f"Rank {rank} overflow in SFEN: {sfen!r}")
                board[rank * 9 + col] = val
                col += 1
                i += 1
        if col != 9:
            raise ValueError(f"Rank {rank} has {col} squares (expected 9) in SFEN: {sfen!r}")

    # 2. Parse hands
    black_hand = [0] * NUM_HAND_TYPES
    white_hand = [0] * NUM_HAND_TYPES
    if hand_str != "-":
        i = 0
        n = len(hand_str)
        while i < n:
            cnt = 0
            while i < n and hand_str[i].isdigit():
                cnt = cnt * 10 + (ord(hand_str[i]) - ord("0"))
                i += 1
            if i >= n:
                raise ValueError(f"Trailing digits in SFEN hand: {hand_str!r}")
            if cnt == 0:
                cnt = 1
            ch = hand_str[i]
            upper = ch.upper()
            if upper not in _HAND_CHAR_TO_HP:
                raise ValueError(f"Invalid hand piece '{ch}' in SFEN: {sfen!r}")
            hp = _HAND_CHAR_TO_HP[upper]
            if ch.isupper():
                black_hand[hp] += cnt
            else:
                white_hand[hp] += cnt
            i += 1

    # 3. Parse ply (optional, default 1)
    if len(tokens) == 4:
        try:
            ply = int(tokens[3])
        except ValueError as exc:
            raise ValueError(f"Invalid ply in SFEN: {tokens[3]!r}") from exc
        if ply < 1:
            raise ValueError(f"Ply must be >= 1, got {ply}")
    else:
        ply = 1

    return ParsedPosition(
        board=tuple(board),
        side_to_move=side_str,
        black_hand=tuple(black_hand),
        white_hand=tuple(white_hand),
        ply=ply,
    )


def _normalize_position(
    pos: ParsedPosition,
) -> tuple[list[int], list[int], list[int]]:
    """Normalize position to side-to-move perspective (Self = 1..14, Opp = 15..28)."""
    if pos.side_to_move == "b":
        return list(pos.board), list(pos.black_hand), list(pos.white_hand)

    # White to move: rotate 180 degrees (sq' = 80 - sq) and swap colors
    norm_board = [EMPTY] * NUM_BOARD_SQUARES
    for sq, val in enumerate(pos.board):
        if val == EMPTY:
            continue
        nsq = 80 - sq
        if val <= OPP_OFFSET:
            # Original Black piece -> Opp piece
            norm_board[nsq] = val + OPP_OFFSET
        else:
            # Original White piece -> Self piece
            norm_board[nsq] = val - OPP_OFFSET
    return norm_board, list(pos.white_hand), list(pos.black_hand)


# ---------------------------------------------------------------------------
# Attack detection & legal move generation (normalized board)
# ---------------------------------------------------------------------------
def _count_attackers(board: list[int], target_sq: int, by_self: bool) -> int:
    """Count how many pieces of the specified side directly attack ``target_sq``."""
    tc, tr = target_sq % 9, target_sq // 9
    count = 0

    if by_self:
        # Attacker is Self (1..14), moving upward (dr < 0)
        # 1. Pawn: Self pawn at (tc, tr + 1)
        if tr + 1 < 9 and board[(tr + 1) * 9 + tc] == PAWN:
            count += 1
        # 2. Knight: Self knight at (tc ± 1, tr + 2)
        if tr + 2 < 9:
            nr = tr + 2
            if tc - 1 >= 0 and board[nr * 9 + (tc - 1)] == KNIGHT:
                count += 1
            if tc + 1 < 9 and board[nr * 9 + (tc + 1)] == KNIGHT:
                count += 1
        # 3. Adjacent step pieces (King, Gold, Pro*, Silver, Horse, Dragon)
        for dc, dr in _KING_DELTAS:
            sc, sr = tc + dc, tr + dr
            if not (0 <= sc < 9 and 0 <= sr < 9):
                continue
            val = board[sr * 9 + sc]
            if val == EMPTY or val > OPP_OFFSET:
                continue
            # Piece is at (sc, sr) attacking (tc, tr), so move delta is (-dc, -dr)
            # Check step-only attacks (sliding pieces checked below to avoid double-count)
            if val == KING:
                count += 1
            elif val in (GOLD, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                # Self gold attacks (-dc, -dr) in _GOLD_DELTAS_SELF
                # i.e. (dc, dr) in _GOLD_DELTAS_OPP
                if (-dc, -dr) in _GOLD_DELTAS_SELF:
                    count += 1
            elif val == SILVER:
                if (-dc, -dr) in _SILVER_DELTAS_SELF:
                    count += 1
            elif val == HORSE:
                if dc == 0 or dr == 0:
                    count += 1
            elif val == DRAGON:
                if dc != 0 and dr != 0:
                    count += 1
        # 4. Orthogonal sliding rays (Rook, Dragon, and Lance from below)
        for dc, dr in _ORTHO_DIRS:
            sc, sr = tc + dc, tr + dr
            while 0 <= sc < 9 and 0 <= sr < 9:
                val = board[sr * 9 + sc]
                if val != EMPTY:
                    if val == ROOK or val == DRAGON:
                        count += 1
                    elif val == LANCE and dc == 0 and dr == 1:
                        # Self lance is below target (dr == +1) and slides upward
                        count += 1
                    break
                sc += dc
                sr += dr
        # 5. Diagonal sliding rays (Bishop, Horse)
        for dc, dr in _DIAG_DIRS:
            sc, sr = tc + dc, tr + dr
            while 0 <= sc < 9 and 0 <= sr < 9:
                val = board[sr * 9 + sc]
                if val != EMPTY:
                    if val == BISHOP or val == HORSE:
                        count += 1
                    break
                sc += dc
                sr += dr
    else:
        # Attacker is Opp (15..28), moving downward (dr > 0)
        # 1. Pawn: Opp pawn at (tc, tr - 1)
        if tr - 1 >= 0 and board[(tr - 1) * 9 + tc] == OPP_OFFSET + PAWN:
            count += 1
        # 2. Knight: Opp knight at (tc ± 1, tr - 2)
        if tr - 2 >= 0:
            nr = tr - 2
            if tc - 1 >= 0 and board[nr * 9 + (tc - 1)] == OPP_OFFSET + KNIGHT:
                count += 1
            if tc + 1 < 9 and board[nr * 9 + (tc + 1)] == OPP_OFFSET + KNIGHT:
                count += 1
        # 3. Adjacent step pieces
        for dc, dr in _KING_DELTAS:
            sc, sr = tc + dc, tr + dr
            if not (0 <= sc < 9 and 0 <= sr < 9):
                continue
            val = board[sr * 9 + sc]
            if val <= OPP_OFFSET:
                continue
            pt = val - OPP_OFFSET
            if pt == KING:
                count += 1
            elif pt in (GOLD, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                if (-dc, -dr) in _GOLD_DELTAS_OPP:
                    count += 1
            elif pt == SILVER:
                if (-dc, -dr) in _SILVER_DELTAS_OPP:
                    count += 1
            elif pt == HORSE:
                if dc == 0 or dr == 0:
                    count += 1
            elif pt == DRAGON:
                if dc != 0 and dr != 0:
                    count += 1
        # 4. Orthogonal sliding rays (Opp Rook, Dragon, and Lance from above)
        for dc, dr in _ORTHO_DIRS:
            sc, sr = tc + dc, tr + dr
            while 0 <= sc < 9 and 0 <= sr < 9:
                val = board[sr * 9 + sc]
                if val != EMPTY:
                    if val == OPP_OFFSET + ROOK or val == OPP_OFFSET + DRAGON:
                        count += 1
                    elif val == OPP_OFFSET + LANCE and dc == 0 and dr == -1:
                        # Opp lance is above target (dr == -1) and slides downward
                        count += 1
                    break
                sc += dc
                sr += dr
        # 5. Diagonal sliding rays (Opp Bishop, Horse)
        for dc, dr in _DIAG_DIRS:
            sc, sr = tc + dc, tr + dr
            while 0 <= sc < 9 and 0 <= sr < 9:
                val = board[sr * 9 + sc]
                if val != EMPTY:
                    if val == OPP_OFFSET + BISHOP or val == OPP_OFFSET + HORSE:
                        count += 1
                    break
                sc += dc
                sr += dr

    return count


def _is_attacked(board: list[int], target_sq: int, by_self: bool) -> bool:
    """Return True if ``target_sq`` is attacked by at least one piece of the given side."""
    return _count_attackers(board, target_sq, by_self=by_self) > 0


def _is_uchifuzume(board: list[int], drop_sq: int, opp_king_sq: int) -> bool:
    """Check whether a Self pawn drop at ``drop_sq`` (already placed on ``board``)
    is Uchifuzume (drop-pawn mate) against the Opp king at ``opp_king_sq``.

    Precondition: ``board[drop_sq] == PAWN`` and ``drop_sq == opp_king_sq + 9``.
    """
    okc, okr = opp_king_sq % 9, opp_king_sq // 9

    # 1. Can Opp king move to any adjacent square (including capturing the dropped pawn)?
    for dc, dr in _KING_DELTAS:
        nc, nr = okc + dc, okr + dr
        if not (0 <= nc < 9 and 0 <= nr < 9):
            continue
        nsq = nr * 9 + nc
        dest_val = board[nsq]
        if dest_val > OPP_OFFSET:
            # Occupied by Opp's own piece
            continue
        # Temporarily move Opp king to nsq
        board[opp_king_sq] = EMPTY
        board[nsq] = OPP_OFFSET + KING
        safe = not _is_attacked(board, nsq, by_self=True)
        board[nsq] = dest_val
        board[opp_king_sq] = OPP_OFFSET + KING
        if safe:
            return False

    # 2. Can any non-king Opp piece capture the dropped pawn at drop_sq without
    #    exposing Opp king to check?
    dc_sq, dr_sq = drop_sq % 9, drop_sq // 9

    def _can_opp_capture_from(from_sq: int) -> bool:
        capturer = board[from_sq]
        board[from_sq] = EMPTY
        board[drop_sq] = capturer
        safe = not _is_attacked(board, opp_king_sq, by_self=True)
        board[drop_sq] = PAWN
        board[from_sq] = capturer
        return safe

    # 2a. Opp pawn above drop_sq? (Impossible since opp_king is at drop_sq - 9,
    #     so skip.)
    # 2b. Opp knight at (dc_sq ± 1, dr_sq - 2)
    if dr_sq - 2 >= 0:
        nr = dr_sq - 2
        for nc in (dc_sq - 1, dc_sq + 1):
            if 0 <= nc < 9:
                sq = nr * 9 + nc
                if board[sq] == OPP_OFFSET + KNIGHT:
                    if _can_opp_capture_from(sq):
                        return False
    # 2c. Adjacent non-king Opp step pieces
    for dc, dr in _KING_DELTAS:
        sc, sr = dc_sq + dc, dr_sq + dr
        if not (0 <= sc < 9 and 0 <= sr < 9):
            continue
        sq = sr * 9 + sc
        val = board[sq]
        if val <= OPP_OFFSET:
            continue
        pt = val - OPP_OFFSET
        if pt == KING:
            continue
        can_reach = False
        if pt in (GOLD, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
            can_reach = (-dc, -dr) in _GOLD_DELTAS_OPP
        elif pt == SILVER:
            can_reach = (-dc, -dr) in _SILVER_DELTAS_OPP
        elif pt == HORSE:
            can_reach = (dc == 0 or dr == 0)
        elif pt == DRAGON:
            can_reach = (dc != 0 and dr != 0)
        if can_reach and _can_opp_capture_from(sq):
            return False
    # 2d. Orthogonal sliding Opp pieces (Rook, Dragon; Lance is blocked by Opp king above)
    for dc, dr in _ORTHO_DIRS:
        sc, sr = dc_sq + dc, dr_sq + dr
        while 0 <= sc < 9 and 0 <= sr < 9:
            sq = sr * 9 + sc
            val = board[sq]
            if val != EMPTY:
                if val == OPP_OFFSET + ROOK or val == OPP_OFFSET + DRAGON:
                    if _can_opp_capture_from(sq):
                        return False
                elif val == OPP_OFFSET + LANCE and dc == 0 and dr == -1:
                    if _can_opp_capture_from(sq):
                        return False
                break
            sc += dc
            sr += dr
    # 2e. Diagonal sliding Opp pieces (Bishop, Horse)
    for dc, dr in _DIAG_DIRS:
        sc, sr = dc_sq + dc, dr_sq + dr
        while 0 <= sc < 9 and 0 <= sr < 9:
            sq = sr * 9 + sc
            val = board[sq]
            if val != EMPTY:
                if val == OPP_OFFSET + BISHOP or val == OPP_OFFSET + HORSE:
                    if _can_opp_capture_from(sq):
                        return False
                break
            sc += dc
            sr += dr

    # No legal evasion exists -> Uchifuzume!
    return True


def _generate_legal_moves_normalized(
    board: list[int],
    self_hand: list[int],
    self_king_sq: int,
    opp_king_sq: int,
) -> tuple[list[tuple[int, int, bool]], list[tuple[int, int]]]:
    """Generate all legal moves on the normalized board.

    Returns:
      - ``board_moves``: list of ``(from_sq, to_sq, promoted)``
      - ``drop_moves``: list of ``(hp, to_sq)``
    """
    board_moves: list[tuple[int, int, bool]] = []
    drop_moves: list[tuple[int, int]] = []

    # 1. Board moves
    for from_sq in range(NUM_BOARD_SQUARES):
        val = board[from_sq]
        if val == EMPTY or val > OPP_OFFSET:
            continue
        pt = val
        fc, fr = from_sq % 9, from_sq // 9

        targets: list[int] = []
        # Step moves
        step_deltas = _STEP_DELTAS_SELF.get(pt)
        if step_deltas:
            for dc, dr in step_deltas:
                tc, tr = fc + dc, fr + dr
                if 0 <= tc < 9 and 0 <= tr < 9:
                    tsq = tr * 9 + tc
                    dest = board[tsq]
                    if dest == EMPTY or dest > OPP_OFFSET:
                        targets.append(tsq)
        # Sliding moves
        slide_dirs = _SLIDE_DIRS_SELF.get(pt)
        if slide_dirs:
            for dc, dr in slide_dirs:
                tc, tr = fc + dc, fr + dr
                while 0 <= tc < 9 and 0 <= tr < 9:
                    tsq = tr * 9 + tc
                    dest = board[tsq]
                    if dest == EMPTY:
                        targets.append(tsq)
                    elif dest > OPP_OFFSET:
                        targets.append(tsq)
                        break
                    else:
                        # Blocked by Self piece
                        break
                    tc += dc
                    tr += dr

        can_ever_promote = pt in _PROMOTABLE_TO_PROMOTED
        for to_sq in targets:
            tr = to_sq // 9
            dest = board[to_sq]
            # Check king safety once per (from_sq, to_sq) since promotion does not
            # change piece occupancy or opponent attacks on Self king.
            new_king_sq = to_sq if pt == KING else self_king_sq
            board[from_sq] = EMPTY
            board[to_sq] = pt
            legal = True
            if new_king_sq != -1 and _is_attacked(board, new_king_sq, by_self=False):
                legal = False
            board[from_sq] = pt
            board[to_sq] = dest
            if not legal:
                continue

            can_promote = can_ever_promote and (fr <= 2 or tr <= 2)
            must_promote = (
                (pt in (PAWN, LANCE) and tr == 0)
                or (pt == KNIGHT and tr <= 1)
            )
            if not must_promote:
                board_moves.append((from_sq, to_sq, False))
            if can_promote:
                board_moves.append((from_sq, to_sq, True))

    # 2. Drop moves
    # Precompute columns that already contain an unpromoted Self Pawn (Nifu check)
    self_pawn_cols = [False] * 9
    for sq in range(NUM_BOARD_SQUARES):
        if board[sq] == PAWN:
            self_pawn_cols[sq % 9] = True

    for hp in range(NUM_HAND_TYPES):
        if self_hand[hp] <= 0:
            continue
        pt = hp + 1  # PAWN..ROOK
        min_rank = 1 if pt in (PAWN, LANCE) else (2 if pt == KNIGHT else 0)
        for to_sq in range(min_rank * 9, NUM_BOARD_SQUARES):
            if board[to_sq] != EMPTY:
                continue
            if pt == PAWN and self_pawn_cols[to_sq % 9]:
                continue

            # Make drop and verify king safety (+ Uchifuzume for Pawn)
            board[to_sq] = pt
            legal = True
            if self_king_sq != -1 and _is_attacked(board, self_king_sq, by_self=False):
                legal = False
            elif (
                pt == PAWN
                and opp_king_sq != -1
                and to_sq == opp_king_sq + 9
                and _is_uchifuzume(board, to_sq, opp_king_sq)
            ):
                legal = False
            board[to_sq] = EMPTY

            if legal:
                drop_moves.append((hp, to_sq))

    return board_moves, drop_moves


# ---------------------------------------------------------------------------
# Policy ID conversion (docs/architecture.md Section 2.2.1)
# ---------------------------------------------------------------------------
def _delta_to_dir(dc: int, dr: int) -> int:
    """Map normalized (dc, dr) to Policy direction index 0..9."""
    if dc == 0 and dr < 0:
        return 0  # Up
    if dc < 0 and dr < 0 and dc == dr:
        return 1  # Up-Left
    if dc > 0 and dr < 0 and dc == -dr:
        return 2  # Up-Right
    if dc < 0 and dr == 0:
        return 3  # Left
    if dc > 0 and dr == 0:
        return 4  # Right
    if dc == 0 and dr > 0:
        return 5  # Down
    if dc < 0 and dr > 0 and -dc == dr:
        return 6  # Down-Left
    if dc > 0 and dr > 0 and dc == dr:
        return 7  # Down-Right
    if dc == -1 and dr == -2:
        return 8  # Knight-Left
    if dc == 1 and dr == -2:
        return 9  # Knight-Right
    raise ValueError(f"Invalid move delta (dc={dc}, dr={dr})")


def _norm_board_move_to_policy_id(from_sq: int, to_sq: int, promoted: bool) -> int:
    dc = (to_sq % 9) - (from_sq % 9)
    dr = (to_sq // 9) - (from_sq // 9)
    d = _delta_to_dir(dc, dr)
    move_label = (10 + d) if promoted else d
    return to_sq * 27 + move_label


def _norm_drop_move_to_policy_id(hp: int, to_sq: int) -> int:
    return to_sq * 27 + (20 + hp)


def usi_to_policy_id(usi: str, side_to_move: str) -> int:
    """Convert a USI move string and side to move ('b' or 'w') to Policy ID (0..2186)."""
    if side_to_move not in ("b", "w"):
        raise ValueError(f"Invalid side_to_move: {side_to_move!r}")
    flip = side_to_move == "w"

    if len(usi) == 4 and usi[1] == "*":
        hp = _HAND_CHAR_TO_HP.get(usi[0])
        if hp is None:
            raise ValueError(f"Invalid drop piece in USI move: {usi!r}")
        to_orig = usi_sq_to_idx(usi[2:4])
        to_sq = (80 - to_orig) if flip else to_orig
        return _norm_drop_move_to_policy_id(hp, to_sq)

    if len(usi) not in (4, 5) or (len(usi) == 5 and usi[4] != "+"):
        raise ValueError(f"Invalid USI move: {usi!r}")

    from_orig = usi_sq_to_idx(usi[0:2])
    to_orig = usi_sq_to_idx(usi[2:4])
    promoted = len(usi) == 5
    from_sq = (80 - from_orig) if flip else from_orig
    to_sq = (80 - to_orig) if flip else to_orig
    return _norm_board_move_to_policy_id(from_sq, to_sq, promoted)


def policy_id_to_usi(policy_id: int, sfen: str) -> str:
    """Invert a Policy ID (0..2186) back to a USI move string given the SFEN position."""
    if policy_id < 0 or policy_id >= POLICY_SIZE:
        raise ValueError(f"policy_id out of range: {policy_id}")

    pos = parse_sfen(sfen)
    norm_board, _, _ = _normalize_position(pos)
    flip = pos.side_to_move == "w"

    to_sq = policy_id // 27
    move_label = policy_id % 27

    if move_label >= 20:
        hp = move_label - 20
        to_orig = (80 - to_sq) if flip else to_sq
        return f"{HAND_PIECE_CHARS[hp]}*{idx_to_usi_sq(to_orig)}"

    promoted = move_label >= 10
    d = (move_label - 10) if promoted else move_label
    rdc, rdr = _POLICY_DIR_REVERSE[d]
    tc, tr = to_sq % 9, to_sq // 9

    if d in (8, 9):
        fc, fr = tc + rdc, tr + rdr
        if not (0 <= fc < 9 and 0 <= fr < 9):
            raise ValueError(f"Knight policy_id {policy_id} points off-board")
        from_sq = fr * 9 + fc
    else:
        fc, fr = tc + rdc, tr + rdr
        from_sq = -1
        while 0 <= fc < 9 and 0 <= fr < 9:
            sq = fr * 9 + fc
            if norm_board[sq] != EMPTY:
                from_sq = sq
                break
            fc += rdc
            fr += rdr
        if from_sq == -1:
            raise ValueError(
                f"No occupying piece found along reverse ray for policy_id={policy_id}"
            )

    from_orig = (80 - from_sq) if flip else from_sq
    to_orig = (80 - to_sq) if flip else to_sq
    suffix = "+" if promoted else ""
    return f"{idx_to_usi_sq(from_orig)}{idx_to_usi_sq(to_orig)}{suffix}"


def legal_moves_with_policy_ids(sfen: str) -> list[tuple[str, int]]:
    """Generate all legal moves for ``sfen`` as ``(usi, policy_id)`` pairs."""
    pos = parse_sfen(sfen)
    norm_board, self_hand, _ = _normalize_position(pos)
    flip = pos.side_to_move == "w"

    self_king_sq = -1
    opp_king_sq = -1
    for sq, val in enumerate(norm_board):
        if val == KING:
            self_king_sq = sq
        elif val == OPP_OFFSET + KING:
            opp_king_sq = sq

    board_moves, drop_moves = _generate_legal_moves_normalized(
        norm_board, self_hand, self_king_sq, opp_king_sq
    )

    result: list[tuple[str, int]] = []
    for from_sq, to_sq, promoted in board_moves:
        from_orig = (80 - from_sq) if flip else from_sq
        to_orig = (80 - to_sq) if flip else to_sq
        usi = f"{idx_to_usi_sq(from_orig)}{idx_to_usi_sq(to_orig)}{'+' if promoted else ''}"
        pid = _norm_board_move_to_policy_id(from_sq, to_sq, promoted)
        result.append((usi, pid))

    for hp, to_sq in drop_moves:
        to_orig = (80 - to_sq) if flip else to_sq
        usi = f"{HAND_PIECE_CHARS[hp]}*{idx_to_usi_sq(to_orig)}"
        pid = _norm_drop_move_to_policy_id(hp, to_sq)
        result.append((usi, pid))

    return result


# ---------------------------------------------------------------------------
# Feature Encoder (docs/architecture.md Sections 2.1.1 & 2.1.2)
# ---------------------------------------------------------------------------
def encode_sfen(sfen: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode an SFEN string into ``(node_feat, edge_feat, king_idx)``.

    Returns:
      - ``node_feat``: ``np.ndarray`` shape ``(95, 64)``, dtype ``np.float32``
      - ``edge_feat``: ``np.ndarray`` shape ``(95, 95, 12)``, dtype ``np.uint8``
      - ``king_idx``: ``np.ndarray`` shape ``(2,)``, dtype ``np.int64``
    """
    pos = parse_sfen(sfen)
    norm_board, self_hand, opp_hand = _normalize_position(pos)

    # Locate kings on normalized board
    self_king_sq = -1
    opp_king_sq = -1
    for sq, val in enumerate(norm_board):
        if val == KING:
            self_king_sq = sq
        elif val == OPP_OFFSET + KING:
            opp_king_sq = sq

    king_idx = np.array(
        [
            self_king_sq if self_king_sq != -1 else 0,
            opp_king_sq if opp_king_sq != -1 else 0,
        ],
        dtype=np.int64,
    )

    # -----------------------------------------------------------------------
    # 1. node_feat (95, 64) float32
    # -----------------------------------------------------------------------
    node_feat = np.zeros((NUM_TOKENS, NODE_CHANNELS), dtype=np.float32)

    f_one = np.float32(1.0)
    f_eight = np.float32(8.0)

    has_sk = self_king_sq != -1
    sk_col = self_king_sq % 9 if has_sk else 0
    sk_rank = self_king_sq // 9 if has_sk else 0

    has_ok = opp_king_sq != -1
    ok_col = opp_king_sq % 9 if has_ok else 0
    ok_rank = opp_king_sq // 9 if has_ok else 0

    # Board tokens 0..80
    for sq in range(NUM_BOARD_SQUARES):
        val = norm_board[sq]
        # ch 0 (empty) or 1..14 (self) or 15..28 (opp)
        node_feat[sq, val] = f_one
        # ch 29: board token flag
        node_feat[sq, 29] = f_one

        col = sq % 9
        rank = sq // 9
        # ch 38..39: normalized coordinates
        node_feat[sq, 38] = np.float32(col) / f_eight
        node_feat[sq, 39] = np.float32(rank) / f_eight
        # ch 40..42: relative to self king
        if has_sk:
            dc_s = col - sk_col
            dr_s = rank - sk_rank
            node_feat[sq, 40] = np.float32(dc_s) / f_eight
            node_feat[sq, 41] = np.float32(dr_s) / f_eight
            node_feat[sq, 42] = np.float32(max(abs(dc_s), abs(dr_s))) / f_eight
        # ch 43..45: relative to opp king
        if has_ok:
            dc_o = col - ok_col
            dr_o = rank - ok_rank
            node_feat[sq, 43] = np.float32(dc_o) / f_eight
            node_feat[sq, 44] = np.float32(dr_o) / f_eight
            node_feat[sq, 45] = np.float32(max(abs(dc_o), abs(dr_o))) / f_eight

    # Self hand tokens 81..87 and Opp hand tokens 88..94
    for hp in range(NUM_HAND_TYPES):
        max_cnt = np.float32(HAND_PIECE_MAX_COUNTS[hp])

        # Self hand token
        st = 81 + hp
        scnt = self_hand[hp]
        node_feat[st, 1 + hp] = f_one
        node_feat[st, 30] = f_one
        node_feat[st, 31] = np.float32(scnt) / max_cnt
        if scnt >= 1:
            node_feat[st, 32] = f_one
        if scnt >= 2:
            node_feat[st, 33] = f_one
        if scnt >= 3:
            node_feat[st, 34] = f_one
        if scnt >= 4:
            node_feat[st, 35] = f_one
        if scnt >= 6:
            node_feat[st, 36] = f_one
        if scnt >= 9:
            node_feat[st, 37] = f_one

        # Opp hand token
        ot = 88 + hp
        ocnt = opp_hand[hp]
        node_feat[ot, 15 + hp] = f_one
        node_feat[ot, 30] = f_one
        node_feat[ot, 31] = np.float32(ocnt) / max_cnt
        if ocnt >= 1:
            node_feat[ot, 32] = f_one
        if ocnt >= 2:
            node_feat[ot, 33] = f_one
        if ocnt >= 3:
            node_feat[ot, 34] = f_one
        if ocnt >= 4:
            node_feat[ot, 35] = f_one
        if ocnt >= 6:
            node_feat[ot, 36] = f_one
        if ocnt >= 9:
            node_feat[ot, 37] = f_one

    # Global features ch 46..51 (broadcast to all 95 tokens)
    num_checkers = _count_attackers(norm_board, self_king_sq, by_self=False) if has_sk else 0
    in_check = f_one if num_checkers >= 1 else np.float32(0.0)
    double_check = f_one if num_checkers >= 2 else np.float32(0.0)
    ply_feat = np.float32(min(pos.ply, 256)) / np.float32(256.0)
    is_black_turn = f_one if pos.side_to_move == "b" else np.float32(0.0)
    self_hand_total = np.float32(sum(self_hand)) / np.float32(38.0)
    opp_hand_total = np.float32(sum(opp_hand)) / np.float32(38.0)

    node_feat[:, 46] = in_check
    node_feat[:, 47] = double_check
    node_feat[:, 48] = ply_feat
    node_feat[:, 49] = is_black_turn
    node_feat[:, 50] = self_hand_total
    node_feat[:, 51] = opp_hand_total

    # -----------------------------------------------------------------------
    # 2. edge_feat (95, 95, 12) uint8
    # -----------------------------------------------------------------------
    # Start from precomputed static geometric channels (ch 6, 7, 8, 9, 10)
    edge_feat = _STATIC_EDGE_TEMPLATE.copy()

    # ch 0 & 1: direct attacks; ch 2 & 3: sliding piece X-ray / through-pin
    for sq in range(NUM_BOARD_SQUARES):
        val = norm_board[sq]
        if val == EMPTY:
            continue
        fc, fr = sq % 9, sq // 9
        if val <= OPP_OFFSET:
            pt = val
            ch_direct = 0
            ch_xray = 2
            step_deltas = _STEP_DELTAS_SELF.get(pt)
            slide_dirs = _SLIDE_DIRS_SELF.get(pt)
        else:
            pt = val - OPP_OFFSET
            ch_direct = 1
            ch_xray = 3
            step_deltas = _STEP_DELTAS_OPP.get(pt)
            slide_dirs = _SLIDE_DIRS_OPP.get(pt)

        if step_deltas:
            for dc, dr in step_deltas:
                tc, tr = fc + dc, fr + dr
                if 0 <= tc < 9 and 0 <= tr < 9:
                    edge_feat[sq, tr * 9 + tc, ch_direct] = 1

        if slide_dirs:
            for dc, dr in slide_dirs:
                tc, tr = fc + dc, fr + dr
                blockers = 0
                while 0 <= tc < 9 and 0 <= tr < 9:
                    tsq = tr * 9 + tc
                    if blockers == 0:
                        edge_feat[sq, tsq, ch_direct] = 1
                        if norm_board[tsq] != EMPTY:
                            blockers = 1
                    else:
                        # Strictly past 1st blocker, up to and including 2nd blocker
                        edge_feat[sq, tsq, ch_xray] = 1
                        if norm_board[tsq] != EMPTY:
                            break
                    tc += dc
                    tr += dr

    # ch 4: Self hand strictly legal drop destinations
    _, legal_drops = _generate_legal_moves_normalized(
        norm_board, self_hand, self_king_sq, opp_king_sq
    )
    for hp, to_sq in legal_drops:
        edge_feat[81 + hp, to_sq, 4] = 1

    # ch 5: Opp hand drop destinations (empty, Opp Nifu, Opp dead-end)
    opp_pawn_cols = [False] * 9
    for sq in range(NUM_BOARD_SQUARES):
        if norm_board[sq] == OPP_OFFSET + PAWN:
            opp_pawn_cols[sq % 9] = True

    for hp in range(NUM_HAND_TYPES):
        if opp_hand[hp] <= 0:
            continue
        pt = hp + 1
        max_rank = 7 if pt in (PAWN, LANCE) else (6 if pt == KNIGHT else 8)
        from_tok = 88 + hp
        for to_sq in range(0, (max_rank + 1) * 9):
            if norm_board[to_sq] != EMPTY:
                continue
            if pt == PAWN and opp_pawn_cols[to_sq % 9]:
                continue
            edge_feat[from_tok, to_sq, 5] = 1

    # ch 11: King neighborhood mask (self king and opp king, Chebyshev dist <= 1)
    for ksq in (self_king_sq, opp_king_sq):
        if ksq == -1:
            continue
        kc, kr = ksq % 9, ksq // 9
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                tc, tr = kc + dc, kr + dr
                if 0 <= tc < 9 and 0 <= tr < 9:
                    edge_feat[ksq, tr * 9 + tc, 11] = 1

    return node_feat, edge_feat, king_idx
