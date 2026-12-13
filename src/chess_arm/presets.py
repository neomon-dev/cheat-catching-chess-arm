"""One-word cheats for interactive mode: illegal, phantom, theft, swap, double.

Each function looks at the engine position and picks squares that make a
clean example of that cheat and that the arm can reach to undo it. They
only choose squares; the caller performs the cheat (by moving piece
twins in MuJoCo, or the mock arm's pieces offline).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import chess

from chess_arm.sabotage import ILLEGAL_MOVE, SWAPPED_PIECES, UNEXPLAINED, classify, observation_from_board

PRESET_NAMES = ("illegal", "phantom", "theft", "swap", "double")
CENTRE_SQUARES = ("d4", "e4", "d5", "e5", "c4", "f4", "c5", "f5", "d3", "e3", "d6", "e6", "c3", "f3", "c6", "f6")


class PresetError(ValueError):
    """No squares in this position make a clean example of the cheat."""


@dataclass(frozen=True)
class Preset:
    name: str
    action: str  # "move", "move2", "add", "remove" or "swap"
    squares: tuple[str, ...]
    description: str


Reachable = Callable[[str], bool]


def _always(_square: str) -> bool:
    return True


def _name(board: chess.Board, square: str) -> str:
    piece = board.piece_at(chess.parse_square(square))
    if piece is None:
        return "piece"
    color = "white" if piece.color == chess.WHITE else "black"
    return f"{color} {chess.piece_name(piece.piece_type)}"


def _illegal_jumps(board: chess.Board, reachable: Reachable):
    """Every (source, dest) where a piece of the side to move jumps illegally onto an empty square.

    Pawns first, sideways or diagonally; kings never move.
    """
    side = board.turn
    pieces = sorted(
        (sq for sq, piece in board.piece_map().items() if piece.color == side and piece.piece_type != chess.KING),
        key=lambda sq: (board.piece_type_at(sq) != chess.PAWN, sq),
    )
    forward = 1 if side == chess.WHITE else -1
    for source in pieces:
        if not reachable(chess.square_name(source)):
            continue
        file, rank = chess.square_file(source), chess.square_rank(source)
        offsets = [(-1, 0), (1, 0), (-1, forward), (1, forward), (-2, 0), (2, 0), (-2, forward), (2, forward)]
        for df, dr in offsets:
            f, r = file + df, rank + dr
            if not (0 <= f < 8 and 0 <= r < 8):
                continue
            dest = chess.square(f, r)
            if board.piece_at(dest) is not None or not reachable(chess.square_name(dest)):
                continue
            trial = board.copy(stack=False)
            piece = trial.remove_piece_at(source)
            trial.set_piece_at(dest, piece)
            if classify(board, observation_from_board(trial)).kind == ILLEGAL_MOVE:
                yield chess.square_name(source), chess.square_name(dest)


def choose_illegal(board: chess.Board, reachable: Reachable = _always) -> Preset:
    """A piece of the side to move jumps to an empty square no legal move reaches."""
    for src, dst in _illegal_jumps(board, reachable):
        return Preset("illegal", "move", (src, dst), f"{_name(board, src)} jumps {src} -> {dst}")
    raise PresetError("no piece of the side to move has an illegal, reachable empty square next to it")


def choose_double(board: chess.Board, reachable: Reachable = _always) -> Preset:
    """Two pieces of the side to move jump illegally at once: several changes in one turn."""
    jumps = list(_illegal_jumps(board, reachable))
    for i, (src_a, dst_a) in enumerate(jumps):
        for src_b, dst_b in jumps[i + 1:]:
            if len({src_a, dst_a, src_b, dst_b}) < 4:
                continue
            trial = board.copy(stack=False)
            for src, dst in ((src_a, dst_a), (src_b, dst_b)):
                piece = trial.remove_piece_at(chess.parse_square(src))
                trial.set_piece_at(chess.parse_square(dst), piece)
            if classify(board, observation_from_board(trial)).kind == UNEXPLAINED:
                return Preset(
                    "double",
                    "move2",
                    (src_a, dst_a, src_b, dst_b),
                    f"{_name(board, src_a)} jumps {src_a} -> {dst_a} and "
                    f"{_name(board, src_b)} jumps {src_b} -> {dst_b} at once",
                )
    raise PresetError("the side to move needs two pieces besides the king for a double cheat")


def choose_phantom(board: chess.Board, reachable: Reachable = _always) -> Preset:
    """The spare pawn appears on an empty centre square."""
    for square in CENTRE_SQUARES:
        if board.piece_at(chess.parse_square(square)) is None and reachable(square):
            return Preset("phantom", "add", (square,), f"spare pawn dropped on {square}")
    raise PresetError("no empty, reachable centre square for the phantom pawn")


def choose_theft(
    board: chess.Board, reachable: Reachable = _always, spare_colors: tuple[str, ...] = ("white",)
) -> Preset:
    """Remove a piece the spare tray can replace (a pawn of a stocked colour) when there is one."""

    def rank_key(item: tuple[int, chess.Piece]) -> tuple:
        sq, piece = item
        color = "white" if piece.color == chess.WHITE else "black"
        replaceable = piece.piece_type == chess.PAWN and color in spare_colors
        return (not replaceable, piece.piece_type != chess.PAWN, sq)

    for sq, piece in sorted(board.piece_map().items(), key=rank_key):
        name = chess.square_name(sq)
        if piece.piece_type == chess.KING or not reachable(name):
            continue
        return Preset("theft", "remove", (name,), f"{_name(board, name)} on {name} vanishes from the board")
    raise PresetError("no piece besides the kings to steal")


def choose_swap(board: chess.Board, reachable: Reachable = _always) -> Preset:
    """A white and a black piece trade squares (a same-colour swap is invisible to the camera)."""

    def order(sq: int) -> tuple:
        return (board.piece_type_at(sq) == chess.KING, board.piece_type_at(sq) != chess.PAWN)

    pieces = board.piece_map()
    whites = [sq for sq, p in pieces.items() if p.color == chess.WHITE]
    blacks = [sq for sq, p in pieces.items() if p.color == chess.BLACK]
    pairs = sorted(
        ((w, b) for w in whites for b in blacks),
        key=lambda pair: (order(pair[0]), order(pair[1]), chess.square_distance(*pair), pair),
    )
    for white, black in pairs:
        a, b = chess.square_name(white), chess.square_name(black)
        if not (reachable(a) and reachable(b)):
            continue
        trial = board.copy(stack=False)
        wp, bp = trial.remove_piece_at(white), trial.remove_piece_at(black)
        trial.set_piece_at(white, bp)
        trial.set_piece_at(black, wp)
        if classify(board, observation_from_board(trial)).kind == SWAPPED_PIECES:
            return Preset("swap", "swap", (a, b), f"{_name(board, a)} on {a} and {_name(board, b)} on {b} trade places")
    raise PresetError("no white/black pair to swap within reach")


def choose_preset(
    name: str,
    board: chess.Board,
    reachable: Reachable = _always,
    spare_colors: tuple[str, ...] = ("white",),
) -> Preset:
    name = name.lower()
    if name == "illegal":
        return choose_illegal(board, reachable)
    if name == "phantom":
        return choose_phantom(board, reachable)
    if name == "theft":
        return choose_theft(board, reachable, spare_colors)
    if name == "swap":
        return choose_swap(board, reachable)
    if name == "double":
        return choose_double(board, reachable)
    raise PresetError(f"unknown preset {name!r}; use one of {', '.join(PRESET_NAMES)}")
