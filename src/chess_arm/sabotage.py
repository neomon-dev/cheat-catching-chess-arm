"""Compare an overhead sighting with the python-chess position.

The engine has not yet been told about the human's action. This module
decides which of the following happened:

* the colour map is unchanged and every piece is near its centre
* the colour map is unchanged but a piece's centroid is past the offset threshold
* the colour map matches exactly one legal move (promotions of the same
  from-to prefer a queen, because colour cannot tell the pieces apart)
* one piece changed squares and that relocation is not legal
* a white and a black piece traded squares (two squares swap colours)
* one or more pieces vanished and no arrival explains them

Castling, en passant, and captures are legal when the resulting colours
match the board python-chess produces. Vision only sees colour, so two
promotions of the same pawn look identical and the queen is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chess

from chess_arm.vision import BoardObservation, SquareSighting

KIND_NAME = {
    "p": "pawn",
    "n": "knight",
    "b": "bishop",
    "r": "rook",
    "q": "queen",
    "k": "king",
}

LEGAL_MOVE = "legal_move"
ILLEGAL_MOVE = "illegal_move"
STOLEN_PIECE = "stolen_piece"
DISPLACED_PIECE = "displaced_piece"
NO_CHANGE = "no_change"
EXTRA_PIECE = "extra_piece"
SWAPPED_PIECES = "swapped_pieces"
UNEXPLAINED = "unexplained"


@dataclass(frozen=True)
class MissingPiece:
    square: str
    color: str
    kind: str


@dataclass(frozen=True)
class DisplacedPiece:
    square: str
    color: str
    kind: str
    offset_mm: tuple[float, float]

    @property
    def distance_mm(self) -> float:
        dx, dy = self.offset_mm
        return (dx * dx + dy * dy) ** 0.5


@dataclass(frozen=True)
class Verdict:
    kind: str
    detail: str
    move: chess.Move | None = None
    source_square: str | None = None
    offending_square: str | None = None
    missing: list[MissingPiece] = field(default_factory=list)
    displaced: list[DisplacedPiece] = field(default_factory=list)
    alert: dict[str, Any] | None = None
    color: str | None = None
    # An illegal move that landed on an enemy piece: the piece it knocked off.
    captured: MissingPiece | None = None


def color_map(board: chess.Board) -> dict[str, str]:
    """Square → ``white`` / ``black`` / ``empty`` for every square of ``board``."""
    colors = {square: "empty" for square in _all_squares()}
    for square, piece in board.piece_map().items():
        colors[chess.square_name(square)] = "white" if piece.color == chess.WHITE else "black"
    return colors


def observation_from_board(
    board: chess.Board,
    *,
    offsets: dict[str, tuple[float, float]] | None = None,
    overrides: dict[str, str] | None = None,
) -> BoardObservation:
    """A perfect sighting of ``board``, with optional offsets and colour edits.

    Tests build sabotage scenes with this instead of rendering a frame.
    ``overrides`` replaces occupancy after the board is read. Offsets are
    ignored on squares the override (or the board) leaves empty.
    """
    colors = color_map(board)
    if overrides:
        for square, occupancy in overrides.items():
            if occupancy not in ("empty", "white", "black"):
                raise ValueError(f"bad occupancy {occupancy!r} for {square}")
            colors[square] = occupancy
    shifts = offsets or {}
    sightings: dict[str, SquareSighting] = {}
    for square, occupancy in colors.items():
        dx, dy = shifts.get(square, (0.0, 0.0)) if occupancy != "empty" else (0.0, 0.0)
        sightings[square] = SquareSighting(
            square=square,
            occupancy=occupancy,
            offset_mm=(float(dx), float(dy)),
            centroid_mm=(float(dx), float(dy)),
        )
    return BoardObservation(sightings)


def classify(
    board: chess.Board,
    observation: BoardObservation,
    *,
    offset_threshold_mm: float = 6.0,
) -> Verdict:
    """Classify ``observation`` against ``board`` (the position before the human acts)."""
    expected = color_map(board)
    observed = observation.occupancy_map()
    if _missing_squares(expected, observed):
        raise ValueError("observation does not cover every square")
    legal = _matching_legal_move(board, observed)
    if legal is not None:
        san = board.san(legal)
        return Verdict(
            kind=LEGAL_MOVE,
            move=legal,
            source_square=chess.square_name(legal.from_square),
            offending_square=chess.square_name(legal.to_square),
            detail=f"legal move {san} ({legal.uci()})",
        )
    if observed == expected:
        drifted = _displaced(board, observation, offset_threshold_mm)
        if not drifted:
            return Verdict(kind=NO_CHANGE, detail="board matches the engine and pieces are centred")
        worst = drifted[0]
        squares = ", ".join(item.square for item in drifted)
        return Verdict(
            kind=DISPLACED_PIECE,
            detail=(
                f"{worst.color} {KIND_NAME[worst.kind]} on {worst.square} is "
                f"{worst.distance_mm:.1f} mm off centre"
            ),
            source_square=worst.square,
            displaced=drifted,
            alert=_alert(
                "piece_displaced",
                f"Piece displaced: {squares}",
                (
                    f"{worst.color} {KIND_NAME[worst.kind]} on {worst.square} is "
                    f"{worst.distance_mm:.1f} mm off centre "
                    f"(threshold {offset_threshold_mm:.1f} mm). "
                    f"Re-centring {len(drifted)} piece(s) before play."
                ),
                "info",
            ),
        )
    lost, gained, flipped = _diff(expected, observed)
    relocation = _single_relocation(lost, gained, flipped)
    if relocation is not None:
        source, offending, color = relocation
        piece = board.piece_at(chess.parse_square(source))
        kind = piece.symbol().lower() if piece is not None else "?"
        kind_name = KIND_NAME.get(kind, kind)
        side = "white" if board.turn == chess.WHITE else "black"
        captured = _captured_piece(board, offending)
        took = ""
        put_back = ""
        if captured is not None:
            victim = f"{captured.color} {KIND_NAME.get(captured.kind, captured.kind)}"
            took = f" (took the {victim})"
            put_back = f" Then the {victim} goes back on {offending}."
        if color != side:
            return Verdict(
                kind=ILLEGAL_MOVE,
                detail=f"opponent piece moved: {color} piece {source} -> {offending}{took} on {side}'s turn",
                source_square=source,
                offending_square=offending,
                captured=captured,
                alert=_alert(
                    "cheating_detected",
                    f"Opponent piece moved on {side}'s turn: {kind_name} {source} to {offending}",
                    (
                        f"It is {side}'s turn, but the {color} {kind_name} left {source} for "
                        f"{offending}{took}. Restoring it from {offending} to {source}.{put_back}"
                    ),
                    "warning",
                ),
            )
        return Verdict(
            kind=ILLEGAL_MOVE,
            detail=f"illegal move: {color} piece {source} -> {offending}{took}",
            source_square=source,
            offending_square=offending,
            captured=captured,
            alert=_alert(
                "cheating_detected",
                f"Cheating detected: {kind_name} {source} to {offending}",
                (
                    f"Illegal move on {side}'s turn. The {color} {kind_name} left {source} "
                    f"for {offending}{took}, which is not a legal move. "
                    f"Restoring it from {offending} to {source}.{put_back}"
                ),
                "warning",
            ),
        )
    swap = _swapped_pair(lost, gained, flipped)
    if swap is not None:
        first, second = swap
        first_piece = board.piece_at(chess.parse_square(first))
        second_piece = board.piece_at(chess.parse_square(second))
        first_name = KIND_NAME.get(first_piece.symbol().lower(), "piece") if first_piece else "piece"
        second_name = KIND_NAME.get(second_piece.symbol().lower(), "piece") if second_piece else "piece"
        return Verdict(
            kind=SWAPPED_PIECES,
            detail=f"swapped pieces: {first} <-> {second} ({first_name} and {second_name} traded squares)",
            source_square=first,
            offending_square=second,
            alert=_alert(
                "cheating_detected",
                f"Cheating detected: pieces on {first} and {second} swapped",
                (
                    f"The {first_name} on {first} and the {second_name} on {second} traded squares "
                    "without a move. Swapping them back through a free square."
                ),
                "warning",
            ),
        )
    if gained and len(gained) == 1 and not lost and not flipped:
        square, color = gained[0]
        return Verdict(
            kind=EXTRA_PIECE,
            detail=f"extra {color} piece placed on {square}",
            offending_square=square,
            color=color,
            alert=_alert(
                "cheating_detected",
                f"Extra piece placed on {square}",
                (
                    f"A {color} piece appeared on the empty square {square} without a move. "
                    "Removing it to the capture tray."
                ),
                "warning",
            ),
        )
    if lost and not gained and not flipped:
        missing = _missing_pieces(board, [square for square, _color in lost])
        names = ", ".join(
            f"{item.color} {KIND_NAME[item.kind]} on {item.square}" for item in missing
        )
        return Verdict(
            kind=STOLEN_PIECE,
            detail=f"missing without a capture: {names}",
            missing=missing,
            source_square=missing[0].square if missing else None,
            alert=_alert(
                "piece_missing",
                "Piece missing: " + ", ".join(item.square for item in missing),
                (
                    f"{names} vanished without a legal capture. "
                    "Recovering a matching piece from the spare tray, "
                    "or halting for a human if that tray has none."
                ),
                "warning",
            ),
        )
    return Verdict(
        kind=UNEXPLAINED,
        detail=(
            f"board change is not a legal move, a single-piece relocation, or a theft "
            f"(emptied={len(lost)}, filled={len(gained)}, recolored={len(flipped)})"
        ),
    )


def _captured_piece(board: chess.Board, square: str) -> MissingPiece | None:
    """The piece the engine had on ``square`` before a mover landed there, if any."""
    piece = board.piece_at(chess.parse_square(square))
    if piece is None:
        return None
    return MissingPiece(
        square=square,
        color="white" if piece.color == chess.WHITE else "black",
        kind=piece.symbol().lower(),
    )


def _alert(alert_type: str, name: str, description: str, severity: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "alert_type": alert_type,
        "severity": severity,
        "category": "business",
        "source_type": "simulation",
    }


def _matching_legal_move(board: chess.Board, observed: dict[str, str]) -> chess.Move | None:
    matches: list[chess.Move] = []
    for move in board.legal_moves:
        trial = board.copy()
        trial.push(move)
        if color_map(trial) == observed:
            matches.append(move)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        from_to = {(move.from_square, move.to_square) for move in matches}
        if len(from_to) == 1:
            queens = [move for move in matches if move.promotion == chess.QUEEN]
            if len(queens) == 1:
                return queens[0]
    return None


def _displaced(
    board: chess.Board,
    observation: BoardObservation,
    threshold_mm: float,
) -> list[DisplacedPiece]:
    found: list[DisplacedPiece] = []
    for square, piece in board.piece_map().items():
        name = chess.square_name(square)
        dx, dy = observation.offset_mm(name)
        distance = (dx * dx + dy * dy) ** 0.5
        if distance > threshold_mm:
            found.append(
                DisplacedPiece(
                    square=name,
                    color="white" if piece.color == chess.WHITE else "black",
                    kind=piece.symbol().lower(),
                    offset_mm=(dx, dy),
                )
            )
    found.sort(key=lambda item: -item.distance_mm)
    return found


def _diff(
    expected: dict[str, str],
    observed: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str, str]]]:
    lost: list[tuple[str, str]] = []
    gained: list[tuple[str, str]] = []
    flipped: list[tuple[str, str, str]] = []
    for square in expected:
        before = expected[square]
        after = observed[square]
        if before == after:
            continue
        if before != "empty" and after == "empty":
            lost.append((square, before))
        elif before == "empty" and after != "empty":
            gained.append((square, after))
        else:
            flipped.append((square, before, after))
    return lost, gained, flipped


def _single_relocation(
    lost: list[tuple[str, str]],
    gained: list[tuple[str, str]],
    flipped: list[tuple[str, str, str]],
) -> tuple[str, str, str] | None:
    """One piece left its square and appeared on exactly one other square."""
    if len(lost) == 1 and len(gained) == 1 and not flipped:
        (source, color), (dest, arrived) = lost[0], gained[0]
        if color == arrived:
            return source, dest, color
        return None
    if len(lost) == 1 and not gained and len(flipped) == 1:
        source, color = lost[0]
        dest, _previous, arrived = flipped[0]
        if color == arrived:
            return source, dest, color
    return None


def _swapped_pair(
    lost: list[tuple[str, str]],
    gained: list[tuple[str, str]],
    flipped: list[tuple[str, str, str]],
) -> tuple[str, str] | None:
    """Two occupied squares exchanged colours and nothing else changed."""
    if lost or gained or len(flipped) != 2:
        return None
    (first, first_before, first_after), (second, second_before, second_after) = flipped
    if first_before == second_after and second_before == first_after:
        return first, second
    return None


def _missing_pieces(board: chess.Board, squares: list[str]) -> list[MissingPiece]:
    missing: list[MissingPiece] = []
    for square in sorted(squares):
        piece = board.piece_at(chess.parse_square(square))
        if piece is None:
            continue
        missing.append(
            MissingPiece(
                square=square,
                color="white" if piece.color == chess.WHITE else "black",
                kind=piece.symbol().lower(),
            )
        )
    return missing


def _missing_squares(expected: dict[str, str], observed: dict[str, str]) -> bool:
    return set(expected) != set(observed)


def _all_squares() -> list[str]:
    return [chess.square_name(square) for square in chess.SQUARES]
