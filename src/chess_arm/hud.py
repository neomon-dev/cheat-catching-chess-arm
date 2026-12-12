"""Terminal board HUD and the live vision overlay.

Everything printed here is plain ASCII so it renders the same in Windows
PowerShell 5.1 (cp1252 consoles), Windows Terminal and Linux shells.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np

from chess_arm.sabotage import (
    DISPLACED_PIECE,
    EXTRA_PIECE,
    ILLEGAL_MOVE,
    LEGAL_MOVE,
    NO_CHANGE,
    STOLEN_PIECE,
    SWAPPED_PIECES,
    UNEXPLAINED,
    Verdict,
    color_map,
)
from chess_arm.vision import BoardObservation, annotate_observation

RULINGS = {
    LEGAL_MOVE: "LEGAL",
    ILLEGAL_MOVE: "ILLEGAL",
    SWAPPED_PIECES: "ILLEGAL",
    EXTRA_PIECE: "PHANTOM",
    STOLEN_PIECE: "MISSING",
    DISPLACED_PIECE: "DISPLACED",
    NO_CHANGE: "NO CHANGE",
    UNEXPLAINED: "MULTI-CHANGE",
}

# Banner colours (RGB) for the overlay.
_BANNER_RGB = {
    "LEGAL": (40, 150, 80),
    "ILLEGAL": (200, 45, 45),
    "PHANTOM": (190, 70, 160),
    "MISSING": (215, 110, 20),
    "DISPLACED": (200, 160, 20),
    "NO CHANGE": (70, 80, 95),
    "MULTI-CHANGE": (120, 40, 40),
}


def ruling(kind: str) -> str:
    """Short referee ruling for a verdict kind."""
    return RULINGS.get(kind, kind.upper())


def changed_squares(before: chess.Board, observation: BoardObservation) -> list[str]:
    """Squares whose colour the camera reads differently from the engine position."""
    expected = color_map(before)
    seen = observation.occupancy_map()
    return sorted(sq for sq in expected if expected[sq] != seen.get(sq, "empty"))


def diff_text(verdict: Verdict | None, before: chess.Board | None = None, observation: BoardObservation | None = None) -> str:
    """One-line description of what changed, e.g. 'e2 -> e4' or '+ d4 (white)'."""
    if verdict is None:
        return "-"
    kind = verdict.kind
    if kind in (LEGAL_MOVE, ILLEGAL_MOVE) and verdict.source_square and verdict.offending_square:
        return f"{verdict.source_square} -> {verdict.offending_square}"
    if kind == SWAPPED_PIECES and verdict.source_square and verdict.offending_square:
        return f"{verdict.source_square} <-> {verdict.offending_square}"
    if kind == EXTRA_PIECE and verdict.offending_square:
        return f"+ {verdict.offending_square} ({verdict.color or 'unknown'} piece appeared)"
    if kind == STOLEN_PIECE and verdict.missing:
        return ", ".join(f"- {item.square} ({item.color} piece gone)" for item in verdict.missing)
    if kind == DISPLACED_PIECE and verdict.displaced:
        return ", ".join(f"{item.square} off centre {item.distance_mm:.1f} mm" for item in verdict.displaced)
    if kind == NO_CHANGE:
        return "none"
    if before is not None and observation is not None:
        squares = changed_squares(before, observation)
        return "changed: " + (" ".join(squares) if squares else "none")
    return "-"


def seen_letters(before: chess.Board, observation: BoardObservation, verdict: Verdict | None = None) -> dict[str, str]:
    """Square -> piece letter for what the camera sees.

    The camera only reads colour. A square that keeps its colour keeps the
    engine's piece; a relocated or swapped piece carries its letter along;
    anything else that appeared is shown as a pawn of its colour (the spare).
    """
    seen = observation.occupancy_map()
    letters: dict[str, str] = {}
    carried: dict[str, str] = {}
    if verdict is not None and verdict.source_square and verdict.offending_square:
        src = before.piece_at(chess.parse_square(verdict.source_square))
        dst = before.piece_at(chess.parse_square(verdict.offending_square))
        if verdict.kind in (LEGAL_MOVE, ILLEGAL_MOVE) and src is not None:
            carried[verdict.offending_square] = src.symbol()
        if verdict.kind == SWAPPED_PIECES and src is not None and dst is not None:
            carried[verdict.offending_square] = src.symbol()
            carried[verdict.source_square] = dst.symbol()
    if verdict is not None and verdict.kind == LEGAL_MOVE and verdict.move is not None:
        after = before.copy()
        after.push(verdict.move)
        for sq in chess.SQUARES:
            piece = after.piece_at(sq)
            letters[chess.square_name(sq)] = piece.symbol() if piece else "."
        return letters
    for sq in chess.SQUARES:
        name = chess.square_name(sq)
        color = seen.get(name, "empty")
        if color == "empty":
            letters[name] = "."
            continue
        if name in carried:
            letters[name] = carried[name]
            continue
        piece = before.piece_at(sq)
        if piece is not None and (piece.color == chess.WHITE) == (color == "white"):
            letters[name] = piece.symbol()
        else:
            letters[name] = "P" if color == "white" else "p"
    return letters


def board_letters(board: chess.Board) -> dict[str, str]:
    out = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        out[chess.square_name(sq)] = piece.symbol() if piece else "."
    return out


def ascii_board(letters: dict[str, str], marked: Sequence[str] = (), title: str = "") -> list[str]:
    """An 8x8 board as ASCII lines. Marked squares are bracketed: [p]."""
    marks = set(marked)
    lines = []
    if title:
        lines.append(f"   {title}")
    lines.append("     a  b  c  d  e  f  g  h")
    lines.append("   +------------------------+")
    for rank in range(8, 0, -1):
        cells = []
        for file in "abcdefgh":
            square = f"{file}{rank}"
            letter = letters.get(square, ".")
            cells.append(f"[{letter}]" if square in marks else f" {letter} ")
        lines.append(f" {rank} |" + "".join(cells) + f"| {rank}")
    lines.append("   +------------------------+")
    lines.append("     a  b  c  d  e  f  g  h")
    return lines


def piece_list(board: chess.Board, color: bool) -> str:
    names = []
    for sq, piece in sorted(board.piece_map().items()):
        if piece.color == color:
            names.append(f"{piece.symbol().upper()}{chess.square_name(sq)}")
    return " ".join(names) if names else "-"


def format_hud(
    before: chess.Board,
    after: chess.Board,
    observation: BoardObservation | None,
    verdict: Verdict | None,
    result: Any = None,
    label: str = "",
) -> str:
    """Two boards side by side (camera view, position now) plus a status block."""
    marked: list[str] = []
    if observation is not None:
        marked = changed_squares(before, observation)
        if verdict is not None and verdict.kind == DISPLACED_PIECE:
            marked = [item.square for item in verdict.displaced]
        left = ascii_board(seen_letters(before, observation, verdict), marked, "CAMERA SAW")
    else:
        left = ascii_board(board_letters(before), (), "CAMERA SAW")
    right = ascii_board(board_letters(after), (), "BOARD NOW")
    width = max(len(line) for line in left) + 4
    rows = [l.ljust(width) + r for l, r in zip(left, right)]
    rule = "=" * (width + max(len(line) for line in right))
    side = "white" if after.turn == chess.WHITE else "black"
    verdict_name = ruling(verdict.kind) if verdict is not None else "-"
    status = "-"
    if result is not None:
        status = ("OK" if result.ok else "FAILED") + f"  (retries {result.retries})"
        if getattr(result, "reply_uci", None):
            status += f"  engine replied {result.reply_uci}"
    out = [rule]
    if label:
        out.append(f" {label}")
        out.append("-" * len(rule))
    out.extend(rows)
    out.append("-" * len(rule))
    out.append(f" side to move : {side}")
    out.append(f" white        : {piece_list(after, chess.WHITE)}")
    out.append(f" black        : {piece_list(after, chess.BLACK)}")
    out.append(f" detected     : {diff_text(verdict, before, observation)}")
    out.append(f" ruling       : {verdict_name}")
    out.append(f" result       : {status}")
    out.append(rule)
    return "\n".join(to_ascii(line) for line in out)


def to_ascii(text: str) -> str:
    """Replace the few non-ASCII characters the trace can contain."""
    table = {"\u2192": "->", "\u2190": "<-", "\u00b0": " deg", "\u00d7": "x", "\u2014": "-", "\u2013": "-"}
    for src, dst in table.items():
        text = text.replace(src, dst)
    return text.encode("ascii", "replace").decode("ascii")


def render_overlay(
    frame: np.ndarray,
    homography: Any,
    geometry: Any,
    observation: BoardObservation,
    before: chess.Board,
    verdict: Verdict | None,
    title: str = "",
    lines: Sequence[str] = (),
    offset_threshold_mm: float = 6.0,
) -> np.ndarray:
    """Annotated overhead frame with a coloured verdict banner on top (RGB uint8)."""
    import cv2

    arrows: list[tuple[str, str]] = []
    if verdict is not None and verdict.source_square and verdict.offending_square:
        if verdict.kind in (LEGAL_MOVE, ILLEGAL_MOVE):
            arrows.append((verdict.source_square, verdict.offending_square))
        elif verdict.kind == SWAPPED_PIECES:
            arrows.append((verdict.source_square, verdict.offending_square))
            arrows.append((verdict.offending_square, verdict.source_square))
    body = annotate_observation(
        frame,
        homography,
        geometry,
        observation,
        to_ascii(title or "live overhead"),
        [to_ascii(line) for line in lines],
        expected=color_map(before),
        offset_threshold_mm=offset_threshold_mm,
        arrows=arrows,
    )
    verdict_name = ruling(verdict.kind) if verdict is not None else "NO CHANGE"
    detail = to_ascii(diff_text(verdict, before, observation))
    width = body.shape[1]
    banner = np.zeros((58, width, 3), dtype=np.uint8)
    banner[:] = _BANNER_RGB.get(verdict_name, (70, 80, 95))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(banner, verdict_name, (16, 41), font, 1.15, (255, 255, 255), 3, cv2.LINE_AA)
    (tw, _th), _ = cv2.getTextSize(verdict_name, font, 1.15, 3)
    cv2.putText(banner, detail[:70], (16 + tw + 24, 38), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.ascontiguousarray(np.vstack([banner, body]))


def write_overlay(path: str | Path, image_rgb: np.ndarray) -> Path:
    """Write an RGB overlay as PNG, replacing the previous one atomically."""
    import cv2

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), np.ascontiguousarray(image_rgb[..., ::-1])):
        raise OSError(f"could not write {tmp}")
    tmp.replace(target)
    return target
