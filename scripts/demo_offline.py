#!/usr/bin/env python3
"""Offline demo: legal move, engine reply, then three sabotage recoveries.

No Cyberwave credentials and no cloud simulation. The overhead frames are
rendered, the arm is the mock backend, and Stockfish is used when the
binary is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import chess

from chess_arm.controller import DEFAULT_FEN, build_offline_cell, reach_summary

SCENE = Path(__file__).resolve().parents[1] / "config" / "scene_config.json"


def showcase_fen() -> str:
    """The live scene's start position (the 12-piece showcase), else the default."""
    try:
        return json.loads(SCENE.read_text(encoding="utf-8")).get("start_fen") or DEFAULT_FEN
    except (OSError, ValueError):
        return DEFAULT_FEN


def main() -> int:
    cell = build_offline_cell(showcase_fen(), depth=8)
    engine_line = cell.engine.backend
    if cell.engine.stockfish_path:
        engine_line += f" ({cell.engine.stockfish_path})"
    else:
        engine_line += " (deterministic minimax fallback)"
    geometry = cell.geometry
    print("Cheat-Catching Robot Chess Arm — Phase 1 offline demo")
    print(f"Engine: {engine_line}")
    print(
        f"Board: {geometry.width_mm:.0f}×{geometry.height_mm:.0f} mm, "
        f"origin ({geometry.origin_x_mm:.0f}, {geometry.origin_y_mm:.0f}) mm, "
        f"grasp {geometry.grasp_z_mm:.0f} mm, transit {geometry.transit_z_mm:.0f} mm"
    )
    print(reach_summary(geometry, cell.limits))
    print(f"Position: {cell.engine.fen}")
    print()

    if not _beat(
        cell,
        "1. Legal human move e2 → e4",
        lambda: cell.robot.relocate("e2", "e4"),
        "legal_move",
        cheat=False,
    ):
        return _finish(cell, ok=False)

    king_square = chess.square_name(cell.engine.board.king(chess.BLACK))
    if not _beat(
        cell,
        "2. Illegal move: white pawn e4 → c4",
        lambda: cell.robot.relocate("e4", "c4"),
        "illegal_move",
        cheat=True,
    ):
        return _finish(cell, ok=False)
    if not _beat(
        cell,
        f"3. Displaced piece: nudge the black king on {king_square} by 7.5 mm",
        lambda: cell.robot.nudge(king_square, 7.5, 0.0),
        "displaced_piece",
        cheat=True,
    ):
        return _finish(cell, ok=False)
    if not _beat(
        cell,
        "4. Stolen piece: remove the white pawn from e4",
        lambda: cell.robot.steal("e4"),
        "stolen_piece",
        cheat=True,
    ):
        return _finish(cell, ok=False)
    return _finish(cell, ok=True)


def _beat(cell, title: str, mutate, expected: str, *, cheat: bool) -> bool:
    print(title)
    mutate()
    result = cell.controller.settle_human_turn()
    for line in result.trace:
        print(f"  {line}")
    cell.metrics.record_classification(expected, result.kind)
    if cheat:
        cell.metrics.record_cheat(expected, result.kind)
    print()
    if result.kind != expected or not result.ok:
        print(f"expected a successful {expected}, got {result.kind} (ok={result.ok})")
        return False
    return True


def _finish(cell, *, ok: bool) -> int:
    print(cell.metrics.to_markdown())
    if not ok:
        return 1
    rates = (
        cell.metrics.move_success_rate,
        cell.metrics.cheat_detection_accuracy,
        cell.metrics.recovery_rate,
    )
    if any(rate != 1.0 for rate in rates):
        print("metrics are short of a clean run")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
