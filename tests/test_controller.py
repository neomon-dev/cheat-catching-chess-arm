"""Closed loop on rendered frames: reply, sabotage, and a slipped grasp."""

import subprocess
import sys
from pathlib import Path

import chess
import pytest

from chess_arm.controller import DEFAULT_FEN, build_offline_cell
from chess_arm.metrics import TrialMetrics

ROOT = Path(__file__).resolve().parents[1]


def test_legal_reply_then_illegal_displaced_and_stolen_on_pixels():
    cell = build_offline_cell(DEFAULT_FEN, force_backend="minimax", depth=2, seed=2)
    cell.robot.relocate("e2", "e4")
    legal = cell.controller.settle_human_turn()
    assert legal.ok and legal.kind == "legal_move"
    assert legal.move_uci == "e2e4"
    assert legal.reply_uci
    arrived = cell.engine.board.piece_at(chess.parse_square(legal.reply_uci[2:4]))
    assert arrived is not None and arrived.piece_type == chess.KING
    assert cell.robot.piece_on("e2") is None
    assert cell.robot.piece_on("e4") is not None

    cell.robot.relocate("e4", "c4")
    illegal = cell.controller.settle_human_turn()
    assert illegal.ok and illegal.kind == "illegal_move"
    assert illegal.alert_types == ["cheating_detected"]
    assert cell.robot.piece_on("e4") is not None
    assert cell.robot.piece_on("c4") is None
    assert cell.engine.piece_at("e4").kind == "p"

    king = chess.square_name(cell.engine.board.king(chess.BLACK))
    cell.robot.nudge(king, 7.5, 0.0)
    displaced = cell.controller.settle_human_turn()
    assert displaced.ok and displaced.kind == "displaced_piece"
    assert displaced.alert_types == ["piece_displaced"]
    piece = cell.robot.piece_on(king)
    centre = cell.geometry.square_center_mm(king)
    assert abs(piece.x_mm - centre[0]) < 2.0
    assert abs(piece.y_mm - centre[1]) < 2.0

    cell.robot.steal("e4")
    stolen = cell.controller.settle_human_turn()
    assert stolen.ok and stolen.kind == "stolen_piece"
    assert stolen.alert_types == ["piece_missing"]
    assert cell.robot.piece_on("e4").color == "white"
    assert cell.metrics.move_success_rate == 1.0
    assert cell.metrics.recovery_rate == 1.0
    assert cell.metrics.retries == 0


def test_second_look_retries_once_after_a_grasp_slip():
    cell = build_offline_cell(DEFAULT_FEN, force_backend="minimax", seed=3)
    cell.robot.relocate("e2", "e4")
    cell.robot.inject_grasp_slips(1)
    result = cell.controller.settle_human_turn()
    assert result.ok
    assert result.retries == 1
    assert cell.robot.slips == 1
    assert cell.metrics.retries == 1
    assert cell.engine.board.king(chess.BLACK) != chess.E8
    assert cell.metrics.move_success_rate == 1.0


def test_persistent_slip_alerts_and_does_not_invent_the_reply():
    cell = build_offline_cell(DEFAULT_FEN, force_backend="minimax", seed=4)
    cell.robot.relocate("e2", "e4")
    cell.robot.inject_grasp_slips(4)
    result = cell.controller.settle_human_turn()
    assert not result.ok
    assert result.retries == 1
    assert "manipulation_failed" in result.alert_types
    assert cell.engine.board.king(chess.BLACK) == chess.E8
    assert cell.engine.piece_at("e4") is not None
    assert cell.metrics.move_success_rate == 0.0


def test_empty_spare_tray_halts_for_a_human():
    cell = build_offline_cell(
        DEFAULT_FEN,
        spares=(("black", "p"),),
        force_backend="minimax",
        seed=5,
    )
    cell.robot.steal("e2")
    result = cell.controller.settle_human_turn()
    assert result.kind == "stolen_piece"
    assert not result.ok
    assert result.alert_types == ["piece_missing"]
    assert cell.robot.piece_on("e2") is None
    assert any("human" in line for line in result.trace)
    assert cell.metrics.recovery_rate == 0.0


def test_unreachable_top_move_is_skipped(monkeypatch):
    cell = build_offline_cell(DEFAULT_FEN, force_backend="minimax", seed=6)
    cell.robot.relocate("e2", "e4")
    board = cell.engine.board.copy()
    board.push(chess.Move.from_uci("e2e4"))
    legal = list(board.legal_moves)
    blocked, reachable = legal[0], legal[1]

    def ranked():
        return [blocked, reachable]

    def only_the_second(board, move, trays):
        return move == reachable

    monkeypatch.setattr(cell.engine, "ranked_moves", ranked)
    monkeypatch.setattr(cell.planner, "move_is_reachable", only_the_second)
    result = cell.controller.settle_human_turn()
    assert result.ok
    assert result.reply_uci == reachable.uci()
    assert any("outside the arm workspace" in line for line in result.trace)


def test_metrics_json_and_markdown(tmp_path):
    metrics = TrialMetrics()
    metrics.record_engine_move(True)
    metrics.record_cheat("illegal_move", "illegal_move")
    metrics.record_cheat("stolen_piece", "displaced_piece")
    metrics.record_recovery(True)
    metrics.record_retry()
    payload = metrics.to_dict()
    assert payload["move_success_rate"] == 1.0
    assert payload["cheat_detection_accuracy"] == 0.5
    assert payload["retry_count"] == 1
    metrics.write_json(tmp_path / "trial.json")
    metrics.write_markdown(tmp_path / "trial.md")
    text = (tmp_path / "trial.md").read_text(encoding="utf-8")
    assert "Cheat-detection accuracy" in text
    assert "50%" in text
    assert "Retry count" in text


def test_demo_script_prints_a_clean_summary():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "demo_offline.py")],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    output = completed.stdout
    assert "legal move" in output
    assert "cheating_detected" in output
    assert "piece_displaced" in output
    assert "piece_missing" in output
    assert "Cheat-detection accuracy" in output
    assert "100% (3/3)" in output
    assert "100% (1/1)" in output


def test_opponent_piece_moved_on_whites_turn_is_flagged_and_restored():
    from chess_arm.controller import build_offline_cell

    cell = build_offline_cell("4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1", depth=2)
    cell.robot.relocate("e7", "e5")
    result = cell.controller.settle_human_turn()
    assert result.kind == "illegal_move" and result.ok
    assert result.alert_types == ["cheating_detected"]
    assert any("Opponent piece moved on white's turn" in line for line in result.trace) or \
        "opponent piece moved" in result.trace[0]
    assert cell.robot.piece_on("e7") is not None and cell.robot.piece_on("e5") is None


def test_extra_piece_on_an_empty_square_is_removed_to_the_tray():
    from chess_arm.controller import build_offline_cell

    cell = build_offline_cell("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", depth=2)
    cell.robot.add("d4", "white")
    result = cell.controller.settle_human_turn()
    assert result.kind == "extra_piece" and result.ok
    assert result.alert_types == ["cheating_detected"]
    assert "extra white piece placed on d4" in result.trace[0]
    assert cell.robot.piece_on("d4") is None
    assert cell.robot.alerts[-1]["name"] == "Extra piece placed on d4"


MULTI_FEN = "4k2r/4p3/8/8/8/8/4P3/4K2R w - - 0 1"


@pytest.mark.parametrize(
    "cheat",
    [
        lambda r: (r.relocate("e2", "d3"), r.relocate("h1", "f3")),
        lambda r: (r.relocate("e2", "d4"), r.steal("e7")),
        lambda r: (r.add("c5", "black"), r.relocate("e1", "d1")),
    ],
    ids=["two-illegal-moves", "move-and-theft", "phantom-and-move"],
)
def test_several_changes_at_once_are_put_back(cheat):
    cell = build_offline_cell(MULTI_FEN, depth=2, seed=3)
    cheat(cell.robot)
    result = cell.controller.settle_human_turn()
    assert result.kind == "unexplained" and result.ok, result.trace
    assert "cheating_detected" in result.alert_types
    assert cell.controller.settle_human_turn().kind == "no_change"


def test_too_many_changes_halt_for_a_human():
    cell = build_offline_cell("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1", depth=1, seed=3)
    for file in "abcdefg":
        cell.robot.relocate(f"{file}2", f"{file}5")
    result = cell.controller.settle_human_turn()
    assert not result.ok and any("halting for a human" in line for line in result.trace)


@pytest.mark.parametrize(
    "fen, frm, to, words",
    [
        ("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "a1", "a8", "checkmate, white wins"),
        ("7k/8/8/8/8/8/8/K4Q2 w - - 0 1", "f1", "f7", "draw (stalemate)"),
    ],
)
def test_a_human_win_or_stalemate_ends_the_game_without_a_crash(fen, frm, to, words):
    cell = build_offline_cell(fen, force_backend="minimax", depth=2)
    cell.robot.relocate(frm, to)
    result = cell.controller.settle_human_turn()
    assert result.ok and result.kind == "legal_move"
    assert result.reply_uci is None
    assert any(words in line for line in result.trace)
    assert cell.engine.board.is_game_over()
