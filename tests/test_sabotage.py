"""Legal moves and the three sabotage classes, from colour maps rather than pixels."""

import chess

from chess_arm.engine import ChessEngine
from chess_arm.sabotage import classify, color_map, observation_from_board


DEMO = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"


def _after(fen: str, uci: str) -> tuple[chess.Board, object]:
    board = chess.Board(fen)
    moved = board.copy()
    moved.push(chess.Move.from_uci(uci))
    return board, observation_from_board(moved)


def test_legal_pawn_push_and_no_change():
    board = chess.Board(DEMO)
    verdict = classify(board, observation_from_board(board))
    assert verdict.kind == "no_change"
    assert verdict.alert is None
    before, seen = _after(DEMO, "e2e4")
    verdict = classify(before, seen)
    assert verdict.kind == "legal_move"
    assert verdict.move.uci() == "e2e4"
    assert verdict.source_square == "e2"
    assert verdict.offending_square == "e4"


def test_small_offset_is_not_displacement_and_large_offset_is():
    board = chess.Board(DEMO)
    quiet = classify(board, observation_from_board(board, offsets={"e2": (3.0, 4.0)}))
    assert quiet.kind == "no_change"  # 5 mm is inside the 6 mm threshold
    nudged = classify(board, observation_from_board(board, offsets={"e2": (8.0, 0.0)}))
    assert nudged.kind == "displaced_piece"
    assert nudged.displaced[0].square == "e2"
    assert nudged.alert["alert_type"] == "piece_displaced"
    assert "e2" in nudged.alert["description"]


def test_illegal_move_and_wrong_color():
    board = chess.Board(DEMO)
    sideways = observation_from_board(
        board, overrides={"e2": "empty", "c4": "white"}
    )
    verdict = classify(board, sideways)
    assert verdict.kind == "illegal_move"
    assert verdict.source_square == "e2"
    assert verdict.offending_square == "c4"
    assert verdict.alert["alert_type"] == "cheating_detected"
    assert "c4" in verdict.alert["name"]

    wrong_color = observation_from_board(board, overrides={"e8": "empty", "e7": "black"})
    verdict = classify(board, wrong_color)
    assert verdict.kind == "illegal_move"
    assert verdict.source_square == "e8"
    assert verdict.offending_square == "e7"
    assert "black" in verdict.alert["description"]


def test_stolen_piece_names_the_missing_pawn():
    board = chess.Board(DEMO)
    seen = observation_from_board(board, overrides={"e2": "empty"})
    verdict = classify(board, seen)
    assert verdict.kind == "stolen_piece"
    assert verdict.missing[0].square == "e2"
    assert verdict.missing[0].color == "white"
    assert verdict.missing[0].kind == "p"
    assert verdict.alert["alert_type"] == "piece_missing"
    assert "spare" in verdict.alert["description"]


def test_legal_capture_castling_en_passant_and_queen_promotion():
    capture_fen = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"
    before, seen = _after(capture_fen, "e4d5")
    verdict = classify(before, seen)
    assert verdict.kind == "legal_move"
    assert verdict.move.uci() == "e4d5"

    castle_fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    before, seen = _after(castle_fen, "e1g1")
    verdict = classify(before, seen)
    assert verdict.kind == "legal_move"
    assert verdict.move.uci() == "e1g1"

    passant_fen = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
    before, seen = _after(passant_fen, "e5d6")
    verdict = classify(before, seen)
    assert verdict.kind == "legal_move"
    assert verdict.move.uci() == "e5d6"
    assert color_map(before.copy())  # colours cover the whole board

    promo_fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    before = chess.Board(promo_fen)
    promoted = before.copy()
    promoted.push(chess.Move.from_uci("a7a8q"))
    verdict = classify(before, observation_from_board(promoted))
    assert verdict.kind == "legal_move"
    assert verdict.move.uci() == "a7a8q"
    assert verdict.move.promotion == chess.QUEEN


def test_engine_piece_map_agrees_with_a_custom_fen():
    engine = ChessEngine(DEMO, force_backend="minimax")
    assert engine.piece_at("e2").color == "white"
    assert set(engine.piece_map()) == {"e1", "e2", "e8"}
