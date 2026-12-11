"""Chess engine: special moves, Stockfish when present, minimax otherwise."""

import chess
import pytest

from chess_arm.engine import ChessEngine, evaluate, find_stockfish


CASTLING_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
EN_PASSANT_FEN = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
PROMOTION_FEN = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
CAPTURE_FEN = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"


def test_starting_position_has_full_identities():
    engine = ChessEngine(force_backend="minimax")
    pieces = engine.piece_map()
    assert len(pieces) == 32
    assert pieces["e1"].kind == "k" and pieces["e1"].color == "white"
    assert pieces["a7"].kind == "p" and pieces["a7"].color == "black"
    assert engine.piece_at("e4") is None


def test_custom_fen_and_illegal_push():
    engine = ChessEngine("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", force_backend="minimax")
    assert engine.piece_at("e2").kind == "p"
    with pytest.raises(ValueError):
        engine.push_uci("e2e5")
    engine.push_uci("e2e4")
    assert engine.piece_at("e4").symbol == "P"
    assert engine.piece_at("e2") is None


def test_capture_castling_promotion_and_en_passant():
    capture = ChessEngine(CAPTURE_FEN, force_backend="minimax")
    capture.push_uci("e4d5")
    assert capture.piece_at("d5").symbol == "P"
    assert capture.piece_at("e4") is None

    castle = ChessEngine(CASTLING_FEN, force_backend="minimax")
    castle.push_uci("e1g1")
    assert castle.piece_at("g1").kind == "k"
    assert castle.piece_at("f1").kind == "r"
    assert castle.piece_at("e1") is None
    assert castle.piece_at("h1") is None

    promotion = ChessEngine(PROMOTION_FEN, force_backend="minimax")
    promotion.push_uci("a7a8q")
    assert promotion.piece_at("a8").symbol == "Q"
    assert promotion.piece_at("a7") is None

    passant = ChessEngine(EN_PASSANT_FEN, force_backend="minimax")
    passant.push_uci("e5d6")
    assert passant.piece_at("d6").symbol == "P"
    assert passant.piece_at("e5") is None
    assert passant.piece_at("d5") is None


def test_minimax_suggestion_is_legal_and_deterministic():
    first = ChessEngine(force_backend="minimax", minimax_depth=2)
    second = ChessEngine(force_backend="minimax", minimax_depth=2)
    move_a = first.suggest_move()
    move_b = second.suggest_move()
    assert move_a == move_b
    assert move_a in first.board.legal_moves
    assert first.backend == "minimax"


def test_minimax_prefers_a_capture_of_a_hanging_queen():
    # White pawn can take a queen on d5, which dominates every quiet move.
    engine = ChessEngine("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", force_backend="minimax")
    assert engine.suggest_move().uci() == "e4d5"
    assert evaluate(engine.board) < 0  # black is a queen up before the capture


def test_stockfish_autodetect_plays_a_legal_move():
    path = find_stockfish()
    engine = ChessEngine(depth=6)
    move = engine.suggest_move()
    assert move in engine.board.legal_moves
    if path:
        assert engine.backend == "stockfish"
        assert engine.stockfish_path == path
    else:
        assert engine.backend == "minimax"
    engine.close()


def test_force_stockfish_when_the_binary_exists():
    path = find_stockfish()
    if path is None:
        with pytest.raises(RuntimeError):
            ChessEngine(force_backend="stockfish")
        return
    engine = ChessEngine("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", force_backend="stockfish", depth=4)
    engine.push_uci("e2e4")
    reply = engine.suggest_move()
    assert reply in engine.board.legal_moves
    assert reply.from_square == chess.E8
    engine.close()
