"""python-chess wrapper with Stockfish, or a deterministic minimax fallback.

Stockfish is used when ``STOCKFISH_PATH`` is set, ``stockfish`` is on
``PATH``, or one of the usual install locations exists (``/usr/games/stockfish``
on Debian and Ubuntu). If the binary cannot be started, the engine plays
with alpha-beta and a material evaluation so the offline loop still runs.
Pass ``force_backend="minimax"`` to skip the search for the binary.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

_PIECE_VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_STOCKFISH_CANDIDATES = (
    "/usr/games/stockfish",
    "/usr/bin/stockfish",
    "/usr/local/bin/stockfish",
)


@dataclass(frozen=True)
class PieceView:
    """Identity of the piece on one square."""

    square: str
    color: str
    kind: str
    symbol: str


class ChessEngine:
    """One game. ``board`` is the python-chess position and stays authoritative.

    The engine tracks castling, en passant, promotion, and captures because
    those rules live in python-chess. :meth:`piece_map` is the identity
    snapshot the rest of the arm reads.
    """

    def __init__(
        self,
        fen: str | None = None,
        *,
        stockfish_path: str | None = None,
        depth: int = 8,
        minimax_depth: int = 2,
        force_backend: str | None = None,
    ) -> None:
        if force_backend not in (None, "stockfish", "minimax"):
            raise ValueError("force_backend must be 'stockfish', 'minimax', or None")
        self.board = chess.Board() if fen is None else chess.Board(fen)
        self.depth = depth
        self.minimax_depth = minimax_depth
        self._process: chess.engine.SimpleEngine | None = None
        self.stockfish_path: str | None = None
        self.backend = "minimax"
        if force_backend == "minimax":
            return
        path = _resolve_stockfish(stockfish_path)
        if path is None:
            if force_backend == "stockfish":
                raise RuntimeError("Stockfish was requested but no binary was found")
            return
        try:
            self._process = chess.engine.SimpleEngine.popen_uci(path)
        except (OSError, chess.engine.EngineError) as exc:
            if force_backend == "stockfish":
                raise RuntimeError(f"Stockfish at {path} failed to start") from exc
            self._process = None
            return
        self.stockfish_path = path
        self.backend = "stockfish"

    def close(self) -> None:
        if self._process is not None:
            self._process.quit()
            self._process = None

    def __enter__(self) -> "ChessEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            return

    @property
    def fen(self) -> str:
        return self.board.fen()

    def piece_at(self, square: str) -> PieceView | None:
        piece = self.board.piece_at(chess.parse_square(square))
        if piece is None:
            return None
        return _view(square, piece)

    def piece_map(self) -> dict[str, PieceView]:
        return {
            chess.square_name(square): _view(chess.square_name(square), piece)
            for square, piece in self.board.piece_map().items()
        }

    def legal_moves(self) -> list[chess.Move]:
        return list(self.board.legal_moves)

    def push(self, move: chess.Move) -> None:
        if move not in self.board.legal_moves:
            raise ValueError(f"{move.uci()} is not legal in {self.board.fen()}")
        self.board.push(move)

    def push_uci(self, uci: str) -> chess.Move:
        move = chess.Move.from_uci(uci)
        self.push(move)
        return move

    def suggest_move(self) -> chess.Move:
        """Best legal move. Stockfish when it is running, otherwise minimax."""
        ranked = self.ranked_moves()
        return ranked[0]

    def ranked_moves(self) -> list[chess.Move]:
        """Legal moves, best first.

        Stockfish's first choice leads. The rest are ordered by the minimax
        evaluation so a caller can skip a move the arm cannot reach and still
        play a determined alternative. The minimax backend orders every move
        by that same evaluation. Ties break on the UCI string.
        """
        legal = list(self.board.legal_moves)
        if not legal:
            raise RuntimeError(f"no legal moves in {self.board.fen()}")
        ordered = self._order_by_minimax(legal)
        if self.backend == "stockfish" and self._process is not None:
            try:
                played = self._process.play(
                    self.board, chess.engine.Limit(depth=self.depth)
                )
            except chess.engine.EngineError:
                return ordered
            best = played.move
            if best is not None and best in legal:
                return [best] + [move for move in ordered if move != best]
        return ordered

    def _order_by_minimax(self, legal: list[chess.Move]) -> list[chess.Move]:
        white = self.board.turn == chess.WHITE
        scored: list[tuple[float, str, chess.Move]] = []
        for move in legal:
            self.board.push(move)
            value = _alphabeta(self.board, self.minimax_depth - 1, -1.0e18, 1.0e18)
            self.board.pop()
            scored.append((value, move.uci(), move))
        scored.sort(key=lambda item: (-item[0] if white else item[0], item[1]))
        return [item[2] for item in scored]


def find_stockfish(explicit: str | None = None) -> str | None:
    """Path to a Stockfish binary, or ``None`` when nothing usable is installed."""
    return _resolve_stockfish(explicit)


def evaluate(board: chess.Board) -> float:
    """Material, in centipawns, from White's point of view. Mate is ±1e6."""
    if board.is_checkmate():
        return -1.0e6 if board.turn == chess.WHITE else 1.0e6
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    score = 0.0
    for square, piece in board.piece_map().items():
        value = float(_PIECE_VALUE[piece.piece_type])
        if piece.piece_type == chess.PAWN:
            rank = chess.square_rank(square)
            value += (rank if piece.color == chess.WHITE else 7 - rank) * 2
        score += value if piece.color == chess.WHITE else -value
    return score


def _alphabeta(board: chess.Board, depth: int, alpha: float, beta: float) -> float:
    if depth <= 0 or board.is_game_over():
        return evaluate(board)
    moves = sorted(board.legal_moves, key=lambda move: move.uci())
    if board.turn == chess.WHITE:
        value = -1.0e18
        for move in moves:
            board.push(move)
            value = max(value, _alphabeta(board, depth - 1, alpha, beta))
            board.pop()
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    value = 1.0e18
    for move in moves:
        board.push(move)
        value = min(value, _alphabeta(board, depth - 1, alpha, beta))
        board.pop()
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value


def _resolve_stockfish(explicit: str | None) -> str | None:
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)
    which = shutil.which("stockfish")
    if which:
        candidates.append(which)
    candidates.extend(_STOCKFISH_CANDIDATES)
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _view(square: str, piece: chess.Piece) -> PieceView:
    return PieceView(
        square=square,
        color="white" if piece.color == chess.WHITE else "black",
        kind=piece.symbol().lower(),
        symbol=piece.symbol(),
    )
