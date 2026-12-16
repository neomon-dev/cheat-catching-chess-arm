"""Closed loop: look, classify, move or repair, look again.

A human turn is whatever the overhead camera shows relative to the
engine. A legal sighting is pushed, then the engine's reply is planned
and executed. Sabotage is alerted and undone (or recovered from the spare
tray). After the arm moves, a second frame has to match the position the
engine expects. One mismatch is treated as a grasp slip and the same
trajectory is run again. A second mismatch raises a ``manipulation_failed``
alert and leaves the engine unmoved for that robot action.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import chess

from chess_arm.board import BoardGeometry
from chess_arm.engine import ChessEngine
from chess_arm.kinematics import (
    JointLimitError,
    JointLimits,
    UnreachableError,
    format_reach_map,
    so101_simulation_limits,
    workspace_report,
)
from chess_arm.metrics import TrialMetrics
from chess_arm.planner import Planner, TrayEmptyError, TrayState, placed_squares
from chess_arm.robot import MockRobotBackend, RobotBackend
from chess_arm.sabotage import (
    DISPLACED_PIECE,
    EXTRA_PIECE,
    ILLEGAL_MOVE,
    LEGAL_MOVE,
    NO_CHANGE,
    KIND_NAME,
    STOLEN_PIECE,
    SWAPPED_PIECES,
    MissingPiece,
    Verdict,
    classify,
)
from chess_arm.vision import BoardObservation, PlanarHomography, SyntheticOverheadCamera, detect_board

DEFAULT_FEN = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
DEFAULT_SPARES = (("white", "p"), ("black", "p"))


@dataclass
class TurnResult:
    kind: str
    ok: bool
    trace: list[str]
    retries: int
    move_uci: str | None = None
    reply_uci: str | None = None
    alert_types: list[str] = field(default_factory=list)


@dataclass
class OfflineCell:
    """The offline stack: engine, mock arm, camera, planner, controller."""

    geometry: BoardGeometry
    limits: JointLimits
    engine: ChessEngine
    robot: MockRobotBackend
    planner: Planner
    trays: TrayState
    camera: SyntheticOverheadCamera
    homography: PlanarHomography
    metrics: TrialMetrics
    controller: "ClosedLoopController"


def _game_over_note(board: chess.Board) -> str | None:
    """A line saying how the game ended, or None while it goes on."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        why = outcome.termination.name.replace("_", " ").lower()
        return f"game over: draw ({why}); type reset for a new game"
    winner = "white" if outcome.winner else "black"
    return f"game over: checkmate, {winner} wins; type reset for a new game"


class _StepTrace(list):
    """A trace list that also reports each line the moment it is added."""

    def __init__(self, on_step: Callable[[str], None] | None) -> None:
        super().__init__()
        self._on_step = on_step

    def append(self, line: str) -> None:  # type: ignore[override]
        super().append(line)
        if self._on_step is not None:
            try:
                self._on_step(line)
            except Exception:
                pass


class ClosedLoopController:
    def __init__(
        self,
        engine: ChessEngine,
        robot: RobotBackend,
        planner: Planner,
        trays: TrayState,
        homography: PlanarHomography,
        metrics: TrialMetrics | None = None,
        *,
        offset_threshold_mm: float = 6.0,
        on_step: Callable[[str], None] | None = None,
    ) -> None:
        # Called with each trace line as it happens, so a live run can show
        # what the arm is about to do instead of only a summary afterwards.
        self.on_step = on_step
        self.engine = engine
        self.robot = robot
        self.planner = planner
        self.trays = trays
        self.homography = homography
        self.metrics = metrics if metrics is not None else TrialMetrics()
        self.offset_threshold_mm = offset_threshold_mm
        self.geometry = planner.geometry
        # Kept for annotated frames: the latest look, and the first look of
        # the current turn with the position the engine expected before it.
        self.last_frame = None
        self.last_observation: BoardObservation | None = None
        self.turn_frame = None
        self.turn_observation: BoardObservation | None = None
        self.turn_expected: dict[str, str] | None = None
        self.turn_verdict: Verdict | None = None

    def observe(self) -> BoardObservation:
        frame = self.robot.capture_frame()
        observation = detect_board(frame, self.homography, self.geometry)
        self.last_frame = frame
        self.last_observation = observation
        return observation

    def settle_human_turn(self) -> TurnResult:
        """Capture, classify, act, and verify. Returns the trace of what happened."""
        started = time.perf_counter()
        from chess_arm.sabotage import color_map

        self.turn_expected = color_map(self.engine.board)
        observation = self.observe()
        self.turn_frame = self.last_frame
        self.turn_observation = observation
        verdict = classify(
            self.engine.board,
            observation,
            offset_threshold_mm=self.offset_threshold_mm,
        )
        self.turn_verdict = verdict
        trace: list[str] = _StepTrace(self.on_step)
        trace.append(verdict.detail)
        alert_types: list[str] = []
        if verdict.alert is not None:
            self._emit(verdict.alert, trace, alert_types)
        retries = 0
        move_uci: str | None = None
        reply_uci: str | None = None
        if verdict.kind == LEGAL_MOVE:
            ok, retries, move_uci, reply_uci = self._play_legal(verdict, trace, alert_types)
        elif verdict.kind == ILLEGAL_MOVE:
            ok, retries = self._restore(verdict, observation, trace, alert_types)
        elif verdict.kind == DISPLACED_PIECE:
            ok, retries = self._recenter(verdict, trace, alert_types)
        elif verdict.kind == STOLEN_PIECE:
            ok, retries = self._recover(verdict, trace, alert_types)
        elif verdict.kind == EXTRA_PIECE:
            ok, retries = self._remove_extra(verdict, observation, trace, alert_types)
        elif verdict.kind == SWAPPED_PIECES:
            ok, retries = self._unswap(verdict, observation, trace, alert_types)
        elif verdict.kind == NO_CHANGE:
            ok = True
        else:
            ok, retries = self._restore_position(observation, trace, alert_types)
        elapsed = time.perf_counter() - started
        self.metrics.record_turn(
            kind=verdict.kind,
            ok=ok,
            retries=retries,
            elapsed_s=elapsed,
            trace=trace,
        )
        return TurnResult(
            kind=verdict.kind,
            ok=ok,
            trace=trace,
            retries=retries,
            move_uci=move_uci,
            reply_uci=reply_uci,
            alert_types=alert_types,
        )

    def _play_legal(
        self,
        verdict: Verdict,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int, str, str | None]:
        move = verdict.move
        assert move is not None
        san = self.engine.board.san(move)
        self.engine.push(move)
        trace.append(f"accepted human {san} ({move.uci()})")
        over = _game_over_note(self.engine.board)
        if over:
            # No reply to plan: checkmate or a draw ends the game here.
            trace.append(over)
            return True, 0, move.uci(), None
        try:
            reply, trajectory, note = self._select_reply()
        except UnreachableError as exc:
            self.metrics.record_engine_move(False)
            trace.append(str(exc))
            self._emit(_failure_alert(str(exc)), trace, alert_types)
            return False, 0, move.uci(), None
        if note:
            trace.append(note)
        reply_san = self.engine.board.san(reply)
        side = "white" if self.engine.board.turn else "black"
        trace.append(
            f"engine ({self.engine.backend}) reply {reply_san} ({reply.uci()}): "
            f"the arm now plays {side}'s move"
        )
        expected = self.engine.board.copy()
        expected.push(reply)
        ok, retries = self._execute_verified(
            trajectory,
            expected,
            placed_squares(self.engine.board, reply),
            trace,
            alert_types,
            what="engine move",
        )
        if ok:
            self.engine.push(reply)
            over = _game_over_note(self.engine.board)
            if over:
                trace.append(over)
        self.metrics.record_engine_move(ok)
        return ok, retries, move.uci(), reply.uci()

    def _select_reply(self) -> tuple[chess.Move, Any, str]:
        ranked = self.engine.ranked_moves()
        for index, move in enumerate(ranked):
            if not self.planner.move_is_reachable(self.engine.board, move, self.trays):
                continue
            try:
                trajectory = self.planner.plan_chess_move(self.engine.board, move, self.trays)
            except (UnreachableError, JointLimitError, TrayEmptyError):
                continue
            note = ""
            if index != 0:
                note = (
                    f"top engine move {ranked[0].uci()} is outside the arm workspace; "
                    f"playing {move.uci()} instead"
                )
            return move, trajectory, note
        raise UnreachableError("no legal reply is inside the SO-101 workspace and tray layout")

    def _restore(
        self,
        verdict: Verdict,
        observation: BoardObservation,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        source = verdict.source_square
        offending = verdict.offending_square
        if source is None or offending is None:
            trace.append("illegal move had no squares to restore")
            return False, 0
        dx, dy = observation.offset_mm(offending)
        centre_x, centre_y, _z = self.geometry.square_center_mm(offending)
        pick = (centre_x + dx, centre_y + dy, self.geometry.grasp_z_mm)
        place = self.geometry.grasp_mm(source)
        try:
            trajectory = self.planner.plan_pick_place(
                pick, place, f"restore {offending} to {source}"
            )
        except (UnreachableError, JointLimitError) as exc:
            trace.append(f"restore plan failed: {exc}")
            self.metrics.record_recovery(False)
            return False, 0
        # After an illegal capture the captured square stays empty until its
        # piece comes back, so the first second look expects it empty.
        expected = self.engine.board.copy()
        captured = verdict.captured
        if captured is not None:
            expected.remove_piece_at(chess.parse_square(captured.square))
        ok, retries = self._execute_verified(
            trajectory,
            expected,
            [source],
            trace,
            alert_types,
            what="restore",
        )
        if not ok or captured is None:
            self.metrics.record_recovery(ok)
            return ok, retries
        ok, more = self._return_piece(captured, trace, alert_types, why="captured")
        return ok, retries + more

    def _unswap(
        self,
        verdict: Verdict,
        observation: BoardObservation,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        """Undo a swap of two pieces through a free square: A -> buffer, B -> A, buffer -> B."""
        first = verdict.source_square
        second = verdict.offending_square
        if first is None or second is None:
            trace.append("swap had no squares to restore")
            return False, 0
        buffer = self._buffer_square((first, second), observation)
        if buffer is None:
            trace.append("no free reachable square to park a piece while un-swapping")
            self.metrics.record_recovery(False)
            return False, 0

        def pick(square: str) -> tuple[float, float, float]:
            dx, dy = observation.offset_mm(square)
            cx, cy, _z = self.geometry.square_center_mm(square)
            return (cx + dx, cy + dy, self.geometry.grasp_z_mm)

        transfers = [
            (pick(first), self.geometry.grasp_mm(buffer), f"park {first} on {buffer}"),
            (pick(second), self.geometry.grasp_mm(first), f"restore {second} to {first}"),
            (self.geometry.grasp_mm(buffer), self.geometry.grasp_mm(second), f"restore {buffer} to {second}"),
        ]
        trace.append(f"un-swapping {first} <-> {second} through {buffer}")
        try:
            trajectory = self.planner.plan_sequence(transfers)
        except (UnreachableError, JointLimitError) as exc:
            trace.append(f"un-swap plan failed: {exc}")
            self.metrics.record_recovery(False)
            return False, 0
        ok, retries = self._execute_verified(
            trajectory,
            self.engine.board.copy(),
            [first, second],
            trace,
            alert_types,
            what="un-swap",
        )
        self.metrics.record_recovery(ok)
        return ok, retries

    def _buffer_square(
        self, squares: tuple[str, str], observation: BoardObservation
    ) -> str | None:
        """The free, reachable board square closest to both squares."""
        occupied = observation.occupancy_map()
        engine_squares = {chess.square_name(sq) for sq in self.engine.board.piece_map()}
        points = [self.geometry.square_center_mm(sq) for sq in squares]
        best: tuple[float, str] | None = None
        for square in occupied:
            if occupied[square] != "empty" or square in engine_squares:
                continue
            if not self.planner.square_is_reachable(square):
                continue
            x, y, _z = self.geometry.square_center_mm(square)
            cost = sum(((x - px) ** 2 + (y - py) ** 2) ** 0.5 for px, py, _pz in points)
            if best is None or cost < best[0]:
                best = (cost, square)
        return best[1] if best else None

    MAX_RESTORE_STEPS = 6

    def _restore_position(
        self,
        observation: BoardObservation,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        """Put the board back to the engine position after several changes at once.

        The camera sees colour, so pieces are matched by colour: a piece
        standing where the engine has nothing (or a piece of the other colour)
        goes to the nearest hole of its colour, or to the graveyard when no
        hole wants it. Holes still open afterwards are filled from the trays
        with the kind the engine expects. Too many steps, or a plan that cannot
        be reached, stops for a human instead.
        """
        from chess_arm.sabotage import color_map

        expected = color_map(self.engine.board)
        current = dict(observation.occupancy_map())
        surplus = [sq for sq, colour in current.items() if colour != "empty" and expected[sq] != colour]
        holes = [sq for sq, colour in expected.items() if colour != "empty" and current[sq] != colour]
        if len(surplus) + len(holes) > 2 * self.MAX_RESTORE_STEPS:
            trace.append(
                f"{len(surplus)} misplaced and {len(holes)} missing pieces is too much to undo; "
                "halting for a human"
            )
            return False, 0
        self._emit(
            {
                "name": "Cheating detected: several changes at once",
                "description": (
                    f"{len(surplus)} piece(s) where they should not be and {len(holes)} square(s) "
                    "missing their piece. Putting the position back."
                ),
                "alert_type": "cheating_detected",
                "severity": "warning",
                "category": "business",
                "source_type": "simulation",
            },
            trace,
            alert_types,
        )

        def distance(a: str, b: str) -> float:
            ax, ay, _ = self.geometry.square_center_mm(a)
            bx, by, _ = self.geometry.square_center_mm(b)
            return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

        def pick_point(square: str) -> tuple[float, float, float]:
            dx, dy = observation.offset_mm(square)
            cx, cy, _z = self.geometry.square_center_mm(square)
            return (cx + dx, cy + dy, self.geometry.grasp_z_mm)

        transfers: list[tuple[Any, Any, str]] = []
        confiscated: list[tuple[str, tuple[float, float, float]]] = []
        pending = list(surplus)
        while pending:
            progressed = False
            for source in list(pending):
                colour = current[source]
                targets = [h for h in holes if expected[h] == colour and current[h] == "empty"]
                if not targets:
                    continue
                target = min(targets, key=lambda h: distance(source, h))
                transfers.append((pick_point(source), self.geometry.grasp_mm(target), f"put back {source} to {target}"))
                current[target], current[source] = colour, "empty"
                pending.remove(source)
                progressed = True
            if progressed:
                continue
            # No surplus piece has a free hole of its colour: the first one goes
            # to the graveyard, which may free a hole for the others.
            source = pending.pop(0)
            try:
                slot = self.trays.take_graveyard()
            except TrayEmptyError as exc:
                trace.append(f"restore plan failed: {exc}")
                self.metrics.record_recovery(False)
                return False, 0
            transfers.append((pick_point(source), slot, f"remove {source} to tray"))
            confiscated.append((current[source], slot))
            current[source] = "empty"
        if len(transfers) > self.MAX_RESTORE_STEPS:
            trace.append(f"undoing this takes {len(transfers)} moves; halting for a human")
            return False, 0
        retries = 0
        if transfers:
            trace.append("restoring the position: " + "; ".join(label for _p, _q, label in transfers))
            interim = self.engine.board.copy()
            for square in [h for h in holes if current[h] != expected[h]]:
                interim.remove_piece_at(chess.parse_square(square))
            try:
                trajectory = self.planner.plan_sequence(transfers)
            except (UnreachableError, JointLimitError) as exc:
                trace.append(f"restore plan failed: {exc}")
                self.metrics.record_recovery(False)
                return False, 0
            placed = [label.rsplit(" ", 1)[-1] for _p, _q, label in transfers if label.startswith("put back")]
            ok, retries = self._execute_verified(
                trajectory, interim, placed, trace, alert_types, what="restore position"
            )
            if not ok:
                self.metrics.record_recovery(False)
                return False, retries
            for colour, slot in confiscated:
                if self.trays.restock_spare(colour, slot) is not None:
                    trace.append("the confiscated spare is back in stock at its new tray slot")
        refill = [h for h in holes if current[h] != expected[h]]
        if transfers and not refill:
            self.metrics.record_recovery(True)
        for square in refill:
            piece = self.engine.board.piece_at(chess.parse_square(square))
            assert piece is not None
            missing = MissingPiece(
                square=square,
                color="white" if piece.color == chess.WHITE else "black",
                kind=piece.symbol().lower(),
            )
            ok, more = self._return_piece(missing, trace, alert_types, why="missing")
            retries += more
            if not ok:
                return False, retries
        return True, retries

    def _remove_extra(
        self,
        verdict: Verdict,
        observation: BoardObservation,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        """Pick an unauthorised piece off ``offending_square`` into the capture tray."""
        square = verdict.offending_square
        if square is None:
            trace.append("extra piece had no square")
            return False, 0
        dx, dy = observation.offset_mm(square)
        centre_x, centre_y, _z = self.geometry.square_center_mm(square)
        pick = (centre_x + dx, centre_y + dy, self.geometry.grasp_z_mm)
        try:
            slot = self.trays.take_graveyard()
            trajectory = self.planner.plan_pick_place(pick, slot, f"remove extra piece {square} to tray")
        except (UnreachableError, JointLimitError, TrayEmptyError) as exc:
            trace.append(f"extra-piece removal plan failed: {exc}")
            self.metrics.record_recovery(False)
            return False, 0
        ok, retries = self._execute_verified(
            trajectory, self.engine.board.copy(), [], trace, alert_types, what=f"remove extra {square}"
        )
        if ok and verdict.color is not None:
            # A sneaked-on piece is usually the stocked spare. It now lies in the
            # graveyard slot, not in its spare slot, so a later recovery must
            # pick it up from there instead of grasping an empty slot.
            if self.trays.restock_spare(verdict.color, slot) is not None:
                trace.append("the confiscated spare is back in stock at its new tray slot")
        self.metrics.record_recovery(ok)
        return ok, retries

    def _recenter(
        self,
        verdict: Verdict,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        transfers = []
        placed: list[str] = []
        for item in verdict.displaced:
            centre_x, centre_y, _z = self.geometry.square_center_mm(item.square)
            dx, dy = item.offset_mm
            pick = (centre_x + dx, centre_y + dy, self.geometry.grasp_z_mm)
            place = self.geometry.grasp_mm(item.square)
            transfers.append((pick, place, f"re-centre {item.square}"))
            placed.append(item.square)
        try:
            trajectory = self.planner.plan_sequence(transfers)
        except (UnreachableError, JointLimitError) as exc:
            trace.append(f"re-centre plan failed: {exc}")
            self.metrics.record_recovery(False)
            return False, 0
        ok, retries = self._execute_verified(
            trajectory,
            self.engine.board.copy(),
            placed,
            trace,
            alert_types,
            what="re-centre",
        )
        self.metrics.record_recovery(ok)
        return ok, retries

    def _recover(
        self,
        verdict: Verdict,
        trace: list[str],
        alert_types: list[str],
    ) -> tuple[bool, int]:
        retries = 0
        for missing in verdict.missing:
            ok, attempt_retries = self._return_piece(missing, trace, alert_types, why="missing")
            retries += attempt_retries
            if not ok:
                return False, retries
        return True, retries

    def _return_piece(
        self,
        missing: MissingPiece,
        trace: list[str],
        alert_types: list[str],
        *,
        why: str,
    ) -> tuple[bool, int]:
        """Bring a piece of ``missing``'s colour and kind from the trays onto its square."""
        name = f"{missing.color} {KIND_NAME.get(missing.kind, missing.kind)}"
        spare = self.trays.take_spare(missing.color, missing.kind)
        if spare is None:
            trace.append(
                f"no {name} in the trays to put back on {missing.square}; "
                f"halting for a human: put the {why} {name} back on {missing.square} by hand"
            )
            self.metrics.record_recovery(False)
            return False, 0
        present = getattr(self.robot, "piece_at", lambda _x, _y: None)(spare.point[0], spare.point[1])
        if present is False:
            spare.available = True
            trace.append(
                f"no {name} at the tray slot "
                f"({spare.point[0]:.1f}, {spare.point[1]:.1f}); halting for human approval"
            )
            self.metrics.record_recovery(False)
            return False, 0
        source = "the captured piece" if spare.set_aside else "the spare"
        trace.append(f"bringing {source} ({name}) back onto {missing.square}")
        try:
            trajectory = self.planner.plan_pick_place(
                spare.point,
                self.geometry.grasp_mm(missing.square),
                f"recover {missing.color} {missing.kind} onto {missing.square}",
            )
        except (UnreachableError, JointLimitError, TrayEmptyError) as exc:
            spare.available = True
            trace.append(f"recovery plan failed: {exc}")
            self.metrics.record_recovery(False)
            return False, 0
        ok, retries = self._execute_verified(
            trajectory,
            self.engine.board.copy(),
            [missing.square],
            trace,
            alert_types,
            what=f"recover {missing.square}",
        )
        self.metrics.record_recovery(ok)
        return ok, retries

    def _execute_verified(
        self,
        trajectory: Any,
        expected: chess.Board,
        placed: list[str],
        trace: list[str],
        alert_types: list[str],
        *,
        what: str,
    ) -> tuple[bool, int]:
        retries = 0
        for attempt in (1, 2):
            self.robot.execute(trajectory)
            observation = self.observe()
            if _matches(observation, expected, placed, self.offset_threshold_mm):
                trace.append(f"second look OK ({what}, attempt {attempt})")
                return True, retries
            trace.append(f"second look mismatch ({what}, attempt {attempt})")
            if attempt == 1:
                retries = 1
                self.metrics.record_retry()
                trace.append("retrying once after a missed grasp")
                continue
        self._emit(
            _failure_alert(f"{what} did not match the board after a retry"),
            trace,
            alert_types,
        )
        return False, retries

    def _emit(self, alert: dict[str, Any], trace: list[str], alert_types: list[str]) -> None:
        self.robot.raise_alert(alert)
        self.metrics.record_alert(alert)
        alert_types.append(alert["alert_type"])
        trace.append(f"alert {alert['alert_type']}: {alert['name']}")


def build_offline_cell(
    fen: str | None = None,
    *,
    spares: tuple[tuple[str, str], ...] = DEFAULT_SPARES,
    depth: int = 8,
    seed: int = 0,
    image_size: tuple[int, int] = (640, 640),
    force_backend: str | None = None,
) -> OfflineCell:
    """Wire the offline stack around ``fen`` (default: the demo king-and-pawn position)."""
    geometry = BoardGeometry()
    limits = so101_simulation_limits()
    trays = TrayState.build(geometry, limits)
    stocked = [trays.stock(color, kind) for color, kind in spares]
    engine = ChessEngine(fen or DEFAULT_FEN, depth=depth, force_backend=force_backend)
    robot = MockRobotBackend(
        geometry,
        engine.fen,
        spares=stocked,
        seed=seed,
        image_size=image_size,
    )
    planner = Planner(geometry, limits)
    metrics = TrialMetrics()
    controller = ClosedLoopController(
        engine,
        robot,
        planner,
        trays,
        robot.camera.homography,
        metrics,
    )
    return OfflineCell(
        geometry=geometry,
        limits=limits,
        engine=engine,
        robot=robot,
        planner=planner,
        trays=trays,
        camera=robot.camera,
        homography=robot.camera.homography,
        metrics=metrics,
        controller=controller,
    )


def reach_summary(geometry: BoardGeometry | None = None, limits: JointLimits | None = None) -> str:
    report = workspace_report(geometry or BoardGeometry(), limits or so101_simulation_limits())
    unreachable = [item.square for item in report if not item.ok]
    header = f"Reachable squares: {sum(item.ok for item in report)}/64"
    if unreachable:
        header += " (unreachable: " + " ".join(unreachable) + ")"
    return header + "\n" + format_reach_map(report)


def _matches(
    observation: BoardObservation,
    expected: chess.Board,
    placed: list[str],
    threshold_mm: float,
) -> bool:
    from chess_arm.sabotage import color_map

    if observation.occupancy_map() != color_map(expected):
        return False
    for square in placed:
        if observation.squares[square].occupancy == "empty":
            return False
        dx, dy = observation.offset_mm(square)
        if (dx * dx + dy * dy) ** 0.5 > threshold_mm:
            return False
    return True


def _failure_alert(description: str) -> dict[str, Any]:
    return {
        "name": "Manipulation failed",
        "description": description,
        "alert_type": "manipulation_failed",
        "severity": "error",
        "category": "business",
        "source_type": "simulation",
    }
