"""Pick-lift-carry-release trajectories in SO-101 joint space.

A transfer is eight keyframes: approach at transit height, descend, close,
lift, carry, lower, open, retreat. Keyframes are then ramped in joint
space. The solver's angles are kept as-is; a solution outside the usable
window raises :class:`~chess_arm.kinematics.JointLimitError` instead of
being quietly clamped. The robot backend still clamps at command time.

The ramp is paced for a soft position servo (the MuJoCo SO-101 actuators
are ``kp=50`` with a 3.5 N·m cap): each segment gets enough samples that no
joint moves more than :data:`MAX_STEP_DEG` per sample, with a cosine
ease (:func:`ease_cosine`) so the arm starts and stops gently, and the keyframes carry a short
``hold_s`` dwell so the arm has actually arrived (and the jaws have
actually closed or opened) before the next segment or the grasp assist
acts. The final ``retreat`` keyframe carries a ``clear`` event: the arm
is back at transit height, clear of the board.

Three sparse ``carry`` events ride along each transfer so a simulation
grasp assist can show the piece travelling with the arm: the ``lift``
keyframe (above the source square), the middle sample of the transit
segment, and the ``carry`` keyframe (hovering above the destination).
They carry no dwell and never require an encoder read-back, so the 20 Hz
joint stream is not slowed down by them.

Gripper angles follow the SO-101 tutorial: 0° is fully shut and higher
is more open. Chess pieces are closed to 12°, not 0°, so the jaws do not
bottom out on the wood.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import chess

from chess_arm.board import BoardGeometry
from chess_arm.kinematics import (
    CANONICAL_JOINTS,
    JointLimitError,
    JointLimits,
    UnreachableError,
    so101_simulation_limits,
    solve_ik_checked,
)

GRIPPER_OPEN_DEG = 50.0
GRIPPER_SHUT_DEG = 12.0

# Pacing. ``MAX_STEP_DEG`` is the largest joint change between two samples
# (the backend sends one sample every ``step_s`` seconds, 20 Hz by default,
# so 3.5 degrees per sample peaks at 70 degrees per second).
MAX_STEP_DEG = 3.5
MIN_SEGMENT_STEPS = 3
# Dwell after a keyframe so the soft servo arrives before the next move.
HOLD_TRAVEL_S = 0.1
HOLD_SETTLE_S = 0.25
HOLD_JAWS_S = 0.5
# A cosine ease peaks at pi/2 times the average rate, at mid-segment.
EASE_PEAK_RATE = math.pi / 2.0


def ease_cosine(t: float) -> float:
    """Cosine ease-in/ease-out: 0 at t=0, 1 at t=1, zero velocity at both ends."""
    t = min(1.0, max(0.0, float(t)))
    return 0.5 * (1.0 - math.cos(math.pi * t))


CARRY_EVENT = "carry"
_TRANSIT_SUFFIX = ": carry"


def mark_transit_midpoints(poses: list[Pose]) -> list[Pose]:
    """Tag the middle ramp sample of every transit segment with a ``carry`` event.

    A transit segment is the run of samples that ends at a ``...: carry``
    keyframe. The keyframe itself and the ``lift`` keyframe already carry
    the event, so each transfer gets three sparse carry waypoints.
    """
    start = 0
    for index, pose in enumerate(poses):
        if pose.event is not None or index == len(poses) - 1:
            if pose.label.endswith(_TRANSIT_SUFFIX) and pose.event == CARRY_EVENT:
                inner = [i for i in range(start, index) if poses[i].event is None]
                if inner:
                    middle = inner[len(inner) // 2]
                    poses[middle].event = CARRY_EVENT
            start = index + 1
    return poses


class TrayEmptyError(RuntimeError):
    """A graveyard slot or a spare piece the plan needs is not available."""


@dataclass
class Pose:
    joints: dict[str, float]
    x_mm: float
    y_mm: float
    z_mm: float
    label: str
    event: str | None = None
    hold_s: float = 0.0
    # True on a keyframe the arm must demonstrably reach (read back from the
    # encoders) before the next step: the pose above a grasp and the pose
    # above a drop, so the jaws never close or open short of the piece.
    verify: bool = False

    def copy(self) -> "Pose":
        return Pose(
            dict(self.joints), self.x_mm, self.y_mm, self.z_mm, self.label, self.event, self.hold_s, self.verify
        )


@dataclass
class Trajectory:
    keyframes: list[Pose]
    poses: list[Pose]
    description: str

    def events(self) -> list[Pose]:
        return [pose for pose in self.poses if pose.event]


@dataclass
class Spare:
    color: str
    kind: str
    point: tuple[float, float, float]
    available: bool = True
    # Where the spare was stocked. ``point`` follows the piece (it moves when
    # a confiscated spare lands in the graveyard); ``home`` is where it starts.
    home: tuple[float, float, float] | None = None
    # A captured piece a person set down in a tray slot, not a stocked spare.
    # It can be put back on the board, and it is forgotten on reset.
    set_aside: bool = False


@dataclass
class TrayState:
    """Graveyard slots past rank 8, and spare pieces stocked past rank 1."""

    graveyard: list[tuple[float, float, float]]
    spare_points: list[tuple[float, float, float]]
    spares: list[Spare] = field(default_factory=list)
    _grave_index: int = 0

    @classmethod
    def build(cls, geometry: BoardGeometry, limits: JointLimits | None = None) -> "TrayState":
        window = limits or so101_simulation_limits()

        def reachable(point: tuple[float, float, float]) -> bool:
            x_mm, y_mm, _z = point
            for height in (geometry.grasp_z_mm, geometry.transit_z_mm):
                try:
                    solve_ik_checked(*geometry.arm_ik_target_mm(x_mm, y_mm, height), window)
                except (UnreachableError, JointLimitError):
                    return False
            return True

        graveyard = [point for point in geometry.tray_candidates("north") if reachable(point)]
        spare_points = [point for point in geometry.tray_candidates("south") if reachable(point)]
        if len(graveyard) < 4 or len(spare_points) < 4:
            raise RuntimeError(
                "not enough reachable tray slots for the graveyard and the spare tray "
                f"({len(graveyard)} graveyard, {len(spare_points)} spare). "
                "Move the board origin or lower the transit height."
            )
        return cls(graveyard=graveyard, spare_points=spare_points)

    @property
    def graveyard_remaining(self) -> int:
        return len(self.graveyard) - self._grave_index

    def peek_graveyard(self) -> tuple[float, float, float] | None:
        if self._grave_index >= len(self.graveyard):
            return None
        return self.graveyard[self._grave_index]

    def take_graveyard(self) -> tuple[float, float, float]:
        slot = self.peek_graveyard()
        if slot is None:
            raise TrayEmptyError("graveyard tray is full")
        self._grave_index += 1
        return slot

    def free_spare_points(self) -> list[tuple[float, float, float]]:
        """Spare-tray slots no booked piece is standing in."""
        taken = {spare.point for spare in self.spares if spare.available}
        taken |= {spare.home for spare in self.spares if spare.home is not None and not spare.set_aside}
        return [point for point in self.spare_points if point not in taken]

    def stock(self, color: str, kind: str) -> Spare:
        free = self.free_spare_points()
        if not free:
            raise TrayEmptyError("no free spare slot left to stock")
        spare = Spare(color=color, kind=kind, point=free[0], available=True, home=free[0])
        self.spares.append(spare)
        return spare

    def set_aside(self, color: str, kind: str, point: tuple[float, float, float]) -> Spare:
        """Book a captured piece that was set down at ``point`` (a free spare slot)."""
        spare = Spare(color=color, kind=kind, point=point, available=True, home=point, set_aside=True)
        self.spares.append(spare)
        return spare

    def take_spare(self, color: str, kind: str, *, prefer_set_aside: bool = True) -> Spare | None:
        """Mark a spare as deployed (it is leaving its slot for the board).

        By default a set-aside captured piece of the right kind is used first:
        it is the real piece that left the board, so putting it back keeps the
        meshes right. A person sneaking a stocked spare on passes False.
        """
        ordered = sorted(self.spares, key=lambda spare: spare.set_aside != prefer_set_aside)
        for spare in ordered:
            if spare.available and spare.color == color and spare.kind == kind:
                spare.available = False
                return spare
        return None

    def find_spare(self, color: str, kind: str) -> Spare | None:
        """The spare of this colour and kind, whether it is in a tray or deployed."""
        for spare in self.spares:
            if spare.color == color and spare.kind == kind:
                return spare
        return None

    def restock_spare(self, color: str, point: tuple[float, float, float], kind: str | None = None) -> Spare | None:
        """A deployed spare was lifted off the board again and set down at ``point``.

        The piece is now where the arm left it (a graveyard slot), not at
        the slot it was stocked in, so the next recovery has to pick it up
        from ``point``. Returns the spare, or ``None`` when none is deployed.
        """
        for spare in self.spares:
            if not spare.available and spare.color == color and (kind is None or spare.kind == kind):
                spare.point = point
                spare.available = True
                return spare
        return None

    def reset(self) -> None:
        """Back to the stocked layout: empty graveyard, every spare at its home slot."""
        self._grave_index = 0
        self.spares = [spare for spare in self.spares if not spare.set_aside]
        for spare in self.spares:
            spare.available = True
            if spare.home is not None:
                spare.point = spare.home


class Planner:
    """Turn table points and chess moves into ramped joint trajectories."""

    def __init__(
        self,
        geometry: BoardGeometry,
        limits: JointLimits | None = None,
        *,
        ramp_steps: int | None = None,
        max_step_deg: float = MAX_STEP_DEG,
        motion: "MotionLimits | None" = None,
        staging_mm: tuple[float, float, float] | None = None,
    ) -> None:
        """``ramp_steps`` fixes the samples per segment (linear, no easing).

        Left as ``None`` (the default) each segment is sampled by distance:
        at most ``max_step_deg`` per joint per sample, eased at both ends.

        With ``motion`` the smooth planner in :mod:`chess_arm.motion` is used
        instead: straight gripper paths, rounded corners, one sample per
        control tick, and full stops only where the jaws close or open.
        ``staging_mm`` is a point every such trajectory starts and ends at
        (beside the board, near the parked pose), so the joint-space moves
        to and from the parked pose stay short.
        """
        if ramp_steps is not None and ramp_steps < 1:
            raise ValueError("ramp_steps must be at least 1")
        if max_step_deg <= 0:
            raise ValueError("max_step_deg must be positive")
        self.geometry = geometry
        self.limits = limits or so101_simulation_limits()
        self.ramp_steps = ramp_steps
        self.max_step_deg = max_step_deg
        self.motion = motion
        self.staging_mm = staging_mm

    def _ramp(self, frames: list[Pose]) -> list[Pose]:
        if self.ramp_steps is not None:
            poses = ramp(frames, self.ramp_steps)
        else:
            poses = ramp(frames, max_step_deg=self.max_step_deg, ease=True)
        return mark_transit_midpoints(poses)

    def plan_pick_place(
        self,
        pick_mm: tuple[float, float, float],
        place_mm: tuple[float, float, float],
        description: str,
    ) -> Trajectory:
        frames = self._keyframes(pick_mm, place_mm, description)
        if self.motion is not None:
            return Trajectory(frames, self._smooth([(pick_mm, place_mm, description)]), description)
        return Trajectory(frames, self._ramp(frames), description)

    def plan_sequence(
        self,
        transfers: list[tuple[tuple[float, float, float], tuple[float, float, float], str]],
    ) -> Trajectory:
        frames: list[Pose] = []
        descriptions: list[str] = []
        for pick_mm, place_mm, description in transfers:
            frames.extend(self._keyframes(pick_mm, place_mm, description))
            descriptions.append(description)
        if not frames:
            raise ValueError("plan_sequence needs at least one transfer")
        if self.motion is not None:
            return Trajectory(frames, self._smooth(transfers), " ; ".join(descriptions))
        return Trajectory(frames, self._ramp(frames), " ; ".join(descriptions))

    def _smooth(
        self,
        transfers: list[tuple[tuple[float, float, float], tuple[float, float, float], str]],
    ) -> list[Pose]:
        """One sample per control tick for every transfer, chained without returning to park.

        Per transfer: glide to above the piece and straight down (arm at
        rest), close the jaws, lift, cross at transit height, lower (at
        rest), open the jaws, and rise again on the way to the next piece.
        The corners above the piece and above the drop are rounded, so the
        only stops are at the piece with the jaws closing or opening.
        """
        from chess_arm.motion import PathSolver, Waypoint

        assert self.motion is not None
        solver = PathSolver(self.geometry.arm_ik_target_mm, self.limits, self.motion)
        transit = self.geometry.transit_z_mm
        first_pick = transfers[0][0]
        start = self.staging_mm or (first_pick[0], first_pick[1], transit)
        start_joints = solver.solve(*start, None)
        poses: list[Pose] = [
            Pose({**start_joints, "6": GRIPPER_OPEN_DEG}, start[0], start[1], start[2], "start")
        ]
        seed = start_joints
        lead: list[Waypoint] = [Waypoint(start[0], start[1], start[2], "start")]

        def emit(samples) -> None:
            nonlocal seed
            for sample in samples:
                x, y, z = sample.point
                poses.append(Pose(dict(sample.joints), x, y, z, sample.label, sample.event, 0.0, sample.verify))
            if samples:
                seed = {n: v for n, v in samples[-1].joints.items() if n != "6"}

        for pick_mm, place_mm, label in transfers:
            px, py, pz = pick_mm
            dx, dy, dz = place_mm
            run = lead + [
                Waypoint(px, py, transit, f"{label}: approach"),
                Waypoint(px, py, pz, f"{label}: descend", verify=True),
            ]
            emit(solver.run(run, seed, GRIPPER_OPEN_DEG))
            emit(solver.gripper(poses[-1].joints, (px, py, pz), GRIPPER_OPEN_DEG, GRIPPER_SHUT_DEG, f"{label}: grasp", "grasp"))
            run = [
                Waypoint(px, py, pz, f"{label}: grasped"),
                Waypoint(px, py, transit, f"{label}: lift", event=CARRY_EVENT),
                Waypoint(dx, dy, transit, f"{label}: carry", event=CARRY_EVENT),
                Waypoint(dx, dy, dz, f"{label}: lower", verify=True),
            ]
            emit(solver.run(run, seed, GRIPPER_SHUT_DEG))
            emit(solver.gripper(poses[-1].joints, (dx, dy, dz), GRIPPER_SHUT_DEG, GRIPPER_OPEN_DEG, f"{label}: release", "release"))
            lead = [
                Waypoint(dx, dy, dz, f"{label}: released"),
                Waypoint(dx, dy, transit, f"{label}: retreat", event="clear"),
            ]
        end = self.staging_mm
        if end is not None:
            lead.append(Waypoint(end[0], end[1], end[2], "staging"))
        emit(solver.run(lead, seed, GRIPPER_OPEN_DEG))
        return poses

    def plan_chess_move(
        self,
        board: chess.Board,
        move: chess.Move,
        trays: TrayState,
    ) -> Trajectory:
        """Pick-places for ``move``, including a capture's trip to the graveyard.

        Call :meth:`move_is_reachable` first. This method consumes a graveyard
        slot when the move captures.
        """
        transfers: list[tuple[tuple[float, float, float], tuple[float, float, float], str]] = []
        if board.is_en_passant(move):
            captured = move.to_square + (-8 if board.turn == chess.WHITE else 8)
            slot = trays.take_graveyard()
            transfers.append(
                (
                    self.geometry.grasp_mm(chess.square_name(captured)),
                    slot,
                    f"en passant capture {chess.square_name(captured)} to graveyard",
                )
            )
        elif board.is_capture(move):
            slot = trays.take_graveyard()
            transfers.append(
                (
                    self.geometry.grasp_mm(chess.square_name(move.to_square)),
                    slot,
                    f"capture {chess.square_name(move.to_square)} to graveyard",
                )
            )
        if board.is_castling(move):
            king_from = chess.square_name(move.from_square)
            king_to = chess.square_name(move.to_square)
            rook_from, rook_to = _castling_rook_squares(board, move)
            transfers.append(
                (
                    self.geometry.grasp_mm(king_from),
                    self.geometry.grasp_mm(king_to),
                    f"castle king {king_from}{king_to}",
                )
            )
            transfers.append(
                (
                    self.geometry.grasp_mm(rook_from),
                    self.geometry.grasp_mm(rook_to),
                    f"castle rook {rook_from}{rook_to}",
                )
            )
        else:
            source = chess.square_name(move.from_square)
            dest = chess.square_name(move.to_square)
            transfers.append(
                (
                    self.geometry.grasp_mm(source),
                    self.geometry.grasp_mm(dest),
                    f"{source}{dest}",
                )
            )
        return self.plan_sequence(transfers)

    def move_is_reachable(self, board: chess.Board, move: chess.Move, trays: TrayState) -> bool:
        """True when every square the move touches, and a graveyard slot if needed, is commandable."""
        needs_slot = board.is_capture(move)
        if needs_slot and trays.peek_graveyard() is None:
            return False
        for source, dest in _touch_pairs(board, move):
            if not self.square_is_reachable(source):
                return False
            if dest == "graveyard":
                slot = trays.peek_graveyard()
                if slot is None or not self.point_is_reachable(slot[0], slot[1]):
                    return False
            elif not self.square_is_reachable(dest):
                return False
        return True

    def square_is_reachable(self, square: str) -> bool:
        grasp = self.geometry.grasp_mm(square)
        transit = self.geometry.transit_mm(square)
        return self.point_is_reachable(grasp[0], grasp[1], grasp[2]) and self.point_is_reachable(
            transit[0], transit[1], transit[2]
        )

    def point_is_reachable(self, x_mm: float, y_mm: float, z_mm: float | None = None) -> bool:
        if z_mm is None:
            return self.point_is_reachable(
                x_mm, y_mm, self.geometry.grasp_z_mm
            ) and self.point_is_reachable(x_mm, y_mm, self.geometry.transit_z_mm)
        try:
            solve_ik_checked(*self.geometry.arm_ik_target_mm(x_mm, y_mm, z_mm), self.limits)
        except (UnreachableError, JointLimitError):
            return False
        return True

    def _keyframes(
        self,
        pick_mm: tuple[float, float, float],
        place_mm: tuple[float, float, float],
        label: str,
    ) -> list[Pose]:
        px, py, pz = pick_mm
        dx, dy, dz = place_mm
        transit = self.geometry.transit_z_mm
        return [
            self._pose(px, py, transit, GRIPPER_OPEN_DEG, f"{label}: approach", hold_s=HOLD_TRAVEL_S),
            self._pose(px, py, pz, GRIPPER_OPEN_DEG, f"{label}: descend", hold_s=HOLD_SETTLE_S, verify=True),
            self._pose(
                px, py, pz, GRIPPER_SHUT_DEG, f"{label}: grasp", event="grasp", hold_s=HOLD_JAWS_S
            ),
            self._pose(
                px, py, transit, GRIPPER_SHUT_DEG, f"{label}: lift", event=CARRY_EVENT, hold_s=HOLD_TRAVEL_S
            ),
            self._pose(
                dx, dy, transit, GRIPPER_SHUT_DEG, f"{label}: carry", event=CARRY_EVENT, hold_s=HOLD_TRAVEL_S
            ),
            self._pose(dx, dy, dz, GRIPPER_SHUT_DEG, f"{label}: lower", hold_s=HOLD_SETTLE_S, verify=True),
            self._pose(
                dx, dy, dz, GRIPPER_OPEN_DEG, f"{label}: release", event="release", hold_s=HOLD_JAWS_S
            ),
            self._pose(
                dx, dy, transit, GRIPPER_OPEN_DEG, f"{label}: retreat", event="clear", hold_s=HOLD_SETTLE_S
            ),
        ]

    def _pose(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        gripper_deg: float,
        label: str,
        event: str | None = None,
        hold_s: float = 0.0,
        verify: bool = False,
    ) -> Pose:
        # Poses stay in world millimetres (the grasp assist and vision use
        # them); the IK solves in the arm's own base frame.
        arm = solve_ik_checked(*self.geometry.arm_ik_target_mm(x_mm, y_mm, z_mm), self.limits)
        joints = {**arm, "6": gripper_deg}
        bad = self.limits.violations(joints)
        if bad:
            raise JointLimitError(f"gripper or wrist outside limits at {label}: {bad}")
        return Pose(joints, x_mm, y_mm, z_mm, label, event, hold_s, verify)


def ramp(
    keyframes: list[Pose],
    steps: int | None = None,
    *,
    max_step_deg: float | None = None,
    ease: bool = False,
) -> list[Pose]:
    """Joint-space samples from one keyframe to the next.

    With ``steps`` every segment gets exactly that many samples. With
    ``max_step_deg`` a segment gets as many samples as its largest joint
    move needs (at least :data:`MIN_SEGMENT_STEPS`), so a long swing is
    slow-and-smooth and a short nudge is not padded. ``ease`` applies a
    cosine ease (:func:`ease_cosine`) to the blend so each segment
    starts and ends at rest.

    The event and the ``hold_s`` dwell stay on the keyframe itself, which is
    the last sample of each segment, so a grasp fires at the closed pose and
    not halfway through the close.
    """
    if steps is None and max_step_deg is None:
        raise ValueError("ramp needs steps or max_step_deg")
    if steps is not None and steps < 1:
        raise ValueError("steps must be at least 1")
    if max_step_deg is not None and max_step_deg <= 0:
        raise ValueError("max_step_deg must be positive")
    if not keyframes:
        return []
    poses: list[Pose] = [keyframes[0].copy()]
    for index in range(1, len(keyframes)):
        start = keyframes[index - 1]
        end = keyframes[index]
        count = steps if steps is not None else segment_steps(start.joints, end.joints, max_step_deg)
        for sample in range(1, count + 1):
            blend = sample / count
            if ease:
                blend = ease_cosine(blend)
            last = sample == count
            joints = {
                name: start.joints[name] + blend * (end.joints[name] - start.joints[name])
                for name in CANONICAL_JOINTS
                if name in start.joints and name in end.joints
            }
            poses.append(
                Pose(
                    joints=joints,
                    x_mm=start.x_mm + blend * (end.x_mm - start.x_mm),
                    y_mm=start.y_mm + blend * (end.y_mm - start.y_mm),
                    z_mm=start.z_mm + blend * (end.z_mm - start.z_mm),
                    label=end.label if last else f"{end.label} ({sample}/{count})",
                    event=end.event if last else None,
                    hold_s=end.hold_s if last else 0.0,
                    verify=end.verify if last else False,
                )
            )
    return poses


def segment_steps(
    start: dict[str, float],
    end: dict[str, float],
    max_step_deg: float,
    *,
    ease: bool = True,
) -> int:
    """Samples a move needs so no joint exceeds ``max_step_deg`` per sample.

    A cosine ease peaks at pi/2 times the average rate, so eased segments
    get that many more samples to keep the same peak step.
    """
    delta = max(
        (abs(end[name] - start[name]) for name in CANONICAL_JOINTS if name in start and name in end),
        default=0.0,
    )
    peak = EASE_PEAK_RATE if ease else 1.0
    return max(MIN_SEGMENT_STEPS, math.ceil(peak * delta / max_step_deg))


def glide_path(
    start: dict[str, float],
    end: dict[str, float],
    max_step_deg: float = MAX_STEP_DEG,
) -> list[dict[str, float]]:
    """Eased joint samples from ``start`` (excluded) to ``end`` (included)."""
    if all(abs(end[name] - start[name]) < 0.25 for name in end if name in start):
        return []
    count = segment_steps(start, end, max_step_deg)
    path: list[dict[str, float]] = []
    for sample in range(1, count + 1):
        blend = ease_cosine(sample / count)
        path.append(
            {
                name: (start[name] + blend * (end[name] - start[name])) if name in start else end[name]
                for name in end
            }
        )
    return path


def placed_squares(board: chess.Board, move: chess.Move) -> list[str]:
    """Board squares a successful ``move`` releases a piece onto."""
    if board.is_castling(move):
        _rook_from, rook_to = _castling_rook_squares(board, move)
        return [chess.square_name(move.to_square), rook_to]
    return [chess.square_name(move.to_square)]


def _touch_pairs(board: chess.Board, move: chess.Move) -> list[tuple[str, str]]:
    """``(source, dest)`` pairs. ``dest`` is ``"graveyard"`` for a captured piece."""
    pairs: list[tuple[str, str]] = []
    if board.is_en_passant(move):
        captured = move.to_square + (-8 if board.turn == chess.WHITE else 8)
        pairs.append((chess.square_name(captured), "graveyard"))
    elif board.is_capture(move):
        pairs.append((chess.square_name(move.to_square), "graveyard"))
    if board.is_castling(move):
        pairs.append((chess.square_name(move.from_square), chess.square_name(move.to_square)))
        pairs.append(_castling_rook_squares(board, move))
    else:
        pairs.append((chess.square_name(move.from_square), chess.square_name(move.to_square)))
    return pairs


def _castling_rook_squares(board: chess.Board, move: chess.Move) -> tuple[str, str]:
    if board.is_kingside_castling(move):
        if board.turn == chess.WHITE:
            return "h1", "f1"
        return "h8", "f8"
    if board.turn == chess.WHITE:
        return "a1", "d1"
    return "a8", "d8"
