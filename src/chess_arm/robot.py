"""Robot backends: an offline board simulator and a Cyberwave twin adapter.

:class:`RobotBackend` is the surface the controller drives. Both backends
execute a :class:`~chess_arm.planner.Trajectory`, return an RGB overhead
frame, and record an alert payload.

:class:`MockRobotBackend` moves pieces on a simulated table, can drop a
grasp on purpose, and renders the synthetic camera. Nothing here talks to
the network.

:class:`CyberwaveRobotBackend` is the live Cyberwave adapter. It only calls SDK
surfaces that are in the uploaded Cyberwave sources or the SO-101 picking
tutorial:

* ``Cyberwave()``, ``cw.twin(...)``, ``cw.affect("simulation")``
* ``controllable_joint_names(robot)`` or ``robot.get_controllable_joint_names()``
* ``robot.joints.set({name: angle, ...}, degrees=True)`` — one MQTT message
  for the whole pose (SDK 0.7 ``JointsHandle.set`` takes a mapping). Older
  SDKs only take ``set(name, angle, degrees=True)``; the backend falls back
  to one call per joint when the mapping form is refused. Degrees are
  opt-in because the SDK takes radians by default; passing ``degrees=True``
  explicitly is correct on both.
* ``robot.joints.calibration.get(robot_type="follower")`` (tutorial) or
  ``robot.get_calibration(robot_type="follower")`` (uploaded twin)
* encoder readback via ``joints.get()`` when that returns a radian dict
  (tutorial), otherwise ``joints.get_all()`` / ``joints.get(name)`` (uploaded
  ``JointController``). Empty telemetry raises; it is not treated as success.
* ``capture_frame("numpy")`` (BGR), with ``get_frame("numpy")`` and
  ``camera.read()`` as fallbacks present on camera twins
* ``robot.alerts.create(name=..., description=..., alert_type=..., severity=...,
  category=..., source_type=...)``

``cw.affect("simulation")`` starts a billable MuJoCo run. This class does
not connect until :meth:`CyberwaveRobotBackend.connect` is called, and the
offline demo never calls it.
"""

from __future__ import annotations

import atexit
import math
import os
import signal
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import chess
import numpy as np

from chess_arm.board import BoardGeometry
from chess_arm.kinematics import (
    CANONICAL_JOINTS,
    PARKED_POSE_DEG,
    JointLimits,
    limits_from_calibration_dict,
    so101_simulation_limits,
)
from chess_arm.planner import CARRY_EVENT, MAX_STEP_DEG, Spare, Trajectory, glide_path
from chess_arm.motion import joint_glide
from chess_arm.vision import Sprite, SyntheticOverheadCamera

GRASP_RADIUS_MM = 12.0


@runtime_checkable
class RobotBackend(Protocol):
    def execute(self, trajectory: Trajectory) -> None: ...

    def capture_frame(self) -> np.ndarray: ...

    def raise_alert(self, alert: dict[str, Any]) -> None: ...

    def joint_degrees(self) -> dict[str, float]: ...


@dataclass
class SimPiece:
    color: str
    kind: str
    x_mm: float
    y_mm: float
    square: str | None
    location: str


class MockRobotBackend:
    """Table, gripper, and overhead camera, with optional grasp-slip injection.

    Closing the gripper on a piece within :data:`GRASP_RADIUS_MM` of the
    grasp event picks it up. A configured slip leaves the piece where it
    is and consumes one failure. Opening the gripper releases the held
    piece at the release event's table point.
    """

    def __init__(
        self,
        geometry: BoardGeometry,
        fen: str | None = None,
        *,
        spares: list[Spare] | None = None,
        seed: int = 0,
        image_size: tuple[int, int] = (640, 640),
    ) -> None:
        self.geometry = geometry
        self.camera = SyntheticOverheadCamera(geometry, image_size=image_size, seed=seed)
        self.pieces: list[SimPiece] = []
        self.alerts: list[dict[str, Any]] = []
        self.trajectories: list[Trajectory] = []
        self.joints: dict[str, float] = {
            "1": 0.0,
            "2": 20.0,
            "3": -40.0,
            "4": 70.0,
            "5": 0.0,
            "6": 50.0,
        }
        self.slip_remaining = 0
        self.slips = 0
        self._holding: SimPiece | None = None
        self._load_fen(chess.Board() if fen is None else chess.Board(fen))
        for spare in spares or []:
            self.pieces.append(
                SimPiece(
                    color=spare.color,
                    kind=spare.kind,
                    x_mm=spare.point[0],
                    y_mm=spare.point[1],
                    square=None,
                    location="spare",
                )
            )

    def inject_grasp_slips(self, count: int) -> None:
        """The next ``count`` grasps that find a piece will fail to pick it up."""
        if count < 0:
            raise ValueError("slip count must be non-negative")
        self.slip_remaining = count

    def piece_on(self, square: str) -> SimPiece | None:
        for piece in self.pieces:
            if piece.location == "board" and piece.square == square:
                return piece
        return None

    def relocate(
        self,
        source: str,
        dest: str,
        set_aside: tuple[float, float, float] | None = None,
    ) -> None:
        """Human move on the physical board. An occupant of ``dest`` is removed.

        With ``set_aside`` the removed piece is stood at that table point (a
        tray slot the arm can reach); otherwise it leaves the table.
        """
        piece = self._require(source)
        occupant = self.piece_on(dest)
        if occupant is not None and occupant is not piece:
            occupant.square = None
            if set_aside is None:
                occupant.location = "stolen"
            else:
                occupant.location = "spare"
                occupant.x_mm, occupant.y_mm = set_aside[0], set_aside[1]
        x_mm, y_mm, _z = self.geometry.square_center_mm(dest)
        piece.x_mm = x_mm
        piece.y_mm = y_mm
        piece.square = dest
        piece.location = "board"

    def nudge(self, square: str, dx_mm: float, dy_mm: float) -> None:
        """Slide the piece on ``square`` off its centre by ``(dx, dy)`` mm."""
        piece = self._require(square)
        x_mm, y_mm, _z = self.geometry.square_center_mm(square)
        piece.x_mm = x_mm + dx_mm
        piece.y_mm = y_mm + dy_mm

    def add(self, square: str, color: str, kind: str = "p") -> None:
        """Sneak an extra piece onto an empty ``square``."""
        if self.piece_on(square) is not None:
            raise ValueError(f"{square} is not empty")
        x_mm, y_mm, _z = self.geometry.square_center_mm(square)
        self.pieces.append(SimPiece(color=color, kind=kind, x_mm=x_mm, y_mm=y_mm, square=square, location="board"))

    def swap(self, first: str, second: str) -> None:
        """Human cheat: trade the pieces on two occupied squares."""
        a = self._require(first)
        b = self._require(second)
        ax, ay, _z = self.geometry.square_center_mm(first)
        bx, by, _z = self.geometry.square_center_mm(second)
        a.x_mm, a.y_mm, a.square = bx, by, second
        b.x_mm, b.y_mm, b.square = ax, ay, first

    def steal(self, square: str) -> None:
        """Remove the piece on ``square`` from the table without a capture."""
        piece = self._require(square)
        piece.location = "stolen"
        piece.square = None

    def execute(self, trajectory: Trajectory) -> None:
        self.trajectories.append(trajectory)
        for pose in trajectory.poses:
            self.joints = dict(pose.joints)
            if pose.event == "grasp":
                self._grasp(pose.x_mm, pose.y_mm)
            elif pose.event == "release":
                self._release(pose.x_mm, pose.y_mm)

    def capture_frame(self) -> np.ndarray:
        sprites = [
            Sprite(piece.x_mm, piece.y_mm, piece.color)
            for piece in self.pieces
            if piece.location == "board"
        ]
        return self.camera.render(sprites)

    def raise_alert(self, alert: dict[str, Any]) -> None:
        self.alerts.append(dict(alert))

    def piece_at(self, x_mm: float, y_mm: float) -> bool:
        """Is a grasp-able piece within the gripper's reach of this table point?"""
        return self._nearest(x_mm, y_mm, ("board", "spare", "graveyard")) is not None

    def add_spare(self, square: str, color: str = "white") -> None:
        """Human cheat: sneak a stocked spare onto an empty board square."""
        for piece in self.pieces:
            if piece.location == "spare" and piece.color == color:
                x_mm, y_mm, _z = self.geometry.square_center_mm(square)
                piece.x_mm, piece.y_mm = x_mm, y_mm
                piece.square, piece.location = square, "board"
                return
        raise KeyError(f"no {color} spare in the tray")

    def joint_degrees(self) -> dict[str, float]:
        return dict(self.joints)

    def _grasp(self, x_mm: float, y_mm: float) -> None:
        if self._holding is not None:
            return
        nearest = self._nearest(x_mm, y_mm, ("board", "spare", "graveyard"))
        if nearest is None:
            return
        if self.slip_remaining > 0:
            self.slip_remaining -= 1
            self.slips += 1
            return
        nearest.location = "gripper"
        nearest.square = None
        self._holding = nearest

    def _release(self, x_mm: float, y_mm: float) -> None:
        piece = self._holding
        if piece is None:
            return
        piece.x_mm = x_mm
        piece.y_mm = y_mm
        square = self.geometry.mm_to_square(x_mm, y_mm)
        if square is None:
            piece.location = "graveyard"
            piece.square = None
        else:
            piece.location = "board"
            piece.square = square
        self._holding = None

    def _nearest(self, x_mm: float, y_mm: float, locations: tuple[str, ...]) -> SimPiece | None:
        best: SimPiece | None = None
        best_distance = GRASP_RADIUS_MM
        for piece in self.pieces:
            if piece.location not in locations:
                continue
            distance = math.hypot(piece.x_mm - x_mm, piece.y_mm - y_mm)
            if distance <= best_distance:
                best = piece
                best_distance = distance
        return best

    def _require(self, square: str) -> SimPiece:
        piece = self.piece_on(square)
        if piece is None:
            raise KeyError(f"no piece on {square}")
        return piece

    def _load_fen(self, board: chess.Board) -> None:
        for square, piece in board.piece_map().items():
            name = chess.square_name(square)
            x_mm, y_mm, _z = self.geometry.square_center_mm(name)
            self.pieces.append(
                SimPiece(
                    color="white" if piece.color == chess.WHITE else "black",
                    kind=piece.symbol().lower(),
                    x_mm=x_mm,
                    y_mm=y_mm,
                    square=name,
                    location="board",
                )
            )


def _canonical_name_map(robot: Any) -> dict[str, str]:
    """Map ``"1"`` .. ``"6"`` onto the twin's controllable joint names.

    The picking tutorial imports ``controllable_joint_names`` from
    ``cyberwave.twin.capabilities``. The uploaded twin source exposes the
    same list as ``Twin.get_controllable_joint_names`` (often ``_1`` .. ``_6``).
    Either list is zipped onto the canonical servo ids. A mismatch falls
    back to sending the canonical ids unchanged.
    """
    names: list[str] | None = None
    try:
        from cyberwave.twin.capabilities import controllable_joint_names

        discovered = controllable_joint_names(robot)
        if discovered:
            names = [str(name) for name in discovered]
    except Exception:
        names = None
    if not names:
        getter = getattr(robot, "get_controllable_joint_names", None)
        if callable(getter):
            try:
                names = [str(name) for name in getter()]
            except Exception:
                names = None
    if names and len(names) == len(CANONICAL_JOINTS):
        return dict(zip(CANONICAL_JOINTS, names))
    return {name: name for name in CANONICAL_JOINTS}


def _read_calibration(robot: Any) -> Any:
    """Follower calibration, from the tutorial handle or the uploaded twin method."""
    joints = getattr(robot, "joints", None)
    handle = getattr(joints, "calibration", None) if joints is not None else None
    if handle is not None and hasattr(handle, "get"):
        return handle.get(robot_type="follower")
    getter = getattr(robot, "get_calibration", None)
    if callable(getter):
        return getter(robot_type="follower")
    return None


def _calibration_mapping(calibration: Any) -> dict[str, dict[str, float]] | None:
    if calibration is None:
        return None
    data: Any
    if hasattr(calibration, "to_dict"):
        data = calibration.to_dict()
    elif hasattr(calibration, "joint_calibration"):
        raw = calibration.joint_calibration
        data = {"joint_calibration": _entries_to_dicts(raw)}
    elif isinstance(calibration, dict):
        data = calibration
    else:
        return None
    if not isinstance(data, dict):
        return None
    joint_map = data.get("joint_calibration", data.get("joints", data))
    if not isinstance(joint_map, dict):
        return None
    return _entries_to_dicts(joint_map)


def _entries_to_dicts(joint_map: Any) -> dict[str, dict[str, float]]:
    parsed: dict[str, dict[str, float]] = {}
    if not isinstance(joint_map, dict):
        return parsed
    for name, entry in joint_map.items():
        if hasattr(entry, "to_dict"):
            entry = entry.to_dict()
        elif not isinstance(entry, dict):
            values = {}
            for key in ("range_min", "range_max", "homing_offset", "drive_mode"):
                if hasattr(entry, key):
                    values[key] = getattr(entry, key)
            entry = values
        if isinstance(entry, dict) and "range_min" in entry and "range_max" in entry:
            parsed[str(name)] = {
                "range_min": float(entry["range_min"]),
                "range_max": float(entry["range_max"]),
            }
    return parsed


def _read_joint_radians(robot: Any, name_map: dict[str, str]) -> dict[str, float]:
    """Encoder radians keyed by the SDK joint name.

    The picking tutorial reads ``robot.joints.get()`` with no arguments and
    gets ``{sdk_name: radians}``. The uploaded ``JointController.get``
    requires a joint name and ``get_all`` returns the cached radian dict.
    A missing read raises. An empty dict is missing, not a confirmed pose.
    """
    joints = robot.joints
    raw: Any = None
    try:
        raw = joints.get()
    except TypeError:
        raw = None
    except Exception:
        # A per-joint get() raises when called with no name. Try the other
        # read paths before deciding there is no telemetry.
        raw = None
    if isinstance(raw, dict) and raw:
        return {str(name): float(value) for name, value in raw.items()}
    get_all = getattr(joints, "get_all", None)
    if callable(get_all):
        try:
            raw = get_all()
        except Exception:
            raw = None
        if isinstance(raw, dict) and raw:
            return {str(name): float(value) for name, value in raw.items()}
    measured: dict[str, float] = {}
    missing: list[str] = []
    for canonical, sdk_name in name_map.items():
        try:
            measured[sdk_name] = float(joints.get(sdk_name))
        except Exception:
            missing.append(canonical)
    if missing or not measured:
        absent = missing or list(name_map)
        raise RuntimeError(f"no telemetry for {absent}, cannot confirm the move")
    return measured


class CyberwaveRobotBackend:
    """Live Cyberwave adapter. Construct it, then :meth:`connect` when a twin should move.

    ``runtime_mode="simulation"`` is forwarded to ``cw.affect``, which starts
    a billable MuJoCo instance for the twin's environment. Use
    ``"playground"`` for the free kinematic simulator. Neither is contacted
    by unit tests that pass a fake client in.
    """

    def __init__(
        self,
        *,
        twin_id: str | None = None,
        asset_key: str | None = None,
        camera_twin_id: str | None = None,
        environment_id: str | None = None,
        runtime_mode: str = "simulation",
        client: Any = None,
        robot: Any = None,
        limits: JointLimits | None = None,
        encoder_tolerance_deg: float = 5.0,
        encoder_settle_s: float = 2.0,
        step_s: float = 1.0 / 35.0,
        max_step_deg: float = MAX_STEP_DEG,
        arrival_tolerance_deg: float = 4.0,
        arrival_timeout_s: float = 3.0,
        follow_every: int = 1,
        glide_deg_s: float = 70.0,
        glide_accel_deg_s2: float = 180.0,
        follow_delay_s: float = 0.15,
        event_delay_s: float = 0.45,
    ) -> None:
        if runtime_mode not in ("simulation", "sim", "mujoco", "playground", "live", "real-world"):
            raise ValueError(f"unsupported runtime mode {runtime_mode!r}")
        self.twin_id = twin_id
        self.asset_key = asset_key
        self.camera_twin_id = camera_twin_id
        self.environment_id = environment_id
        self.runtime_mode = runtime_mode
        self.encoder_tolerance_deg = encoder_tolerance_deg
        self.encoder_settle_s = encoder_settle_s
        # Real-time playback: one joint message every ``step_s`` seconds (20 Hz)
        # and no joint moves more than ``max_step_deg`` per message when the
        # backend glides between poses. ``step_s=0`` sends as fast as it can
        # (fake clients in tests).
        self.step_s = step_s
        self.max_step_deg = max_step_deg
        # Joint-space glides (to and from the parked pose): peak speed and
        # acceleration of their single smooth speed profile.
        self.glide_deg_s = glide_deg_s
        self.glide_accel_deg_s2 = glide_accel_deg_s2
        # Set-points go out on a fixed clock (one tick per step_s), never
        # faster than the SDK's 40 Hz per-joint limit, which silently drops
        # a message sent too soon after the previous one.
        self.min_send_gap_s = 0.026
        self._next_tick: float | None = None
        self._last_publish = 0.0
        # Commands reach the simulator about 0.33 s after they are sent and
        # it shows them as soon as it applies them. A carried piece follows
        # the gripper pose commanded follow_delay_s ago (its own teleport
        # takes a while to land too), and the lift and clear events are
        # applied event_delay_s after their sample, once the visible arm
        # is actually there.
        self.follow_delay_s = follow_delay_s
        self.event_delay_s = event_delay_s
        # How often the pieces next to a low gripper are stood back upright.
        self.hold_period_s = 0.5
        # A carried piece is streamed: carry_rate_hz teleports a second, each
        # aimed at where the planned gripper will be when it lands. A
        # teleport lands about 0.6 s after it is sent and the viewer shows a
        # joint command about 0.33 s after it is sent, so it aims at the
        # sample planned carry_lead_s after the one going out now.
        self.carry_rate_hz = 20.0
        self.carry_lead_s = 0.27
        self._live_poses: list = []
        self._live_index = 0
        self._release_at: list[int] = []
        self._hold_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hold")
        self._hold_future: Future | None = None
        # Carry and clear events, piece following and neighbour holds run on
        # a background thread during a live move. False keeps them in line
        # with the stream (tests that drive a fake clock).
        self.background_assist = True
        self._history: deque[tuple[float, dict[str, float]]] = deque(maxlen=200)
        # Measured joints from the simulator's joint-state stream (degrees,
        # canonical names) and when they arrived.
        self._telemetry: dict[str, float] | None = None
        self._telemetry_at = 0.0
        self._telemetry_lock = threading.Lock()
        self._assist_lock = threading.RLock()
        # The soft MuJoCo servo trails the commanded set-point, so a pose is
        # only "reached" once the encoders read within arrival_tolerance_deg
        # of it (or have stopped moving, for a steady offset such as sag under
        # gravity or a jaw stopped on a piece). encoder_tolerance_deg stays
        # the looser limit past which the move counts as failed.
        self.arrival_tolerance_deg = arrival_tolerance_deg
        self.arrival_timeout_s = arrival_timeout_s
        # While a piece is carried its twin follows the measured gripper every
        # follow_every joint samples (needs the assist's tip_locator).
        self.follow_every = max(1, int(follow_every))
        self.arrival_log: list[tuple[str, bool]] = []
        self._batch_joints = True
        self._last_command: dict[str, float] | None = None
        self._client = client
        self._robot = robot
        self._camera: Any = None
        self.limits = limits or so101_simulation_limits()
        self.name_map = {name: name for name in CANONICAL_JOINTS}
        self.alerts: list[dict[str, Any]] = []
        self.connected = False
        self.park_before_capture = True
        self.frame_attempts = 8
        self.frame_retry_delay_s = 0.5
        # Optional ``view_check(rgb) -> bool``: True when the board is unobstructed.
        self.view_check: Callable[[np.ndarray], bool] | None = None
        self.clear_view_timeout_s = 20.0
        self.sim_start_attempts = 3
        # Optional :class:`SimGraspAssist` that carries a grasped piece twin in MuJoCo.
        self.grasp_assist: "SimGraspAssist | None" = None
        self._owns_client = client is None
        self._stopped = False
        self._previous_sigint: Any = None
        self._sigint_installed = False

    @property
    def client(self) -> Any:
        if self._client is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        return self._client

    def connect(self) -> None:
        """Open the SDK client, resolve the twin, and ``affect`` the runtime.

        Billable when ``runtime_mode`` is a MuJoCo profile. ``Cyberwave()``
        is constructed with no ``workspace_id``: passing one made the SO-101
        catalog lookup fail with "asset not found". ``CYBERWAVE_WORKSPACE_ID``
        is hidden for that call for the same reason, then restored.

        Joint names come from the twin. Follower calibration replaces the
        catalog stops when it actually contains ranges. A fresh simulated
        twin returns an empty calibration, and the catalog URDF limits stay.
        """
        if self._client is None:
            self._client = open_cyberwave_client()
            self._owns_client = True
        if self._robot is None:
            kwargs: dict[str, Any] = {}
            if self.twin_id:
                kwargs["twin_id"] = self.twin_id
            else:
                kwargs["asset_key"] = self.asset_key or "the-robot-studio/so101"
            self._robot = self._client.twin(**kwargs)
        env_id = (
            self.environment_id
            or getattr(self._robot, "environment_id", None)
            or getattr(getattr(self._client, "config", None), "environment_id", None)
        )
        if env_id:
            self.environment_id = env_id
            if self.runtime_mode in ("simulation", "sim", "mujoco"):
                self._park_rest_pose()
                self._ensure_simulation_active(env_id)
                # MuJoCo spawns the arm from the stored (parked) joint state.
                self._last_command = {k: float(v) for k, v in PARKED_POSE_DEG.items()}
            try:
                self._client.affect(self.runtime_mode, environment_id=env_id)
            except TypeError:
                self._client.affect(self.runtime_mode)
        else:
            self._client.affect(self.runtime_mode)
        if self.camera_twin_id:
            self._camera = self._client.twin(twin_id=self.camera_twin_id)
        self.name_map = _canonical_name_map(self._robot)
        self._subscribe_telemetry()
        try:
            calibration = _read_calibration(self._robot)
            mapping = _calibration_mapping(calibration)
        except Exception:
            mapping = None
        if mapping:
            self.limits = limits_from_calibration_dict(mapping)
        else:
            self.limits = so101_simulation_limits()
        self.connected = True
        if self._owns_client and self.runtime_mode in ("simulation", "sim", "mujoco"):
            self._install_shutdown_hooks()

    def move_joints(
        self, joints_deg: dict[str, float], *, verify: bool = True, glide: bool = True
    ) -> None:
        """Command a pose in canonical degrees and, by default, read the encoders back.

        When the arm's last commanded pose is known the move glides there in
        eased, paced steps instead of one jump: a single set-point step makes
        the soft MuJoCo servo whip the arm across the board.
        """
        if self._robot is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        commanded = self.limits.clamp(joints_deg)
        if glide:
            self._glide_to(commanded)
        self._send(commanded)
        if verify:
            self._require_encoders({name: commanded[name] for name in commanded if name in CANONICAL_JOINTS})

    def park(self) -> None:
        """Swing the arm off to +x so it is not under the overhead camera."""
        self.move_joints(PARKED_POSE_DEG)

    def _send(self, commanded: dict[str, float]) -> None:
        """Publish one pose: a single batched MQTT message, then wait one step.

        ``robot.joints.set`` with a ``{joint: degrees}`` mapping is one
        message; calling it once per joint was six resolves and six
        publishes per sample. The per-joint form is only the fallback for
        SDKs that refuse the mapping.
        """
        # degrees=True is required: the SDK treats a bare number as radians,
        # so 30 degrees would go out as 30 radians.
        named = {
            self.name_map.get(name, name): float(commanded[name])
            for name in CANONICAL_JOINTS
            if name in commanded
        }
        self._pace()
        sent = False
        if self._batch_joints:
            try:
                self._robot.joints.set(named, degrees=True)
                sent = True
            except TypeError:
                self._batch_joints = False
        if not sent:
            for sdk_name, degrees in named.items():
                self._robot.joints.set(sdk_name, degrees, degrees=True)
        self._last_command = {**(self._last_command or {}), **{k: float(v) for k, v in commanded.items()}}
        self._history.append((time.monotonic(), dict(self._last_command)))

    def _glide_to(self, target: dict[str, float]) -> None:
        """Eased, paced path from the last commanded pose to ``target`` (excluded)."""
        if self._last_command is None or self.step_s <= 0:
            return
        start = {name: self._last_command[name] for name in target if name in self._last_command}
        for sample in joint_glide(start, target, self.glide_deg_s, self.glide_accel_deg_s2, self.step_s)[:-1]:
            self._send(sample)

    def _pace(self) -> None:
        """Wait for the next control tick, so set-points go out evenly spaced."""
        if self.step_s <= 0:
            return
        now = time.monotonic()
        if self._next_tick is None or now - self._next_tick > 0.25:
            # First sample, or the stream paused (an arrival wait): restart the clock.
            self._next_tick = now
        delay = max(self._next_tick - now, self._last_publish + self.min_send_gap_s - now)
        if delay > 0:
            time.sleep(delay)
        self._last_publish = time.monotonic()
        self._next_tick += self.step_s

    def _subscribe_telemetry(self) -> None:
        """Listen to the simulator's measured joint states, if the SDK offers them."""
        subscribe = getattr(self._robot, "subscribe_joints", None)
        if subscribe is None:
            return
        inverse = {sdk: canonical for canonical, sdk in self.name_map.items()}

        def on_update(*args: Any) -> None:
            body = args[-1] if args else None
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8", "replace")
            if isinstance(body, str):
                try:
                    import json

                    body = json.loads(body)
                except ValueError:
                    return
            if not isinstance(body, dict) or not isinstance(body.get("positions"), dict):
                return  # our own commands echo back without "positions"
            measured = {
                inverse.get(str(name), str(name)): math.degrees(float(value))
                for name, value in body["positions"].items()
            }
            with self._telemetry_lock:
                self._telemetry = measured
                self._telemetry_at = time.monotonic()

        try:
            subscribe(on_update)
        except Exception:
            return

    def _measured(self, max_age_s: float = 1.0) -> dict[str, float] | None:
        with self._telemetry_lock:
            if self._telemetry is None or time.monotonic() - self._telemetry_at > max_age_s:
                return None
            return dict(self._telemetry)

    def _commanded_at(self, delay_s: float) -> dict[str, float] | None:
        """The pose commanded ``delay_s`` ago (the latest one if the history is shorter)."""
        if not self._history:
            return None
        cutoff = time.monotonic() - delay_s
        chosen = self._history[0][1]
        for stamp, joints in self._history:
            if stamp > cutoff:
                break
            chosen = joints
        return dict(chosen)

    def wait_for_arrival(
        self,
        expected_deg: dict[str, float],
        *,
        timeout_s: float | None = None,
        strict: bool = False,
    ) -> bool:
        """Block until the encoders read the arm at expected_deg; True when it arrived.

        Arrived means every joint is within arrival_tolerance_deg, or the
        arm has stopped moving (a few identical reads in a row) within the looser
        encoder_tolerance_deg: a soft servo that sags or a jaw stopped on a
        piece never reaches the set-point exactly. Gives up after timeout_s
        and returns False. Missing telemetry returns False, or raises when
        strict. Nothing here moves the arm.
        """
        wait = self.arrival_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + wait
        previous: dict[str, float] | None = None
        still = 0
        while True:
            try:
                measured = self.joint_degrees()
            except Exception:
                if strict:
                    raise
                return False
            errors = {name: abs(measured[name] - want) for name, want in expected_deg.items() if name in measured}
            if not errors:
                if strict:
                    raise RuntimeError(f"no telemetry for {sorted(expected_deg)}, cannot confirm the move")
                return False
            worst = max(errors.values())
            if worst <= self.arrival_tolerance_deg:
                return True
            if previous is not None and max(abs(measured[name] - previous[name]) for name in errors) < 0.25:
                still += 1
            else:
                still = 0
            if still >= 4:
                return worst <= self.encoder_tolerance_deg
            if self.step_s <= 0 or time.monotonic() >= deadline:
                return False
            previous = measured
            time.sleep(0.05)

    def execute(self, trajectory: Trajectory) -> None:
        """Stream a trajectory on a fixed clock; stop only where the jaws must be at the piece.

        Every sample goes out one control tick after the previous one. The
        arm is only held for a real arrival check (read back from the
        simulator's measured joints) at a ``verify`` sample, which is the
        gripper at the piece before the jaws close or open, and at the
        ``grasp`` and ``release`` events. A carry or clear event does not
        stop the stream: with a live clock it is handed to a background
        thread that applies it once the visible arm is there, and that
        thread also keeps a carried piece under the gripper. Without a
        clock (``step_s`` 0, tests) events are applied in line as before.
        """
        if self._robot is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        assist = self.grasp_assist
        if assist is not None and hasattr(assist, "begin_trajectory"):
            assist.begin_trajectory()
        threaded = assist is not None and self.step_s > 0 and self.background_assist
        deferred: list[tuple[float, str, float, float]] = []
        stop = threading.Event()
        worker: threading.Thread | None = None
        if threaded:
            worker = threading.Thread(
                target=self._assist_loop, args=(assist, deferred, stop), name="grasp-assist", daemon=True
            )
            worker.start()
        last: dict[str, float] | None = None
        samples = 0
        try:
            if trajectory.poses:
                # Lead in from wherever the arm is (usually parked).
                self._glide_to(self.limits.clamp(trajectory.poses[0].joints))
            self._live_poses = list(trajectory.poses)
            self._release_at = [i for i, p in enumerate(self._live_poses) if p.event == "release"]
            for index, pose in enumerate(trajectory.poses):
                commanded = self.limits.clamp(pose.joints)
                self._live_index = index
                self._send(commanded)
                last = commanded
                samples += 1
                if pose.hold_s > 0 and self.step_s > 0:
                    time.sleep(pose.hold_s)
                    self._next_tick = None
                if pose.verify:
                    arrived = self.wait_for_arrival(commanded)
                    self.arrival_log.append((pose.label, arrived))
                    self._require_encoders(commanded)
                    self._next_tick = None
                if pose.event is None:
                    if not threaded and assist is not None and samples % self.follow_every == 0:
                        self._follow_carried(assist)
                    continue
                if threaded and pose.event in (CARRY_EVENT, "clear"):
                    with self._assist_lock:
                        deferred.append((time.monotonic() + self.event_delay_s, pose.event, pose.x_mm, pose.y_mm))
                    continue
                if threaded:
                    # Lift and clear events still queued must land first.
                    self._drain(assist, deferred, wait=True)
                if not threaded and pose.event == CARRY_EVENT and self._carry_follows(assist):
                    self._follow_carried(assist)
                    continue
                # Wait for the arm itself, not the command: the teleport must
                # land where the gripper actually is.
                arrived = self.wait_for_arrival(commanded)
                self.arrival_log.append((pose.label, arrived))
                self._next_tick = None
                if pose.event != CARRY_EVENT:
                    self._require_encoders(commanded)
                if assist is not None:
                    with self._assist_lock:
                        assist.on_event(pose.event, pose.x_mm, pose.y_mm)
            if threaded:
                self._drain(assist, deferred, wait=True)
            if last is not None:
                self._require_encoders(last)
        except BaseException:
            stop.set()
            if worker is not None:
                worker.join(timeout=2.0)
            if assist is not None and hasattr(assist, "recover"):
                with self._assist_lock:
                    assist.recover()
            raise
        stop.set()
        if worker is not None:
            worker.join(timeout=2.0)
        if assist is not None and hasattr(assist, "settle_recent"):
            if self.park_before_capture:
                self.park()
            assist.settle_recent()

    def _drain(self, assist: Any, deferred: list, *, wait: bool) -> None:
        """Apply queued lift and clear events, waiting for the ones not yet due when ``wait``."""
        while True:
            with self._assist_lock:
                if not deferred:
                    return
                due, event, x_mm, y_mm = deferred[0]
                now = time.monotonic()
                if due <= now:
                    deferred.pop(0)
                    assist.on_event(event, x_mm, y_mm)
                    continue
            if not wait:
                return
            time.sleep(min(0.05, max(0.0, due - now)))

    def _lookahead_tip(self, locate: Any) -> tuple[float, float, float] | None:
        """Planned gripper point carry_lead_s ahead of the sample going out, never past the release."""
        poses = self._live_poses
        if not poses:
            return None
        index = self._live_index
        ahead = index + max(0, round(self.carry_lead_s / self.step_s)) if self.step_s > 0 else index
        stop_at = next((r for r in self._release_at if r >= index), len(poses) - 1)
        tip = locate(poses[min(ahead, stop_at, len(poses) - 1)].joints)
        if tip is None or len(tip) < 3:
            return None
        return float(tip[0]), float(tip[1]), float(tip[2])

    def _assist_loop(self, assist: Any, deferred: list, stop: threading.Event) -> None:
        """Background: apply due events, stream a carried piece, hold the pieces near a low gripper."""
        period = 1.0 / self.carry_rate_hz
        last_hold = 0.0
        hold = getattr(assist, "hold_neighbours", None)
        locate = getattr(assist, "tip_locator", None)
        track = getattr(assist, "track", None)
        next_tick = time.monotonic()
        while not stop.is_set():
            try:
                self._drain(assist, deferred, wait=False)
                if locate is not None and track is not None and getattr(assist, "held", None) is not None:
                    tip = self._lookahead_tip(locate)
                    if tip is not None:
                        with self._assist_lock:
                            track(*tip)
                now = time.monotonic()
                if hold is not None and locate is not None and now - last_hold >= self.hold_period_s:
                    busy = self._hold_future is not None and not self._hold_future.done()
                    if not busy and self._live_poses:
                        tip = locate(self._live_poses[self._live_index].joints)
                        if tip is not None and len(tip) >= 3:
                            last_hold = now
                            # Its own worker: holding neighbours never delays the carried piece.
                            self._hold_future = self._hold_pool.submit(
                                hold, float(tip[0]), float(tip[1]), float(tip[2])
                            )
            except Exception:
                pass
            next_tick += period
            stop.wait(max(0.0, next_tick - time.monotonic()))

    @staticmethod
    def _carry_follows(assist: Any) -> bool:
        """True once a lifted piece tracks the measured gripper (after the lift waypoint)."""
        return (
            assist is not None
            and getattr(assist, "held", None) is not None
            and bool(getattr(assist, "_riding", False))
            and getattr(assist, "tip_locator", None) is not None
        )

    def _follow_carried(self, assist: Any) -> None:
        """Keep a carried piece under the measured gripper; never fails the move."""
        follow = getattr(assist, "follow", None)
        if follow is None or getattr(assist, "held", None) is None:
            return
        try:
            follow(self.joint_degrees())
        except Exception:
            return

    def capture_frame(self) -> np.ndarray:
        """One overhead frame as RGB, taken from the parked pose.

        MuJoCo's first ``latest-frame`` call often 404s with "no frame
        available" until the sim is serving. That error is retried.
        Simulated frames come back 640×360; any 3-channel array is accepted.
        SDK arrays are BGR and are swapped to RGB. The arm is parked first
        because the all-zero pose sticks straight up under the camera and
        hides the board.
        """
        source = self._camera if self._camera is not None else self._robot
        if source is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        if self.park_before_capture:
            self.park()
        deadline = time.monotonic() + max(0.0, self.clear_view_timeout_s)
        while True:
            frame = self._grab_rgb(source)
            if self.view_check is None or self.view_check(frame):
                return frame
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "the overhead view of the board is still blocked "
                    f"{self.clear_view_timeout_s:.0f}s after parking; the arm (or a hand) "
                    "is between the camera and the board"
                )
            time.sleep(1.0)

    def _grab_rgb(self, source: Any) -> np.ndarray:
        twins_api = getattr(self._client, "twins", None) if self._client is not None else None
        cam_id = self.camera_twin_id or getattr(source, "uuid", None) or getattr(source, "id", None)
        if (
            self.runtime_mode in ("simulation", "sim", "mujoco")
            and twins_api is not None
            and hasattr(twins_api, "get_latest_frame")
            and cam_id
        ):
            frame = _grab_sim_frame_with_retry(
                twins_api,
                str(cam_id),
                attempts=max(self.frame_attempts, 10),
                delay_s=max(self.frame_retry_delay_s, 1.5),
            )
        else:
            frame = _grab_frame_with_retry(
                source,
                attempts=self.frame_attempts,
                delay_s=self.frame_retry_delay_s,
            )
        if frame.ndim == 3 and frame.shape[2] == 3:
            return np.ascontiguousarray(frame[..., ::-1])
        return frame

    def close(self) -> None:
        """Stop the MuJoCo run, once. Safe to call from ``finally`` and from atexit."""
        if self._stopped:
            return
        self._stopped = True
        self._restore_sigint()
        self._stop_simulation()

    def _park_rest_pose(self) -> None:
        """Store the parked pose as the twin's joint state before MuJoCo starts.

        MuJoCo spawns the arm from the twin's stored joint state. The all-zero
        pose lies straight across the board under the overhead camera, so a
        frame grabbed before the first MQTT command lands sees the arm, not
        the pieces. Parking the stored state means the sim starts clear.
        Best effort over REST; a failure here is not fatal.
        """
        twins_api = getattr(self._client, "twins", None)
        twin_id = self.twin_id or getattr(self._robot, "uuid", None)
        if twins_api is None or not twin_id or not hasattr(twins_api, "update_joint_state"):
            return
        for canonical, degrees in PARKED_POSE_DEG.items():
            sdk_name = self.name_map.get(canonical, "_" + canonical)
            if not str(sdk_name).startswith("_"):
                sdk_name = "_" + canonical
            try:
                twins_api.update_joint_state(str(twin_id), sdk_name, math.radians(float(degrees)))
            except Exception:
                return

    def _ensure_simulation_active(self, env_id: str) -> None:
        environments = getattr(self._client, "environments", None)
        simulations = getattr(environments, "simulations", None)
        if simulations is None or not hasattr(simulations, "start"):
            return
        active = None
        if hasattr(simulations, "get_active"):
            try:
                active = simulations.get_active(env_id)
            except Exception:
                active = None
        if active is None:
            for attempt in range(1, self.sim_start_attempts + 1):
                sim = simulations.start(env_id, backend="mujoco", duration=600)
                if hasattr(sim, "wait_until_active"):
                    try:
                        sim.wait_until_active(timeout=240)
                    except TypeError:
                        sim.wait_until_active()
                    except Exception:
                        pass
                if self._wait_until_ready(simulations, env_id):
                    break
                # MuJoCo occasionally fails during startup on the server side
                # (for example "Too many open files"); start a fresh run.
                print(f"MuJoCo failed to start (attempt {attempt}); retrying")
                time.sleep(3.0)
            else:
                raise RuntimeError(f"MuJoCo did not start after {self.sim_start_attempts} attempts")
            time.sleep(3.0)

    def _wait_until_ready(self, simulations: Any, env_id: str, timeout_s: float = 240.0) -> bool:
        """Poll the newest run until ``simulation_ready`` (True) or a failed status (False)."""
        if not hasattr(simulations, "list"):
            return True
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                runs = simulations.list(env_id)
            except Exception:
                return True
            raw = getattr(runs[0], "raw", None) if runs else None
            if not isinstance(raw, dict):
                return True
            if raw.get("simulation_ready"):
                return True
            if raw.get("status") in ("failed", "stopped", "error"):
                return False
            time.sleep(3.0)
        return False

    def _stop_simulation(self) -> None:
        if self._client is None or self.runtime_mode not in ("simulation", "sim", "mujoco"):
            return
        environments = getattr(self._client, "environments", None)
        simulations = getattr(environments, "simulations", None)
        if simulations is None or not hasattr(simulations, "get_active"):
            return
        env_id = self.environment_id or getattr(getattr(self._client, "config", None), "environment_id", None)
        if not env_id and self._robot is not None:
            env_id = getattr(self._robot, "environment_id", None)
        if not env_id:
            return
        try:
            active = simulations.get_active(env_id)
        except Exception:
            return
        if active is not None and hasattr(active, "stop"):
            try:
                active.stop()
            except Exception:
                return

    def _install_shutdown_hooks(self) -> None:
        if self._sigint_installed:
            return
        self._previous_sigint = signal.getsignal(signal.SIGINT)

        def _on_sigint(signum: int, frame: Any) -> None:
            self.close()
            previous = self._previous_sigint
            if callable(previous) and previous not in (signal.SIG_DFL, signal.SIG_IGN):
                previous(signum, frame)
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _on_sigint)
        atexit.register(self.close)
        self._sigint_installed = True

    def _restore_sigint(self) -> None:
        if not self._sigint_installed:
            return
        signal.signal(signal.SIGINT, self._previous_sigint)
        self._sigint_installed = False

    def piece_at(self, x_mm: float, y_mm: float) -> bool | None:
        """Is a piece twin tracked at this table point? ``None`` when nothing is tracked."""
        assist = self.grasp_assist
        if assist is None:
            return None
        return assist.nearest(x_mm, y_mm) is not None

    def raise_alert(self, alert: dict[str, Any]) -> None:
        if self._robot is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        payload = dict(alert)
        payload["source_type"] = _source_type_for_mode(self.runtime_mode)
        self.alerts.append(payload)
        # alerts.create has no `message` argument; details belong in description.
        self._robot.alerts.create(
            name=payload["name"],
            description=payload.get("description", ""),
            alert_type=payload.get("alert_type", ""),
            severity=payload.get("severity", "warning"),
            category=payload.get("category", "business"),
            source_type=payload["source_type"],
        )

    def joint_degrees(self) -> dict[str, float]:
        if self._robot is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        measured = self._measured()
        if measured is not None:
            return measured
        radians = _read_joint_radians(self._robot, self.name_map)
        inverse = {sdk: canonical for canonical, sdk in self.name_map.items()}
        return {
            inverse.get(name, name): math.degrees(value) for name, value in radians.items()
        }

    def verify_encoders(self, expected_deg: dict[str, float]) -> dict[str, float]:
        """Return joints whose readback disagrees by more than the tolerance.

        Raises when telemetry is missing. An empty dict means the arm is
        where it was commanded, within ``encoder_tolerance_deg``.
        """
        if self._robot is None:
            raise RuntimeError("CyberwaveRobotBackend.connect() has not been called")
        measured = self.joint_degrees()
        missing = [name for name in expected_deg if name not in measured]
        if missing:
            raise RuntimeError(f"no telemetry for {missing}, cannot confirm the move")
        return {
            name: measured[name] - want
            for name, want in expected_deg.items()
            if abs(measured[name] - want) > self.encoder_tolerance_deg
        }

    def _require_encoders(self, expected_deg: dict[str, float]) -> None:
        drift = self.verify_encoders(expected_deg)
        if drift and self.step_s > 0 and self.encoder_settle_s > 0:
            deadline = time.monotonic() + self.encoder_settle_s
            while drift and time.monotonic() < deadline:
                time.sleep(0.1)
                drift = self.verify_encoders(expected_deg)
        if drift:
            detail = ", ".join(f"{name}={error:+.2f} deg" for name, error in sorted(drift.items()))
            raise RuntimeError(f"encoder drift after command: {detail}")


def open_cyberwave_client() -> Any:
    """``Cyberwave()`` with no workspace id.

    Passing ``workspace_id`` (or leaving ``CYBERWAVE_WORKSPACE_ID`` set, which
    the SDK copies into the client) made ``the-robot-studio/so101`` resolve
    as "asset not found". The variable is restored after construction.
    """
    saved = os.environ.pop("CYBERWAVE_WORKSPACE_ID", None)
    try:
        from cyberwave import Cyberwave

        return Cyberwave()
    finally:
        if saved is not None:
            os.environ["CYBERWAVE_WORKSPACE_ID"] = saved


def _grab_frame(source: Any) -> Any:
    if hasattr(source, "capture_frame"):
        return source.capture_frame("numpy")
    if hasattr(source, "get_frame"):
        return source.get_frame("numpy")
    camera = getattr(source, "camera", None)
    if camera is not None and hasattr(camera, "read"):
        return camera.read()
    raise RuntimeError("twin has no capture_frame, get_frame, or camera.read")


def _missing_frame(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "404" in text or "no frame" in text or "not available" in text


def _grab_frame_with_retry(source: Any, *, attempts: int, delay_s: float) -> np.ndarray:
    last: BaseException | None = None
    for attempt in range(max(1, attempts)):
        try:
            frame = _grab_frame(source)
        except Exception as exc:
            last = exc
            if _missing_frame(exc) and attempt + 1 < attempts:
                if delay_s > 0:
                    time.sleep(delay_s)
                continue
            raise
        if isinstance(frame, np.ndarray) and frame.size:
            return frame
        last = RuntimeError("no frame available")
        if attempt + 1 < attempts and delay_s > 0:
            time.sleep(delay_s)
    raise RuntimeError(f"no frame available after {attempts} attempts") from last


def _source_type_for_mode(mode: str) -> str:
    if mode in ("live", "real-world", "real"):
        return "edge"
    return "simulation"


def _grab_sim_frame_with_retry(
    twins_api: Any,
    twin_id: str,
    *,
    attempts: int,
    delay_s: float,
) -> np.ndarray:
    import cv2

    last: BaseException | None = None
    for attempt in range(max(1, attempts)):
        try:
            raw = twins_api.get_latest_frame(
                twin_id,
                source_type="sim",
                _request_timeout=(10, 30),
            )
        except Exception as exc:
            last = exc
            if _missing_frame(exc) and attempt + 1 < attempts:
                if delay_s > 0:
                    time.sleep(delay_s)
                continue
            raise
        if isinstance(raw, (bytes, bytearray)) and raw:
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if isinstance(img, np.ndarray) and img.size:
                return img
        elif isinstance(raw, np.ndarray) and raw.size:
            return raw
        last = RuntimeError("no frame available")
        if attempt + 1 < attempts and delay_s > 0:
            time.sleep(delay_s)
    raise RuntimeError(f"no sim frame available after {attempts} attempts") from last


class SimGraspAssist:
    """Carry the grasped chess piece twin in MuJoCo, without touching the gripper.

    The SO-101 jaws and a 22 g piece are not a reliable physical grasp in
    MuJoCo, so in simulation the piece nearest a ``grasp`` event is carried
    by the simulation teleport API
    (``twins.api.src_app_api_twins_teleport_twin_in_simulation``).

    The teleports are timed so they never put a piece into, or leave it
    beside, a moving or closing gripper:

    * ``grasp`` (jaws closed and dwelt): the piece is marked as held and
      stays on its square; it is not parked anywhere else, so the viewer
      never shows it lying on the table. The first carry waypoint, right
      after the lift, picks it up from there.
    * ``carry`` (three sparse waypoints per transfer: above the source
      square right after the lift, the middle of the transit, and the
      hover above the destination): the held piece is stood upright just
      under the closed jaws, at :meth:`carry_z` (its top
      ``carry_top_m`` above the playing surface, below the fingertips), so
      on video it visibly lifts, travels with the arm and comes down.
      These teleports go out on a background worker (latest-wins, never
      queued behind each other) so the 20 Hz joint stream never waits on
      REST. No ``edit_position`` is written in flight.
    * ``release`` (jaws open): nothing is teleported; the arm is still
      around the square.
    * ``clear`` (arm back at transit height): the piece is stood upright on
      the destination square at its exact resting height, with no jaw near.

    No ``edit_position`` (REST, and a Cyberwave UI toast) and no sleep happen
    while the arm is moving; the stored placement is written once, in
    :meth:`settle_recent`, after the arm has parked. ``edit_position`` only
    rewrites the stored placement, which a running MuJoCo does not pick up;
    it is still written so the next run starts from the same layout. Human
    sabotage in the demo goes through :meth:`move` so the assist always
    knows where every piece twin is. Coordinates are world millimetres;
    ``z`` arguments are metres.

    Every piece twin shares one origin convention (base centre), so the
    resting ``z`` is a function of what is underneath: the playing surface
    (``board_z_m``), a tray's felt (``felt_z_m`` inside ``felt_rects_mm``),
    or the table (``table_z_m``). Each is 0.3 mm above the surface so a
    teleported piece settles instead of starting inside it.
    """

    def __init__(
        self,
        client: Any,
        positions_mm: dict[str, tuple[float, float]],
        *,
        on_board: Callable[[float, float], bool],
        board_z_m: float,
        table_z_m: float,
        capture_radius_mm: float = 14.0,
        settle_s: float = 1.5,
        felt_z_m: float | None = None,
        felt_rects_mm: tuple[tuple[float, float, float, float], ...] = (),
        hold_bay_mm: tuple[float, float] = (350.0, 150.0),
        piece_heights_m: dict[str, float] | None = None,
        carry_top_m: float = 0.060,
        carry_min_lift_m: float = 0.015,
        async_carry: bool = True,
        tip_locator: Callable[[dict[str, float]], tuple[float, ...] | None] | None = None,
        grip_height_mm: float = 15.0,
    ) -> None:
        self.client = client
        # joints_deg -> (x_mm, y_mm) or (x_mm, y_mm, z_mm): world position of
        # the grasp centre from forward kinematics (z above the board), so a
        # carried piece can follow the measured arm, height included.
        self.tip_locator = tip_locator
        # How far above its base the jaws hold a piece (the grasp height).
        self.grip_height_mm = grip_height_mm
        # Neighbour hold: while the gripper is low (grasp centre below
        # pin_below_mm above the board) the pieces within pin_radius_mm of it
        # are stood back upright on their tracked spots now and then, so a
        # jaw brushing them cannot rock or tip them. The piece being
        # gripped, carried or just released is never touched.
        self.pin_radius_mm = 42.0
        self.pin_below_mm = 30.0
        self.pin_max = 2
        self.pin_log: list[str] = []
        self._riding = False
        # Streaming carry (see track): teleports in flight at once, and how
        # far above the jaws each is aimed so the short fall between two
        # landings centres on the grip point instead of dropping below it.
        self.stream_workers = 16
        self.stream_lift_mm = 6.0
        self._stream_pool: ThreadPoolExecutor | None = None
        self._stream_futures: set[Future] = set()
        self._streamed = False
        self.piece_heights_m = {str(k): float(v) for k, v in (piece_heights_m or {}).items()}
        self.carry_top_m = carry_top_m
        self.carry_min_lift_m = carry_min_lift_m
        self.carry_log: list[tuple[str, float, float, float]] = []
        self._carry_lock = threading.Lock()
        self._carry_latest: tuple[str, float, float, float] | None = None
        self._carry_future: Future | None = None
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="carry") if async_carry else None
        )
        self.positions = {str(k): (float(v[0]), float(v[1])) for k, v in positions_mm.items()}
        self.on_board = on_board
        self.board_z_m = board_z_m
        self.table_z_m = table_z_m
        self.felt_z_m = felt_z_m
        self.felt_rects_mm = tuple(felt_rects_mm)
        self.hold_bay_mm = (float(hold_bay_mm[0]), float(hold_bay_mm[1]))
        self.capture_radius_mm = capture_radius_mm
        self.settle_s = settle_s
        self.held: str | None = None
        self.log: list[str] = []
        self._recent: list[tuple[str, float, float]] = []
        self._pending: tuple[str, float, float] | None = None

    def surface_z(self, x_mm: float, y_mm: float) -> float:
        if self.on_board(x_mm, y_mm):
            return self.board_z_m
        if self.felt_z_m is not None:
            for x0, x1, y0, y1 in self.felt_rects_mm:
                if x0 <= x_mm <= x1 and y0 <= y_mm <= y1:
                    return self.felt_z_m
        return self.table_z_m

    def carry_z(self, twin_id: str) -> float:
        """Base height (m) for a carried piece: its top ``carry_top_m`` above the board.

        The tool point is 75 mm above the board in transit and the
        fingertips reach a little below it, so the piece is held just
        under the closed jaws instead of inside them. Short pieces ride
        higher; every piece is lifted at least ``carry_min_lift_m``.
        """
        height = self.piece_heights_m.get(str(twin_id), 0.034)
        lift = max(self.carry_min_lift_m, self.carry_top_m - height)
        return self.board_z_m + lift

    def _carry_worker(self) -> None:
        with self._carry_lock:
            latest, self._carry_latest = self._carry_latest, None
        if latest is None:
            return
        twin_id, x_mm, y_mm, z_m = latest
        try:
            self._teleport(twin_id, x_mm, y_mm, z_m)
        except Exception as exc:  # a dropped visual must not abort the move
            self.log.append(f"carry teleport failed: {exc}")

    def follow(self, joints_deg: dict[str, float]) -> bool:
        """Put the carried piece under the gripper's measured position. True when sent.

        Only after the first carry waypoint (the piece stays on its square
        while the jaws close and lift) and only with a tip_locator. When the
        locator gives a height, the piece keeps the height it had in the
        jaws (grip point ``grip_height_mm`` above its base), so it goes up
        and down with the gripper instead of the jaws pushing into it.
        It never goes below the surface it is over.
        """
        if self.held is None or not self._riding or self.tip_locator is None:
            return False
        tip = self.tip_locator(joints_deg)
        if tip is None:
            return False
        x_mm, y_mm = float(tip[0]), float(tip[1])
        if len(tip) >= 3:
            surface = self.surface_z(x_mm, y_mm)
            z_m = max(surface, self.board_z_m + (float(tip[2]) - self.grip_height_mm) / 1000.0)
        else:
            z_m = self.carry_z(self.held)
        self._queue_teleport(self.held, x_mm, y_mm, z_m)
        return True

    def track(self, x_mm: float, y_mm: float, z_mm: float) -> bool:
        """Send the held piece towards the grasp point (x, y, z above the board). True when sent.

        Called many times a second from the moment the jaws close until
        they open, with the point the gripper will be at when the teleport
        lands. Unlike :meth:`follow`, requests are not coalesced: several are
        in flight at once, because one teleport takes about 0.6 s and a
        piece left alone that long falls back to the board.
        """
        if self.held is None:
            return False
        surface = self.surface_z(x_mm, y_mm)
        lift = max(0.0, min(self.stream_lift_mm, z_mm - self.grip_height_mm))
        z_m = max(surface, self.board_z_m + (z_mm - self.grip_height_mm + lift) / 1000.0)
        twin_id = self.held
        self._streamed = True
        if self._stream_pool is None:
            self._stream_pool = ThreadPoolExecutor(max_workers=self.stream_workers, thread_name_prefix="stream")

        def send() -> None:
            try:
                self._teleport(twin_id, x_mm, y_mm, z_m)
            except Exception as exc:  # a dropped frame must not abort the move
                self.log.append(f"stream teleport failed: {exc}")

        future = self._stream_pool.submit(send)
        self._stream_futures.add(future)
        future.add_done_callback(self._stream_futures.discard)
        return True

    def hold_neighbours(self, x_mm: float, y_mm: float, z_mm: float) -> int:
        """Stand the pieces next to a low gripper upright on their spots. Returns how many."""
        if z_mm > self.pin_below_mm:
            return 0
        skip = {self.held}
        if self._pending is not None:
            skip.add(self._pending[0])
        near = sorted(
            (math.hypot(px - x_mm, py - y_mm), twin_id, px, py)
            for twin_id, (px, py) in list(self.positions.items())
            if twin_id not in skip
        )
        held = 0
        for distance, twin_id, px, py in near[: self.pin_max]:
            if distance > self.pin_radius_mm or distance < 4.0:
                # Too far to be brushed, or standing where the jaws are working.
                continue
            try:
                self._teleport(twin_id, px, py, self.surface_z(px, py))
            except Exception as exc:  # a missed hold must not stop the arm
                self.log.append(f"hold failed for {twin_id}: {exc}")
                continue
            held += 1
        if held:
            self.pin_log.append(f"held {held} near ({x_mm:.0f}, {y_mm:.0f})")
        return held

    def _carry(self, twin_id: str, x_mm: float, y_mm: float) -> None:
        z_m = self.carry_z(twin_id)
        self.carry_log.append((twin_id, float(x_mm), float(y_mm), z_m))
        self._riding = True
        if self._streamed:
            # Already riding in the jaws (streamed since the grasp).
            return
        self._queue_teleport(twin_id, x_mm, y_mm, z_m)

    def _queue_teleport(self, twin_id: str, x_mm: float, y_mm: float, z_m: float) -> None:
        with self._carry_lock:
            self._carry_latest = (twin_id, float(x_mm), float(y_mm), z_m)
        if self._executor is None:
            self._carry_worker()
            return
        self._carry_future = self._executor.submit(self._carry_worker)

    def flush_carry(self, timeout_s: float = 5.0) -> None:
        """Wait for in-flight carry teleports so a final placement lands last."""
        future = self._carry_future
        if future is not None:
            try:
                future.result(timeout=timeout_s)
            except Exception:
                pass
        deadline = time.monotonic() + timeout_s
        for pending in list(self._stream_futures):
            try:
                pending.result(timeout=max(0.0, deadline - time.monotonic()))
            except Exception:
                pass
        with self._carry_lock:
            self._carry_latest = None

    def _teleport(self, twin_id: str, x_mm: float, y_mm: float, z_m: float) -> None:
        """Stand ``twin_id`` upright at the point, in the running simulation only."""
        api = getattr(getattr(self.client, "twins", None), "api", None)
        teleport = getattr(api, "src_app_api_twins_teleport_twin_in_simulation", None)
        if teleport is None:
            return
        teleport(
            str(twin_id),
            {
                "position": {"x": x_mm / 1000.0, "y": y_mm / 1000.0, "z": z_m},
                "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            },
        )

    def move(
        self,
        twin_id: str,
        x_mm: float,
        y_mm: float,
        z_m: float | None = None,
        *,
        teleport_only: bool = False,
    ) -> None:
        """Place a piece twin upright at ``(x_mm, y_mm)`` and let it come to rest.

        ``teleport_only`` skips the stored-placement ``edit_position`` write,
        for re-settling pieces whose stored placement is already correct.
        """
        z = self.surface_z(x_mm, y_mm) if z_m is None else z_m
        twin_id = str(twin_id)
        self._teleport(twin_id, x_mm, y_mm, z)
        if not teleport_only:
            # Stored placement, used when the next simulation starts.
            self.client.twin(twin_id=twin_id).edit_position(x=x_mm / 1000.0, y=y_mm / 1000.0, z=z)
        self.positions[twin_id] = (float(x_mm), float(y_mm))
        if self.settle_s > 0:
            time.sleep(self.settle_s)

    def nearest(self, x_mm: float, y_mm: float) -> str | None:
        best, best_d = None, self.capture_radius_mm
        for twin_id, (px, py) in self.positions.items():
            d = math.hypot(px - x_mm, py - y_mm)
            if d <= best_d:
                best, best_d = twin_id, d
        return best

    def on_event(self, event: str, x_mm: float, y_mm: float) -> None:
        if event == "grasp":
            self.held = self.nearest(x_mm, y_mm)
            self._riding = False
            self._streamed = False
            self.log.append(f"grasp at ({x_mm:.1f}, {y_mm:.1f}) -> {self.held or 'nothing'}")
        elif event == CARRY_EVENT and self.held is not None:
            self._carry(self.held, x_mm, y_mm)
        elif event == "release" and self.held is not None:
            self._pending = (self.held, float(x_mm), float(y_mm))
            self.held = None
            self._riding = False
            self.log.append(f"release {self._pending[0]} at ({x_mm:.1f}, {y_mm:.1f})")
        elif event == "clear" and self._pending is not None:
            self.flush_carry()
            twin_id, px, py = self._pending
            self._pending = None
            self._teleport(twin_id, px, py, self.surface_z(px, py))
            self.positions[twin_id] = (px, py)
            self._recent.append((twin_id, px, py))
            self.log.append(f"place {twin_id} at ({px:.1f}, {py:.1f})")

    def begin_trajectory(self) -> None:
        self._recent.clear()
        self._pending = None

    def recover(self) -> None:
        """A trajectory failed part-way: give a carried piece back to its tracked square."""
        self.flush_carry()
        carried = self.held or (self._pending[0] if self._pending else None)
        self.held = None
        self._riding = False
        self._pending = None
        if carried is not None and carried in self.positions:
            x_mm, y_mm = self.positions[carried]
            self._teleport(carried, x_mm, y_mm, self.surface_z(x_mm, y_mm))
            self.log.append(f"recover {carried} at ({x_mm:.1f}, {y_mm:.1f})")

    def settle_recent(self) -> None:
        """Stand every tracked piece upright on its tracked spot after the arm parks.

        The arm is still gliding to park for a moment after the last
        command, and a brushed neighbour can tip over, not only the piece
        just placed. So after a short wait every tracked piece twin (board
        pieces and spares) is teleported back to where the assist knows it
        is, upright, at its exact resting height. Only the pieces placed in
        this trajectory get the stored-placement ``edit_position`` write;
        the rest are re-teleported in the running simulation only. A piece
        still carried (a trajectory that ended before ``clear``) goes back
        to its tracked square.
        """
        self.flush_carry()
        moved = {twin_id for twin_id, _x, _y in self._recent}
        self._recent.clear()
        if self.held is not None or self._pending is not None:
            self.recover()
        if not moved:
            return
        if self.settle_s > 0:
            time.sleep(min(self.settle_s, 0.5))
        saved_settle = self.settle_s
        self.settle_s = 0.0
        try:
            for twin_id, (x_mm, y_mm) in list(self.positions.items()):
                self.move(twin_id, x_mm, y_mm, teleport_only=twin_id not in moved)
        finally:
            self.settle_s = saved_settle
        if self.settle_s > 0:
            time.sleep(self.settle_s)
