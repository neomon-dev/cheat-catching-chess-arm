"""Interactive cheats never overlap two twins, and carries wait for the arm."""

import json
import math
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_live_mujoco as live  # noqa: E402
from chess_arm.board import geometry_from_scene  # noqa: E402
from chess_arm.kinematics import so101_simulation_limits  # noqa: E402
from chess_arm.planner import Planner, Pose, TrayState, Trajectory  # noqa: E402
from chess_arm.robot import CyberwaveRobotBackend, SimGraspAssist  # noqa: E402

from test_cyberwave_backend import _BatchJoints, _Client, _Robot  # noqa: E402

SCENE = json.loads((ROOT / "config" / "scene_config.json").read_text(encoding="utf-8"))
MIN_GAP_MM = 20.0


class _World:
    """Fake SDK that records every teleport and flags two twins standing on one spot."""

    def __init__(self, positions):
        self.positions = dict(positions)
        self.log = []
        self.overlaps = []
        self.twins = types.SimpleNamespace(api=self)

    def src_app_api_twins_teleport_twin_in_simulation(self, twin_id, body):
        p = body["position"]
        x_mm, y_mm = p["x"] * 1000.0, p["y"] * 1000.0
        for other, (ox, oy) in self.positions.items():
            if other != twin_id and math.hypot(ox - x_mm, oy - y_mm) < MIN_GAP_MM:
                self.overlaps.append((twin_id, other, x_mm, y_mm))
        self.positions[twin_id] = (x_mm, y_mm)
        self.log.append((twin_id, x_mm, y_mm))

    def twin(self, twin_id=None, **_kw):
        return types.SimpleNamespace(edit_position=lambda x, y, z: None)


def _session():
    geometry = geometry_from_scene(SCENE)
    stub = types.SimpleNamespace(client=None)
    assist = live.build_grasp_assist(stub, SCENE, geometry)
    world = _World(assist.positions)
    assist.client = world
    assist.settle_s = 0.0
    return geometry, assist, world


def _twin(scene_square):
    return SCENE["piece_twin_ids"][scene_square]["twin_id"]


def test_move_onto_a_same_colour_piece_is_refused_and_nothing_moves():
    geometry, assist, world = _session()
    before = dict(assist.positions)
    with pytest.raises(ValueError, match="e2 already holds a white pawn; pick an empty square or use 'swap'"):
        live.move_piece(assist, SCENE, geometry, "e1", "e2")
    assert world.log == [] and assist.positions == before


def test_move_to_the_same_square_is_refused():
    geometry, assist, world = _session()
    with pytest.raises(ValueError, match="same square"):
        live.move_piece(assist, SCENE, geometry, "e2", "e2")
    assert world.log == []


def test_capture_takes_the_captured_twin_off_first_and_nothing_overlaps():
    geometry, assist, world = _session()
    label = live.move_piece(assist, SCENE, geometry, "e2", "e7")
    assert label.endswith("(capture)")
    victim, mover = _twin("e7"), _twin("e2")
    order = [entry[0] for entry in world.log]
    assert order == [victim, mover]
    ex, ey, _z = geometry.square_center_mm("e7")
    assert (world.log[1][1], world.log[1][2]) == pytest.approx((ex, ey))
    assert not assist.on_board(*assist.positions[victim])
    assert world.overlaps == []


def test_captures_in_a_row_never_stack_removed_pieces():
    geometry, assist, world = _session()
    live.move_piece(assist, SCENE, geometry, "e2", "e7")
    live.move_piece(assist, SCENE, geometry, "e1", "e8")
    live.move_piece(assist, SCENE, geometry, "h1", "h8")
    assert world.overlaps == []
    spots = {assist.positions[_twin(sq)] for sq in ("e7", "e8", "h8")}
    assert len(spots) == 3


def _live_trays(geometry):
    trays = TrayState.build(geometry, so101_simulation_limits())
    for info in SCENE.get("spare_twin_ids", {}).values():
        trays.stock(info["color"], info["kind"])
    return trays


def test_capture_with_trays_sets_the_taken_piece_down_in_a_free_reachable_tray_slot():
    geometry, assist, world = _session()
    trays = _live_trays(geometry)
    free_before = trays.free_spare_points()
    live.move_piece(assist, SCENE, geometry, "e2", "e7", trays=trays)
    victim = _twin("e7")
    slot = free_before[0]
    assert assist.positions[victim] == pytest.approx((slot[0], slot[1]))
    booked = [spare for spare in trays.spares if spare.set_aside]
    assert len(booked) == 1 and (booked[0].color, booked[0].kind) == ("black", "p")
    assert slot not in trays.free_spare_points()
    assert world.overlaps == []


def test_captures_with_trays_use_different_slots_and_never_the_stocked_spare_slot():
    geometry, assist, world = _session()
    trays = _live_trays(geometry)
    spare_home = trays.spares[0].home
    live.move_piece(assist, SCENE, geometry, "e2", "e7", trays=trays)
    live.move_piece(assist, SCENE, geometry, "e1", "e8", trays=trays)
    first, second = assist.positions[_twin("e7")], assist.positions[_twin("e8")]
    assert first != second
    assert spare_home[:2] not in (first, second)
    assert [(s.color, s.kind) for s in trays.spares if s.set_aside] == [("black", "p"), ("black", "k")]
    assert world.overlaps == []
    trays.reset()
    assert not any(spare.set_aside for spare in trays.spares)


def test_help_lines_stay_within_75_ascii_characters():
    for line in live.HELP.splitlines():
        assert len(line) <= 75 and line.isascii(), line


def test_remove_uses_a_free_spot_each_time():
    geometry, assist, world = _session()
    first = live.remove_piece(assist, _twin("e2"))
    second = live.remove_piece(assist, _twin("e7"))
    assert first != second and world.overlaps == []


def test_add_refuses_an_occupied_square_without_spawning_on_it():
    geometry, assist, world = _session()
    trays = TrayState.build(geometry, so101_simulation_limits())
    trays.stock("white", "p")
    with pytest.raises(ValueError, match="e2 already holds a white pawn"):
        live.add_spare_to_square(assist, trays, SCENE, geometry, "e2")
    assert world.log == []
    live.add_spare_to_square(assist, trays, SCENE, geometry, "d4")
    assert world.overlaps == [] and len(world.log) == 1


def test_swap_goes_through_the_bay_and_never_overlaps():
    geometry, assist, world = _session()
    live.swap_pieces(assist, geometry, "e2", "e7")
    assert world.overlaps == []
    ex2, ey2, _z = geometry.square_center_mm("e2")
    ex7, ey7, _z = geometry.square_center_mm("e7")
    assert assist.positions[_twin("e2")] == pytest.approx((ex7, ey7))
    assert assist.positions[_twin("e7")] == pytest.approx((ex2, ey2))
    assert world.log[0][1:] == pytest.approx(assist.hold_bay_mm)


def test_presets_use_the_checked_moves():
    import chess

    for name in ("illegal", "theft", "swap"):
        geometry, assist, world = _session()
        controller = types.SimpleNamespace(
            engine=types.SimpleNamespace(board=chess.Board(SCENE["start_fen"])),
            planner=types.SimpleNamespace(square_is_reachable=lambda sq: True),
            trays=TrayState.build(geometry, so101_simulation_limits()),
        )
        controller.trays.stock("white", "p")
        live.perform_preset(name, assist, controller, SCENE, geometry)
        assert world.overlaps == [], name
        assert world.log, name


def test_help_fits_a_split_screen_window_and_is_ascii():
    lines = live.HELP.splitlines()
    assert max(len(line) for line in lines) <= 76
    assert live.HELP.isascii()
    assert not any("phase" in line.lower() for line in lines)


# --- carry stays locked to the arm ----------------------------------------


class _SpyAssist:
    """Records, for each event, how far the measured arm still was from the waypoint."""

    def __init__(self, backend, lagging_arm):
        self.backend, self.arm = backend, lagging_arm
        self.events = []
        self.held = None
        self.follows = []

    def begin_trajectory(self):
        pass

    def on_event(self, event, x_mm, y_mm):
        error = max(abs(self.arm.pose[k] - self.backend._last_command[k]) for k in self.backend._last_command)
        self.events.append((event, error))
        self.held = "piece" if event in ("grasp", "carry") else None

    def follow(self, joints):
        self.follows.append(dict(joints))

    def recover(self):
        pass

    def settle_recent(self):
        pass


class _LaggingArm:
    """Soft servo: every sleep closes a fraction of the gap to the last command."""

    def __init__(self, backend, rate=0.3, offset=0.0, frozen=False, max_speed=None):
        self.backend, self.rate, self.offset, self.frozen = backend, rate, offset, frozen
        self.max_speed = max_speed
        self.pose = {str(i): 0.0 for i in range(1, 7)}

    def tick(self, _seconds=0.0):
        if self.frozen or not self.backend._last_command:
            return
        for name, want in self.backend._last_command.items():
            step = self.rate * (want + self.offset - self.pose[name])
            if self.max_speed is not None:
                step = max(-self.max_speed, min(self.max_speed, step))
            self.pose[name] += step

    def read(self):
        return dict(self.pose)


def _pick_trajectory():
    def pose(angle, label, event=None, hold=0.0, verify=False):
        return Pose({str(i): angle for i in range(1, 7)}, angle, 0.0, 10.0, label, event, hold, verify)

    poses = [
        pose(0.0, "approach", hold=0.1),
        pose(6.0, "descend", hold=0.25, verify=True),
        pose(12.0, "grasp", "grasp", 0.5),
        pose(24.0, "lift", "carry", 0.1),
        pose(30.0, "mid", "carry"),
        pose(-20.0, "carry", "carry", 0.1),
        pose(-26.0, "lower", hold=0.25, verify=True),
        pose(-26.0, "release", "release", 0.5),
        pose(-26.0, "retreat", "clear", 0.25),
    ]
    return Trajectory(poses, poses, "pick")


def _backend(monkeypatch, **arm_kwargs):
    joints = _BatchJoints()
    robot = _Robot(joints)
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot, step_s=0.05, encoder_settle_s=0.5)
    backend.park_before_capture = False
    # The fake clock below drives events in line with the stream.
    backend.background_assist = False
    arm = _LaggingArm(backend, **arm_kwargs)
    monkeypatch.setattr(backend, "joint_degrees", arm.read)
    monkeypatch.setattr("chess_arm.robot.time.sleep", arm.tick)
    return backend, arm


def test_every_event_fires_only_after_the_arm_has_arrived(monkeypatch):
    backend, arm = _backend(monkeypatch)
    spy = _SpyAssist(backend, arm)
    backend.grasp_assist = spy
    backend.execute(_pick_trajectory())
    assert [event for event, _err in spy.events] == ["grasp", "carry", "carry", "carry", "release", "clear"]
    assert all(err <= backend.arrival_tolerance_deg for _event, err in spy.events)
    # The two verified keyframes were read back too, and all arrived.
    assert ("descend", True) in backend.arrival_log and ("lower", True) in backend.arrival_log


def test_the_old_send_then_fire_order_would_have_run_ahead(monkeypatch):
    """The arm trails by many degrees right after a send; that gap is what the wait closes."""
    backend, arm = _backend(monkeypatch)
    backend._last_command = {str(i): 0.0 for i in range(1, 7)}
    backend._send({str(i): 30.0 for i in range(1, 7)})
    gap = max(abs(arm.pose[k] - 30.0) for k in arm.pose)
    assert gap > backend.arrival_tolerance_deg


def test_a_steady_servo_offset_counts_as_arrived_and_does_not_fail_a_carry(monkeypatch):
    backend, arm = _backend(monkeypatch, rate=1.0, offset=-8.0)
    spy = _SpyAssist(backend, arm)
    backend.grasp_assist = spy
    backend.encoder_tolerance_deg = 15.0
    backend.execute(_pick_trajectory())
    assert [event for event, _err in spy.events][-1] == "clear"


def test_an_arm_that_never_arrives_does_not_stall_a_carry_forever(monkeypatch):
    backend, arm = _backend(monkeypatch, rate=1.0, max_speed=0.3)
    backend.arrival_timeout_s = 0.0
    backend.encoder_settle_s = 0.0
    backend.encoder_tolerance_deg = 1000.0
    spy = _SpyAssist(backend, arm)
    backend.grasp_assist = spy
    backend.execute(_pick_trajectory())
    assert len(spy.events) == 6
    assert any(not arrived for _label, arrived in backend.arrival_log)


def test_grasp_is_refused_when_the_arm_never_reaches_the_pose(monkeypatch):
    backend, arm = _backend(monkeypatch, rate=1.0, max_speed=0.3)
    backend.arrival_timeout_s = 0.0
    backend.encoder_settle_s = 0.0
    backend.grasp_assist = _SpyAssist(backend, arm)
    with pytest.raises(RuntimeError, match="encoder drift"):
        backend.execute(_pick_trajectory())
    assert backend.grasp_assist.events == []


def test_carried_piece_follows_the_measured_gripper_between_waypoints(monkeypatch):
    backend, arm = _backend(monkeypatch)
    backend.follow_every = 1
    spy = _SpyAssist(backend, arm)
    backend.grasp_assist = spy
    backend.execute(_pick_trajectory())
    assert spy.follows and all(set(f) >= set("123456") for f in spy.follows)


class _RidingSpy(_SpyAssist):
    """Like the real assist: after the lift waypoint the piece follows the measured tip."""

    tip_locator = staticmethod(lambda joints: (0.0, 0.0))

    def __init__(self, backend, arm):
        super().__init__(backend, arm)
        self._riding = False

    def on_event(self, event, x_mm, y_mm):
        super().on_event(event, x_mm, y_mm)
        self._riding = event == "carry" or (self._riding and event != "release")


def test_carry_waypoints_after_the_lift_do_not_stop_the_arm(monkeypatch):
    backend, arm = _backend(monkeypatch)
    spy = _RidingSpy(backend, arm)
    backend.grasp_assist = spy
    backend.execute(_pick_trajectory())
    # Only the lift waits and fires; mid-transit and hover just follow the tip.
    assert [event for event, _err in spy.events] == ["grasp", "carry", "release", "clear"]
    waited = [label for label, _ok in backend.arrival_log]
    assert "mid" not in waited and "carry" not in waited and "lift" in waited
    assert spy.follows


def test_assist_follow_puts_the_piece_under_the_locator_position_above_the_table():
    geometry, assist, world = _session()
    assist.async_carry = False
    assist._executor = None
    sq = "e2"
    x_mm, y_mm, _z = geometry.square_center_mm(sq)
    assist.on_event("grasp", x_mm, y_mm)
    assist.tip_locator = lambda joints: (joints["1"], -100.0)
    assert assist.follow({"1": 55.0}) is False  # nothing is lifted before the first carry waypoint
    assist.on_event("carry", x_mm, y_mm)
    assert assist.follow({"1": 55.0}) is True
    assert world.log[-1][1:] == pytest.approx((55.0, -100.0))
    assert assist.carry_z(_twin(sq)) > assist.board_z_m
    assist.on_event("release", 55.0, -100.0)
    assert assist.follow({"1": 70.0}) is False


def test_tip_locator_agrees_with_the_planned_poses():
    geometry, assist, _world = _session()
    planner = Planner(geometry, so101_simulation_limits())
    trays = TrayState.build(geometry, so101_simulation_limits())
    import chess

    traj = planner.plan_chess_move(chess.Board(SCENE["start_fen"]), chess.Move.from_uci("e2e4"), trays)
    checked = 0
    for pose in traj.keyframes:
        tip = assist.tip_locator(pose.joints)
        assert math.hypot(tip[0] - pose.x_mm, tip[1] - pose.y_mm) < 4.0, pose.label
        checked += 1
    assert checked >= 8
    verified = [p.label for p in traj.poses if p.verify]
    assert len(verified) == 2 and verified[0].endswith("descend") and verified[1].endswith("lower")


def test_grasp_leaves_the_piece_on_its_square_until_the_lift():
    geometry, assist, world = _session()
    ex, ey, _z = geometry.square_center_mm("e2")
    assist.on_event("grasp", ex, ey)
    assert assist.held == _twin("e2")
    assert world.log == []


def test_controller_reports_each_step_as_it_happens():
    from chess_arm.controller import _StepTrace

    seen = []
    trace = _StepTrace(seen.append)
    trace.append("engine reply Rxh1+")
    assert seen == ["engine reply Rxh1+"] and list(trace) == seen
