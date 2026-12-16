"""Smooth arm motion: level gripper paths, one speed profile per stretch, few stops."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import run_live_mujoco as live  # noqa: E402
from chess_arm.board import geometry_from_scene  # noqa: E402
from chess_arm.kinematics import forward_grasp, so101_simulation_limits  # noqa: E402
from chess_arm.motion import DEFAULT_MOTION, RoundedPath, joint_glide, scurve_positions  # noqa: E402
from chess_arm.planner import Planner  # noqa: E402

SCENE = json.loads((ROOT / "config" / "scene_config.json").read_text(encoding="utf-8"))


def test_scurve_reaches_the_end_without_going_backwards_or_jumping():
    positions = scurve_positions(200.0, 150.0, 340.0, 1 / 35)
    assert positions[-1] == pytest.approx(200.0)
    steps = [b - a for a, b in zip([0.0] + positions, positions)]
    assert all(step >= 0 for step in steps)
    # Starts and ends slowly, cruises in the middle.
    assert steps[0] < 0.2 * max(steps) and steps[-1] < 0.2 * max(steps)
    assert max(steps) <= 150.0 / 35 + 1e-6


def test_a_short_stretch_peaks_below_the_cruise_speed():
    positions = scurve_positions(5.0, 150.0, 340.0, 1 / 35)
    steps = [b - a for a, b in zip([0.0] + positions, positions)]
    assert positions[-1] == pytest.approx(5.0) and max(steps) < 150.0 / 35


def test_rounded_path_skips_the_corner_but_keeps_its_ends():
    path = RoundedPath([(0.0, 0.0, 0.0), (0.0, 0.0, 50.0), (100.0, 0.0, 50.0)], 14.0)
    assert path.position(0.0) == (0.0, 0.0, 0.0)
    assert path.position(path.length) == pytest.approx((100.0, 0.0, 50.0))
    # Shorter than the sharp corner, and never above it.
    assert path.length < 150.0
    assert all(p[2] <= 50.0 + 1e-9 for p in path.points)


def test_joint_glide_is_one_smooth_move():
    out = joint_glide({"1": 0.0, "2": 0.0}, {"1": 40.0, "2": -20.0}, 70.0, 180.0, 1 / 35)
    assert out[-1] == {"1": 40.0, "2": -20.0}
    assert joint_glide({"1": 0.0}, {"1": 0.1}, 70.0, 180.0, 1 / 35) == []


@pytest.fixture(scope="module")
def smooth():
    geometry = geometry_from_scene(SCENE)
    planner = Planner(
        geometry, so101_simulation_limits(), motion=DEFAULT_MOTION, staging_mm=live.staging_point(geometry)
    )
    return geometry, planner


@pytest.mark.parametrize("move", ["e2e4", "a1h8", "h8h1"])
def test_smooth_transfer_stays_level_and_fires_events_in_order(smooth, move):
    geometry, planner = smooth
    trajectory = planner.plan_pick_place(geometry.grasp_mm(move[:2]), geometry.grasp_mm(move[2:]), move)
    poses = trajectory.poses
    # The gripper never rises far above transit height (the old joint blend reached ~90 mm).
    heights = [forward_grasp(p.joints)[2] for p in poses]
    assert max(heights) <= geometry.transit_z_mm + 25.0
    # It follows the planned path closely.
    assert max(abs(h - p.z_mm) for h, p in zip(heights, poses)) < 2.0
    events = [p.event for p in poses if p.event]
    assert events == ["grasp", "carry", "carry", "release", "clear"]
    # Arrival is checked at the piece before the jaws close and open.
    assert [p.label for p in poses if p.verify] == [f"{move}: descend", f"{move}: lower"]
    # No sample moves a joint faster than the limit.
    peak = max(
        max(abs(b.joints[n] - a.joints[n]) for n in "12345") for a, b in zip(poses, poses[1:])
    ) * DEFAULT_MOTION.rate_hz
    assert peak <= DEFAULT_MOTION.max_joint_deg_s * 1.05
    # Starts and ends at the staging point next to the parked pose.
    assert poses[0].z_mm == pytest.approx(geometry.transit_z_mm)
    assert poses[-1].x_mm == pytest.approx(poses[0].x_mm) and poses[-1].y_mm == pytest.approx(poses[0].y_mm)


def test_a_capture_chains_both_transfers_without_parking(smooth):
    geometry, planner = smooth
    trajectory = planner.plan_sequence(
        [
            (geometry.grasp_mm("d5"), geometry.grasp_mm("e4"), "take d5"),
            (geometry.grasp_mm("e4"), geometry.grasp_mm("d5"), "e4d5"),
        ]
    )
    events = [p.event for p in trajectory.poses if p.event]
    assert events == ["grasp", "carry", "carry", "release", "clear"] * 2
    heights = [forward_grasp(p.joints)[2] for p in trajectory.poses]
    assert max(heights) <= geometry.transit_z_mm + 25.0


def _assist():
    from test_live_fixes import _session

    return _session()


def test_neighbour_hold_stands_nearby_pieces_but_not_the_gripped_one():
    geometry, assist, world = _assist()
    x_mm, y_mm, _ = geometry.square_center_mm("e2")
    assist.on_event("grasp", x_mm, y_mm)
    held_twin = assist.held
    world.log.clear()
    count = assist.hold_neighbours(x_mm, y_mm, 20.0)
    touched = {twin for twin, _x, _y in world.log}
    assert count == len(touched) and count > 0
    assert held_twin not in touched
    # Every held piece goes back exactly where it was tracked.
    for twin, x, y in world.log:
        assert (x, y) == pytest.approx(assist.positions[twin])


def test_neighbour_hold_does_nothing_with_the_gripper_high():
    geometry, assist, world = _assist()
    x_mm, y_mm, _ = geometry.square_center_mm("e2")
    assert assist.hold_neighbours(x_mm, y_mm, assist.pin_below_mm + 5.0) == 0
    assert world.log == []


def test_streamed_carry_follows_the_grip_point_from_the_moment_the_jaws_close():
    geometry, assist, world = _assist()
    assist.stream_workers = 1
    x_mm, y_mm, _ = geometry.square_center_mm("e2")
    assist.on_event("grasp", x_mm, y_mm)
    held = assist.held
    world.log.clear()
    # Jaws still at the piece: it stays on the board (no lift offset at grip height).
    assert assist.track(x_mm, y_mm, geometry.grasp_z_mm)
    # Lifted 40 mm: the piece rides 40 mm up plus the small offset against sagging.
    assert assist.track(x_mm + 5.0, y_mm, geometry.grasp_z_mm + 40.0)
    assist.flush_carry()
    assert [twin for twin, _x, _y in world.log] == [held, held]
    # A later carry event does not snap the piece to a fixed height.
    world.log.clear()
    assist.on_event("carry", x_mm, y_mm)
    assist.flush_carry()
    assert world.log == []


def test_track_does_nothing_without_a_held_piece():
    geometry, assist, world = _assist()
    x_mm, y_mm, _ = geometry.square_center_mm("e2")
    assert assist.track(x_mm, y_mm, 40.0) is False
    assert world.log == []


def test_lookahead_aims_ahead_but_never_past_the_release():
    from test_cyberwave_backend import _BatchJoints, _Client, _Robot
    from chess_arm.planner import Pose
    from chess_arm.robot import CyberwaveRobotBackend

    robot = _Robot(_BatchJoints())
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot, step_s=0.05)
    backend.carry_lead_s = 0.2  # four samples ahead
    poses = [Pose({"1": float(i)}, 0.0, 0.0, 0.0, f"p{i}", "release" if i == 6 else None) for i in range(10)]
    backend._live_poses = poses
    backend._release_at = [6]
    locate = lambda joints: (joints["1"], 0.0, 0.0)
    backend._live_index = 1
    assert backend._lookahead_tip(locate)[0] == 5.0
    backend._live_index = 4
    assert backend._lookahead_tip(locate)[0] == 6.0
