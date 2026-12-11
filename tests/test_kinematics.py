"""Analytic IK, joint limits, workspace, and ramped trajectories."""

import math

import chess
import pytest

from chess_arm.board import BoardGeometry
from chess_arm.kinematics import (
    JointLimit,
    JointLimitError,
    JointLimits,
    UnreachableError,
    forward_grasp,
    so101_simulation_limits,
    so101_tutorial_nominal_limits,
    solve_ik,
    solve_ik_checked,
    tool_heading_deg,
    workspace_report,
)
from chess_arm.planner import GRIPPER_OPEN_DEG, GRIPPER_SHUT_DEG, Planner, Pose, TrayState, ramp


def test_catalog_ik_roundtrip_and_published_e4_hover():
    from chess_arm.kinematics import E4_HOVER_60_MM_DEG

    geometry = BoardGeometry()
    limits = so101_simulation_limits()
    hover = geometry.square_to_mm("e4", 60.0)
    solved = solve_ik(*hover)
    for name, expected in E4_HOVER_60_MM_DEG.items():
        assert solved[name] == pytest.approx(expected, abs=0.05)
    assert forward_grasp(solved) == pytest.approx(hover, abs=0.2)
    for square in geometry.squares():
        for point in (geometry.grasp_mm(square), geometry.transit_mm(square)):
            joints = solve_ik_checked(*point, limits)
            assert tool_heading_deg(joints) < 8.0
            assert joints["5"] == pytest.approx(0.0, abs=1e-6)
            recovered = forward_grasp(joints)
            assert recovered == pytest.approx(point, abs=1.0)


def test_all_64_squares_are_reachable_with_catalog_limits():
    geometry = BoardGeometry()
    report = workspace_report(geometry, so101_simulation_limits())
    unreachable = [item.square for item in report if not item.ok]
    assert unreachable == []
    assert len(report) == 64
    parked = forward_grasp(
        {"1": -90.0, "2": -30.0, "3": 60.0, "4": 40.0, "5": 0.0}
    )
    assert geometry.mm_to_square(parked[0], parked[1]) is None


def test_narrower_window_drops_squares_the_catalog_can_reach():
    geometry = BoardGeometry()
    nominal = workspace_report(geometry, so101_tutorial_nominal_limits())
    catalog = workspace_report(geometry, so101_simulation_limits())
    assert sum(item.ok for item in catalog) == 64
    assert sum(item.ok for item in nominal) < 64


def test_clamp_respects_the_safety_margin_and_does_not_change_a_legal_angle():
    limits = JointLimits({"2": JointLimit(-100.0, 100.0)}, safety_margin_deg=3.0)
    assert limits.usable("2") == (-97.0, 97.0)
    assert limits.clamp({"2": 99.0, "5": 10.0}) == {"2": 97.0, "5": 10.0}
    assert "2" in limits.violations({"2": 98.0})
    assert limits.violations({"2": 97.0}) == {}


def test_ramp_is_linear_and_keeps_the_event_on_the_keyframe():
    start = Pose({str(i): 0.0 for i in range(1, 7)}, 0, 0, 10, "start")
    end = Pose({str(i): 10.0 for i in range(1, 7)}, 8, 0, 10, "end", event="release")
    poses = ramp([start, end], steps=4)
    assert [pose.joints["1"] for pose in poses] == pytest.approx([0, 2.5, 5, 7.5, 10])
    assert poses[-1].event == "release"
    assert all(pose.event is None for pose in poses[:-1])
    assert poses[-1].x_mm == pytest.approx(8)


def test_pick_place_lifts_above_the_grasp_and_opens_after_release():
    geometry = BoardGeometry()
    planner = Planner(geometry)
    trajectory = planner.plan_pick_place(
        geometry.grasp_mm("e2"), geometry.grasp_mm("e4"), "e2e4"
    )
    events = [pose.event for pose in trajectory.keyframes]
    assert events.count("grasp") == 1
    assert events.count("release") == 1
    grasp = next(pose for pose in trajectory.keyframes if pose.event == "grasp")
    release = next(pose for pose in trajectory.keyframes if pose.event == "release")
    assert grasp.z_mm == geometry.grasp_z_mm
    assert grasp.joints["6"] == GRIPPER_SHUT_DEG
    assert release.joints["6"] == GRIPPER_OPEN_DEG
    heights = [pose.z_mm for pose in trajectory.keyframes]
    assert max(heights) == geometry.transit_z_mm
    assert min(heights) == geometry.grasp_z_mm
    assert len(trajectory.poses) > len(trajectory.keyframes)


def test_capture_plans_a_graveyard_trip_before_the_move():
    geometry = BoardGeometry()
    limits = so101_simulation_limits()
    trays = TrayState.build(geometry, limits)
    planner = Planner(geometry, limits)
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    move = chess.Move.from_uci("e4d5")
    assert planner.move_is_reachable(board, move, trays)
    before = trays.graveyard_remaining
    trajectory = planner.plan_chess_move(board, move, trays)
    assert trays.graveyard_remaining == before - 1
    grasps = [pose for pose in trajectory.keyframes if pose.event == "grasp"]
    assert len(grasps) == 2
    # Victim is picked first, from d5, then the attacker from e4.
    d5 = geometry.grasp_mm("d5")
    e4 = geometry.grasp_mm("e4")
    assert (grasps[0].x_mm, grasps[0].y_mm) == pytest.approx(d5[:2])
    assert (grasps[1].x_mm, grasps[1].y_mm) == pytest.approx(e4[:2])


def test_h_file_and_castling_are_inside_the_catalog_workspace():
    geometry = BoardGeometry()
    planner = Planner(geometry)
    trays = TrayState.build(geometry, planner.limits)
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert planner.square_is_reachable("h1")
    assert planner.square_is_reachable("h8")
    assert planner.move_is_reachable(board, chess.Move.from_uci("e1g1"), trays)
    assert len(trays.graveyard) >= 4
    assert len(trays.spare_points) >= 4


def test_far_point_is_unreachable_and_forward_axis_has_near_zero_pan():
    with pytest.raises(UnreachableError):
        solve_ik(2000.0, 0.0, 15.0)
    # Pan 0 points along world -y, through the middle of the board.
    geometry = BoardGeometry()
    x_mm, y_mm, _z = geometry.square_center_mm("e4")
    joints = solve_ik(x_mm, y_mm, 60.0)
    assert joints["1"] == pytest.approx(-4.33, abs=0.1)
    assert math.isfinite(joints["4"])


def test_default_ramp_is_paced_eased_and_holds_at_the_keyframes():
    from chess_arm.planner import HOLD_JAWS_S, MAX_STEP_DEG

    geometry = BoardGeometry()
    trajectory = Planner(geometry).plan_pick_place(
        geometry.grasp_mm("e2"), geometry.grasp_mm("e4"), "e2e4"
    )
    poses = trajectory.poses
    # No joint jumps more than the step limit between two samples.
    for before, after in zip(poses, poses[1:]):
        for name in before.joints:
            assert abs(after.joints[name] - before.joints[name]) <= MAX_STEP_DEG + 1e-6
    # Eased: the first sample of a long segment moves far less than the middle.
    first = abs(poses[1].joints["1"] - poses[0].joints["1"])
    assert first < MAX_STEP_DEG * 0.5 or poses[1].label.endswith("approach")
    # Jaws get a dwell, and the arm only calls itself clear after the retreat.
    grasp = next(pose for pose in poses if pose.event == "grasp")
    release = next(pose for pose in poses if pose.event == "release")
    assert grasp.hold_s == HOLD_JAWS_S and release.hold_s == HOLD_JAWS_S
    assert [pose.event for pose in poses if pose.event] == [
        "grasp", "carry", "carry", "carry", "release", "clear"
    ]
    assert poses[-1].event == "clear" and poses[-1].label.endswith("retreat")


def test_fixed_ramp_steps_are_still_available():
    geometry = BoardGeometry()
    planner = Planner(geometry, ramp_steps=2)
    trajectory = planner.plan_pick_place(geometry.grasp_mm("e2"), geometry.grasp_mm("e4"), "e2e4")
    assert len(trajectory.poses) == 1 + 2 * (len(trajectory.keyframes) - 1)


def test_each_transfer_has_three_sparse_carry_waypoints_along_the_transit():
    from chess_arm.planner import CARRY_EVENT

    geometry = BoardGeometry()
    planner = Planner(geometry)
    src, dst = geometry.grasp_mm("e2"), geometry.grasp_mm("e4")
    trajectory = planner.plan_pick_place(src, dst, "e2e4")
    poses = trajectory.poses
    carries = [i for i, pose in enumerate(poses) if pose.event == CARRY_EVENT]
    assert len(carries) == 3
    grasp = next(i for i, pose in enumerate(poses) if pose.event == "grasp")
    release = next(i for i, pose in enumerate(poses) if pose.event == "release")
    assert grasp < carries[0] < carries[1] < carries[2] < release
    lift, middle, hover = (poses[i] for i in carries)
    # Lifted straight above the source, hovering above the destination, at transit height.
    assert (lift.x_mm, lift.y_mm) == (src[0], src[1]) and lift.z_mm == geometry.transit_z_mm
    assert (hover.x_mm, hover.y_mm) == (dst[0], dst[1]) and hover.z_mm == geometry.transit_z_mm
    # The middle waypoint is a ramp sample strictly between the two, with no dwell.
    assert min(src[1], dst[1]) < middle.y_mm < max(src[1], dst[1])
    assert middle.hold_s == 0.0 and middle.z_mm == geometry.transit_z_mm
    # A two-transfer sequence (capture) carries twice.
    seq = planner.plan_sequence([(dst, src, "a"), (src, dst, "b")])
    assert sum(pose.event == CARRY_EVENT for pose in seq.poses) == 6
