#!/usr/bin/env python3
"""Drive the chess arm on a live MuJoCo twin.

``--check-motion`` is the short check (on the order of half a minute once
the sim is up): park, a hover, the published e4 pose, gripper open and
close, one overhead frame, then stop the simulation.

``--demo`` runs the same closed loop as the offline demo against the live
camera and arm. Human sabotage is applied by moving the chess piece
twins; the arm's own motion is joint commands.

Both modes read ``CYBERWAVE_API_KEY`` from the environment and the twin
ids from ``config/scene_config.json``. ``Cyberwave()`` is built without a
workspace id. Joint commands go out through the SDK's MQTT client, which
uses ``mqtt.cyberwave.com`` port 8883. ``affect("simulation")`` starts a
billable MuJoCo run; this process stops it on the way out, including on
Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIECE_SETTLE_S = 1.5
sys.path.insert(0, str(ROOT / "src"))

import chess

from chess_arm.board import geometry_from_scene, piece_base_z_m
from chess_arm.controller import ClosedLoopController
from chess_arm.engine import ChessEngine
from chess_arm.kinematics import E4_HOVER_60_MM_DEG, PARKED_POSE_DEG, solve_ik
from chess_arm.metrics import TrialMetrics
from chess_arm.planner import GRIPPER_OPEN_DEG, GRIPPER_SHUT_DEG, Planner, TrayState
from chess_arm.robot import CyberwaveRobotBackend
from chess_arm.vision import scene_homography


def _require_key() -> None:
    if not os.environ.get("CYBERWAVE_API_KEY"):
        print("Set CYBERWAVE_API_KEY before starting MuJoCo.", file=sys.stderr)
        raise SystemExit(1)


def _load_scene() -> dict:
    path = ROOT / "config" / "scene_config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _pose(arm: dict[str, float], gripper: float) -> dict[str, float]:
    full = dict(arm)
    full["6"] = gripper
    return full


def check_motion(backend: CyberwaveRobotBackend, scene: dict) -> int:
    geometry = geometry_from_scene(scene)
    centre = (
        geometry.pan_axis_x_mm,
        geometry.pan_axis_y_mm - geometry.near_edge_mm - geometry.height_mm / 2.0,
        geometry.transit_z_mm,
    )
    home = solve_ik(*centre)
    print("MQTT joint commands use mqtt.cyberwave.com:8883 (SDK default).")
    sequence = (
        ("parked", PARKED_POSE_DEG),
        ("home", _pose(home, GRIPPER_OPEN_DEG)),
        ("e4_hover_60mm", _pose(E4_HOVER_60_MM_DEG, GRIPPER_OPEN_DEG)),
        ("gripper_open", _pose(E4_HOVER_60_MM_DEG, GRIPPER_OPEN_DEG)),
        ("gripper_closed", _pose(E4_HOVER_60_MM_DEG, GRIPPER_SHUT_DEG)),
    )
    for name, pose in sequence:
        print(f"move {name}")
        backend.move_joints(pose)
        measured = backend.joint_degrees()
        drift = {
            joint: measured.get(joint, float("nan")) - angle
            for joint, angle in pose.items()
        }
        worst = max(abs(value) for value in drift.values())
        print(f"  encoder worst drift {worst:.2f}°")
    frame = backend.capture_frame()
    print(f"overhead frame {tuple(frame.shape)}")
    if tuple(frame.shape) != (360, 640, 3):
        print("  expected a 640×360 MuJoCo frame (height, width, 3); got the shape above")
    return 0


def live_demo(backend: CyberwaveRobotBackend, scene: dict) -> int:
    geometry = geometry_from_scene(scene)
    # Measured from a real MuJoCo frame, see config/scene_config.json.
    homography = scene_homography(scene, geometry)
    limits = backend.limits
    trays = TrayState.build(geometry, limits)
    trays.stock("white", "p")
    trays.stock("black", "p")
    engine = ChessEngine(scene.get("start_fen"), depth=8)
    metrics = TrialMetrics()
    planner = Planner(geometry, limits)
    controller = ClosedLoopController(engine, backend, planner, trays, homography, metrics)
    pieces = scene["piece_twin_ids"]

    base_z_m = piece_base_z_m(scene)

    def place(square: str, x_mm: float, y_mm: float, z_m: float | None = None) -> None:
        if z_m is None:
            z_m = base_z_m
        twin = backend.client.twin(twin_id=pieces[square]["twin_id"])
        twin.edit_position(x=x_mm / 1000.0, y=y_mm / 1000.0, z=z_m)
        # MuJoCo needs a moment to apply the edit and render a fresh frame.
        time.sleep(PIECE_SETTLE_S)

    def reset_pieces() -> None:
        """Put every piece twin back on its start square.

        Twin positions persist between runs, so a previous ``--demo`` leaves
        the pawn on e4, c4 or off the board.
        """
        for square in pieces:
            x_mm, y_mm, _z = geometry.square_center_mm(square)
            twin = backend.client.twin(twin_id=pieces[square]["twin_id"])
            twin.edit_position(x=x_mm / 1000.0, y=y_mm / 1000.0, z=base_z_m)
        time.sleep(PIECE_SETTLE_S)

    print("live demo, MQTT on port 8883, simulation will be stopped on exit")
    reset_pieces()
    start = controller.observe().occupancy_map()
    expected = {
        chess.square_name(sq): "white" if piece.color else "black"
        for sq, piece in engine.board.piece_map().items()
    }
    wrong = {
        sq: (start[sq], expected.get(sq, "empty"))
        for sq in start
        if start[sq] != expected.get(sq, "empty")
    }
    if wrong:
        print(f"start position does not match {scene.get('start_fen')}: {wrong} (seen, expected)")
        return 1
    print("start position verified from the camera")
    x_mm, y_mm, _z = geometry.square_center_mm("e4")
    place("e2", x_mm, y_mm)
    legal = controller.settle_human_turn()
    _print_turn("legal e2e4", legal)
    if not legal.ok:
        return 1

    x_mm, y_mm, _z = geometry.square_center_mm("c4")
    place("e2", x_mm, y_mm)
    illegal = controller.settle_human_turn()
    _print_turn("illegal e4c4", illegal)

    king = next(square for square, info in pieces.items() if info["piece"] == "black_king")
    kx, ky, _z = geometry.square_center_mm(king)
    place(king, kx + 7.5, ky)
    displaced = controller.settle_human_turn()
    _print_turn("displaced king", displaced)

    place("e2", 450.0, -20.0, z_m=0.05)
    stolen = controller.settle_human_turn()
    _print_turn("stolen pawn", stolen)
    print(metrics.to_markdown())
    return 0 if illegal.ok and displaced.ok and stolen.ok else 1


def _print_turn(title: str, result) -> None:
    print(title)
    for line in result.trace:
        print(f"  {line}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live MuJoCo chess arm")
    parser.add_argument("--check-motion", action="store_true", help="Park, move, read encoders, grab one frame, stop.")
    parser.add_argument("--demo", action="store_true", help="Closed-loop chess and sabotage recovery in MuJoCo.")
    args = parser.parse_args()
    if args.check_motion == args.demo:
        parser.error("choose one of --check-motion or --demo")
    _require_key()
    scene = _load_scene()
    backend = CyberwaveRobotBackend(
        twin_id=scene["arm_twin_id"],
        camera_twin_id=scene["camera_twin_id"],
        environment_id=scene["environment_id"],
        runtime_mode="simulation",
    )
    try:
        print(f"connecting twin {scene['arm_twin_id']} in {scene['environment_id']}")
        backend.connect()
        if args.check_motion:
            return check_motion(backend, scene)
        return live_demo(backend, scene)
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
