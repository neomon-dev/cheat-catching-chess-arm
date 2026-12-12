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
FRAMES_DIR = ROOT / "artifacts" / "live_frames"
# Piece heights (m) from make_assets.py, for carrying a piece just under the jaws.
PIECE_HEIGHT_M = {"king": 0.042, "queen": 0.040, "rook": 0.034, "bishop": 0.036, "knight": 0.034, "pawn": 0.0283}
KIND_NAME = {"k": "king", "q": "queen", "r": "rook", "b": "bishop", "n": "knight", "p": "pawn"}
sys.path.insert(0, str(ROOT / "src"))

import chess

from chess_arm.board import geometry_from_scene, piece_base_z_m
from chess_arm.controller import ClosedLoopController
from chess_arm.engine import ChessEngine
from chess_arm.kinematics import E4_HOVER_60_MM_DEG, PARKED_POSE_DEG, solve_ik
from chess_arm.metrics import TrialMetrics
from chess_arm.planner import GRIPPER_OPEN_DEG, GRIPPER_SHUT_DEG, Planner, TrayState
from chess_arm.robot import CyberwaveRobotBackend, SimGraspAssist
from chess_arm.vision import annotate_observation, board_view_clear, scene_homography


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
    # Board centre at transit height, taken through the arm's world pose into its base frame.
    centre = geometry.arm_ik_target_mm(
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


def build_grasp_assist(backend: CyberwaveRobotBackend, scene: dict, geometry) -> SimGraspAssist:
    """Every movable piece twin (board pieces and spares) at its start point."""
    positions: dict[str, tuple[float, float]] = {}
    for square, info in scene["piece_twin_ids"].items():
        x_mm, y_mm, _z = geometry.square_center_mm(square)
        positions[info["twin_id"]] = (x_mm, y_mm)
    for info in scene.get("spare_twin_ids", {}).values():
        positions[info["twin_id"]] = (info["x_mm"], info["y_mm"])
    left, right = geometry.origin_x_mm, geometry.origin_x_mm + geometry.width_mm
    far, near = geometry.origin_y_mm, geometry.near_edge_y_mm

    def on_board(x_mm: float, y_mm: float) -> bool:
        return left <= x_mm <= right and far <= y_mm <= near

    heights: dict[str, float] = {}
    for info in scene["piece_twin_ids"].values():
        heights[info["twin_id"]] = PIECE_HEIGHT_M.get(info["piece"].split("_")[-1], 0.034)
    for info in scene.get("spare_twin_ids", {}).values():
        heights[info["twin_id"]] = PIECE_HEIGHT_M.get(KIND_NAME.get(info.get("kind", "p"), "pawn"), 0.034)
    table = scene.get("table", {})
    return SimGraspAssist(
        backend.client,
        positions,
        piece_heights_m=heights,
        on_board=on_board,
        board_z_m=piece_base_z_m(scene),
        table_z_m=float(table.get("piece_rest_z_m", 0.0018)),
        settle_s=PIECE_SETTLE_S,
        felt_z_m=table.get("piece_rest_on_felt_z_m"),
        felt_rects_mm=tuple(tuple(float(v) for v in rect) for rect in table.get("felt_rects_mm", ())),
        hold_bay_mm=tuple(table.get("hold_bay_mm", (350.0, 150.0))),
    )


def reset_scene_pieces(assist: SimGraspAssist, scene: dict, geometry) -> None:
    """Put every piece twin back on its start square and the spares in their tray.

    Twin positions persist between runs, so a previous ``--demo`` leaves
    the pawn on c4, a spare on the board, or the stolen pawn on the table.
    """
    settle, assist.settle_s = assist.settle_s, 0.0
    try:
        # Spares first: a spare standing on the board (it filled in for a removed
        # piece) must leave before the original piece is teleported back onto
        # that square, or the two collide and the pawn is shoved off-centre.
        for info in scene.get("spare_twin_ids", {}).values():
            assist.move(info["twin_id"], info["x_mm"], info["y_mm"])
        for square, info in scene["piece_twin_ids"].items():
            x_mm, y_mm, _z = geometry.square_center_mm(square)
            assist.move(info["twin_id"], x_mm, y_mm)
    finally:
        assist.settle_s = settle
    time.sleep(PIECE_SETTLE_S)


def add_spare_to_square(assist: SimGraspAssist, trays: TrayState, scene: dict, geometry, square: str) -> None:
    """``add <sq>``: sneak the spare pawn onto an empty square, keeping the tray books in step.

    The spare is a single piece that moves around: it starts in its tray slot,
    a recovery or this command puts it on the board, and the arm lifts a
    sneaked-on spare off into a graveyard slot. The tray state has to follow it
    (``trays.take_spare`` here, ``trays.restock_spare`` when the controller
    confiscates it), otherwise a later recovery grasps an empty slot.
    """
    spares = list(scene.get("spare_twin_ids", {}).values())
    if not spares:
        raise ValueError("no spare piece twin to add")
    x_mm, y_mm, _z = geometry.square_center_mm(square)
    if assist.nearest(x_mm, y_mm) is not None:
        raise ValueError(f"{square} is not empty")
    spare = spares[0]
    twin_id = spare["twin_id"]
    sx, sy = assist.positions.get(twin_id, (spare["x_mm"], spare["y_mm"]))
    if assist.on_board(sx, sy):
        where = geometry.mm_to_square(sx, sy) or "the board"
        raise ValueError(
            f"the spare {spare['color']} pawn is already on the board ({where}), "
            "e.g. it filled in for a removed piece; type 'reset' to put it back in its tray"
        )
    if trays.take_spare(spare["color"], spare["kind"]) is None:
        raise ValueError("the spare pawn is not available in the tray; type 'reset'")
    assist.move(twin_id, x_mm, y_mm)


def run_demo_sequence(controller: ClosedLoopController, assist: SimGraspAssist, scene: dict, geometry) -> dict:
    """reset -> verify start -> legal e2e4 -> illegal e4c4 -> displaced king -> stolen pawn."""
    engine = controller.engine
    results: dict = {}
    reset_scene_pieces(assist, scene, geometry)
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
    results["start_wrong"] = wrong
    if wrong:
        print(f"start position does not match {scene.get('start_fen')}: {wrong} (seen, expected)")
        return results
    print("start position verified from the camera")

    def twin_on(square: str) -> str:
        x_mm, y_mm, _z = geometry.square_center_mm(square)
        twin_id = assist.nearest(x_mm, y_mm)
        if twin_id is None:
            raise RuntimeError(f"no piece twin is tracked on {square}")
        return twin_id

    def human_move(square: str, x_mm: float, y_mm: float, z_m: float | None = None) -> None:
        assist.move(twin_on(square), x_mm, y_mm, z_m)

    x_mm, y_mm, _z = geometry.square_center_mm("e4")
    human_move("e2", x_mm, y_mm)
    results["legal"] = controller.settle_human_turn()
    _print_turn("legal e2e4", results["legal"], controller)
    if not results["legal"].ok:
        return results

    x_mm, y_mm, _z = geometry.square_center_mm("c4")
    human_move("e4", x_mm, y_mm)
    results["illegal"] = controller.settle_human_turn()
    _print_turn("illegal e4c4", results["illegal"], controller)

    king = chess.square_name(engine.board.king(chess.BLACK))
    kx, ky, _z = geometry.square_center_mm(king)
    # Nudge the king 12 mm toward rank 9, past the back edge of e8. Nudging it
    # sideways makes the tall king's cross spill into f8 or d8; this way it stays on
    # e8 and reads 6.7 mm off centre (threshold 6 mm).
    human_move(king, kx, ky - 12.0)
    results["displaced"] = controller.settle_human_turn()
    _print_turn(f"displaced king ({king})", results["displaced"], controller)

    white_pawns = [
        chess.square_name(sq)
        for sq, piece in engine.board.piece_map().items()
        if piece.piece_type == chess.PAWN and piece.color == chess.WHITE
    ]
    # The pawn the human just pushed (e4) is the one the thief takes.
    pawn = "e4" if "e4" in white_pawns else white_pawns[0]
    # The thief sets the pawn down on the table beyond the h-file, out of the overhead view.
    human_move(pawn, 300.0, -40.0)
    results["stolen"] = controller.settle_human_turn()
    _print_turn(f"stolen pawn ({pawn})", results["stolen"], controller)
    return results


def _setup_live_session(backend: CyberwaveRobotBackend, scene: dict):
    geometry = geometry_from_scene(scene)
    # Measured from a real MuJoCo frame, see config/scene_config.json.
    homography = scene_homography(scene, geometry)
    backend.view_check = lambda frame: board_view_clear(frame, homography, geometry)
    assist = build_grasp_assist(backend, scene, geometry)
    backend.grasp_assist = assist
    limits = backend.limits
    trays = TrayState.build(geometry, limits)
    spares = scene.get("spare_twin_ids", {})
    for info in spares.values():
        trays.stock(info["color"], info["kind"])
    if not spares:
        trays.stock("white", "p")
    engine = ChessEngine(scene.get("start_fen"), depth=8)
    metrics = TrialMetrics()
    planner = Planner(geometry, limits)
    controller = ClosedLoopController(engine, backend, planner, trays, homography, metrics)
    return geometry, assist, engine, metrics, controller


def live_demo(backend: CyberwaveRobotBackend, scene: dict) -> int:
    geometry, assist, _engine, metrics, controller = _setup_live_session(backend, scene)
    print("live demo, MQTT on port 8883, simulation will be stopped on exit")
    results = run_demo_sequence(controller, assist, scene, geometry)
    print(metrics.to_markdown())
    keys = ("legal", "illegal", "displaced", "stolen")
    return 0 if all(key in results and results[key].ok for key in keys) else 1


def live_interactive(backend: CyberwaveRobotBackend, scene: dict) -> int:
    geometry, assist, engine, metrics, controller = _setup_live_session(backend, scene)
    print("interactive live mode, MQTT on port 8883, simulation will be stopped on exit")
    reset_scene_pieces(assist, scene, geometry)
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
    print(
        "Drag or cheat a piece in Cyberwave and press Enter, or type:\n"
        "  move <from> <to>  (e.g. move e2 e4, move e4 c4)\n"
        "  nudge <sq>        (e.g. nudge e8)\n"
        "  remove <sq>       (e.g. remove e4)\n"
        "  add <sq>          (sneak the spare pawn onto an empty square, e.g. add d4)\n"
        "  reset | quit"
    )

    def twin_on(square: str) -> str:
        x_mm, y_mm, _z = geometry.square_center_mm(square)
        twin_id = assist.nearest(x_mm, y_mm)
        if twin_id is None:
            raise ValueError(f"no piece twin tracked on {square}")
        return twin_id

    turn = 0
    while True:
        try:
            raw = input("\n[turn ready] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        parts = raw.lower().split()
        if parts and parts[0] in ("q", "quit", "exit"):
            break
        if parts and parts[0] == "reset":
            reset_scene_pieces(assist, scene, geometry)
            controller.trays.reset()  # spare back in its slot, graveyard empty
            engine.board.set_fen(scene.get("start_fen") or chess.STARTING_FEN)
            print("board reset to start position")
            continue
        try:
            if parts and parts[0] == "move" and len(parts) == 3:
                x_mm, y_mm, _z = geometry.square_center_mm(parts[2])
                assist.move(twin_on(parts[1]), x_mm, y_mm)
                label = f"move {parts[1]} -> {parts[2]}"
            elif parts and parts[0] == "nudge" and len(parts) == 2:
                kx, ky, _z = geometry.square_center_mm(parts[1])
                assist.move(twin_on(parts[1]), kx, ky - 12.0)
                label = f"nudge {parts[1]}"
            elif parts and parts[0] == "remove" and len(parts) == 2:
                assist.move(twin_on(parts[1]), 300.0, -40.0)
                label = f"remove {parts[1]}"
            elif parts and parts[0] == "add" and len(parts) == 2:
                add_spare_to_square(assist, controller.trays, scene, geometry, parts[1])
                label = f"add {parts[1]}"
            elif not parts:
                turn += 1
                label = f"browser turn {turn}"
            else:
                print("unrecognized command; press Enter after moving in Cyberwave, or use move/nudge/remove/add/reset/quit")
                continue
        except (ValueError, KeyError) as exc:
            print(f"error: {exc}")
            continue

        result = controller.settle_human_turn()
        _print_turn(label, result, controller)

    print(metrics.to_markdown())
    return 0


_saved_turns = {"count": 0}


def save_turn_frame(controller: ClosedLoopController, title: str, result) -> Path | None:
    """Annotated overhead PNGs for one turn under ``artifacts/live_frames/``.

    ``NN_<title>.png`` is the first look (what the camera saw, with the
    verdict); ``NN_<title>_after.png`` is the final second look.
    """
    if controller.turn_frame is None or controller.turn_observation is None:
        return None
    import cv2

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    _saved_turns["count"] += 1
    slug = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")
    stem = FRAMES_DIR / f"{_saved_turns['count']:02d}_{slug}"
    verdict = controller.turn_verdict
    alert = verdict.alert["name"] if verdict is not None and verdict.alert else None
    lines = [f"verdict: {result.kind}  ok={result.ok}  retries={result.retries}"]
    if result.move_uci:
        lines.append(f"human {result.move_uci}" + (f"  ->  engine reply {result.reply_uci}" if result.reply_uci else ""))
    if verdict is not None:
        lines.append(verdict.detail)
    image = annotate_observation(
        controller.turn_frame,
        controller.homography,
        controller.geometry,
        controller.turn_observation,
        title,
        lines,
        expected=controller.turn_expected,
        offset_threshold_mm=controller.offset_threshold_mm,
        alert=alert,
    )
    path = stem.with_suffix(".png")
    cv2.imwrite(str(path), image[..., ::-1])
    if controller.last_frame is not None and controller.last_observation is not None:
        after = annotate_observation(
            controller.last_frame,
            controller.homography,
            controller.geometry,
            controller.last_observation,
            f"{title}: after",
            [result.trace[-1] if result.trace else ""],
        )
        cv2.imwrite(str(stem.parent / f"{stem.name}_after.png"), after[..., ::-1])
    return path


def _print_turn(title: str, result, controller: ClosedLoopController | None = None) -> None:
    print(title)
    for line in result.trace:
        print(f"  {line}")
    if controller is not None:
        try:
            path = save_turn_frame(controller, title, result)
        except Exception as exc:  # an overlay must never break a live run
            print(f"  (annotated frame not saved: {exc})")
            return
        if path is not None:
            print(f"  annotated frame: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live MuJoCo chess arm")
    parser.add_argument("--check-motion", action="store_true", help="Park, move, read encoders, grab one frame, stop.")
    parser.add_argument("--demo", action="store_true", help="Closed-loop chess and sabotage recovery in MuJoCo.")
    parser.add_argument("--interactive", action="store_true", help="Move or cheat pieces yourself and watch the arm respond.")
    args = parser.parse_args()
    modes = sum(bool(flag) for flag in (args.check_motion, args.demo, args.interactive))
    if modes != 1:
        parser.error("choose one of --check-motion, --demo, or --interactive")
    _require_key()
    scene = _load_scene()
    backend = CyberwaveRobotBackend(
        twin_id=scene["arm_twin_id"],
        camera_twin_id=scene["camera_twin_id"],
        environment_id=scene["environment_id"],
        runtime_mode="simulation",
        encoder_tolerance_deg=15.0,
    )
    try:
        print(f"connecting twin {scene['arm_twin_id']} in {scene['environment_id']}")
        backend.connect()
        if args.check_motion:
            return check_motion(backend, scene)
        if args.interactive:
            return live_interactive(backend, scene)
        return live_demo(backend, scene)
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
