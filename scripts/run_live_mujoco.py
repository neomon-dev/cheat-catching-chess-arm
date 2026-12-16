#!/usr/bin/env python3
"""Drive the chess arm on a live MuJoCo twin.

``--check-motion`` is the short check (on the order of half a minute once
the sim is up): park, a hover, the published e4 pose, gripper open and
close, one overhead frame, then stop the simulation.

``--demo`` runs the same closed loop as the offline demo against the live
camera and arm. Human sabotage is applied by moving the chess piece
twins; the arm's own motion is joint commands.

``--interactive`` takes commands (and one-word cheats: illegal, phantom,
theft, swap) and prints an ASCII board after every turn. ``--watch``
polls the overhead camera and reacts on its own whenever the board
settles into a new state, for pieces moved in the Cyberwave viewer.
Ctrl+C stops watching after the current step.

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
import math
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIECE_SETTLE_S = 1.5
FRAMES_DIR = ROOT / "artifacts" / "live_frames"
DEFAULT_OVERLAY = ROOT / "artifacts" / "live_vision_overlay.png"
OFF_BOARD_SPOT_MM = (300.0, -40.0)
# Piece heights (m) from make_assets.py, for carrying a piece just under the jaws.
PIECE_HEIGHT_M = {"king": 0.042, "queen": 0.040, "rook": 0.034, "bishop": 0.036, "knight": 0.034, "pawn": 0.0283}
sys.path.insert(0, str(ROOT / "src"))

import chess

from chess_arm.board import geometry_from_scene, piece_base_z_m
from chess_arm.controller import ClosedLoopController
from chess_arm.engine import ChessEngine
from chess_arm.hud import format_hud, render_overlay, to_ascii, write_overlay
from chess_arm.presets import PRESET_NAMES, PresetError, choose_preset
from chess_arm.sabotage import (
    DISPLACED_PIECE,
    EXTRA_PIECE,
    KIND_NAME,
    ILLEGAL_MOVE,
    LEGAL_MOVE,
    STOLEN_PIECE,
    SWAPPED_PIECES,
    UNEXPLAINED,
    color_map,
)
from chess_arm.watch import BoardWatcher, StopFlag, sync_tracked_positions
from chess_arm.kinematics import E4_HOVER_60_MM_DEG, PARKED_POSE_DEG, forward_grasp, solve_ik
from chess_arm.metrics import TrialMetrics
from chess_arm.motion import DEFAULT_MOTION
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
        print(f"  encoder worst drift {worst:.2f} deg")
    frame = backend.capture_frame()
    print(f"overhead frame {tuple(frame.shape)}")
    if tuple(frame.shape) != (360, 640, 3):
        print("  expected a 640x360 MuJoCo frame (height, width, 3); got the shape above")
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

    def tip_locator(joints_deg: dict[str, float]) -> tuple[float, float, float] | None:
        """World (x, y) and height above the board of the grasp centre (forward kinematics)."""
        if not all(name in joints_deg for name in "12345"):
            return None
        local_x, local_y, z = forward_grasp(joints_deg)
        x, y = geometry.arm_to_world(local_x, local_y)
        return (x, y, z)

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
        tip_locator=tip_locator,
        grip_height_mm=geometry.grasp_z_mm,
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


PIECE_CLEARANCE_MM = 22.0
OFF_BOARD_SLOTS_MM = tuple((300.0 + 40.0 * col, -40.0 - 36.0 * row) for col in range(2) for row in range(6))


def twin_names(scene: dict) -> dict[str, str]:
    """Twin id -> "white pawn" style name for every movable piece twin."""
    names = {info["twin_id"]: info["piece"].replace("_", " ") for info in scene["piece_twin_ids"].values()}
    for info in scene.get("spare_twin_ids", {}).values():
        names[info["twin_id"]] = f"{info['color']} {KIND_NAME.get(info.get('kind', 'p'), 'pawn')}"
    return names


def free_off_board_spot(assist: SimGraspAssist, ignore: str | None = None) -> tuple[float, float]:
    """First table spot beside the board that no tracked piece twin is standing near."""
    for x_mm, y_mm in OFF_BOARD_SLOTS_MM:
        crowded = any(
            math.hypot(px - x_mm, py - y_mm) < PIECE_CLEARANCE_MM
            for twin_id, (px, py) in assist.positions.items()
            if twin_id != ignore
        )
        if not crowded:
            return (x_mm, y_mm)
    raise ValueError("no free spot left beside the board; type 'reset'")


def occupant_of(assist: SimGraspAssist, x_mm: float, y_mm: float, ignore: str | None = None) -> str | None:
    """Tracked piece twin standing within one piece-width of the point, other than ignore."""
    best, best_d = None, PIECE_CLEARANCE_MM
    for twin_id, (px, py) in assist.positions.items():
        if twin_id == ignore:
            continue
        d = math.hypot(px - x_mm, py - y_mm)
        if d < best_d:
            best, best_d = twin_id, d
    return best


def remove_piece(assist: SimGraspAssist, twin_id: str) -> tuple[float, float]:
    """Take a piece off the board onto its own free spot, so removed pieces never stack."""
    spot = free_off_board_spot(assist, ignore=twin_id)
    assist.move(twin_id, *spot)
    return spot


def set_captured_aside(assist: SimGraspAssist, scene: dict, trays: TrayState, twin_id: str) -> str | None:
    """Stand a captured twin in a free spare-tray slot and book it there.

    That is where a player would put a taken piece, and the arm can reach
    it: if the capture turns out to be illegal, the arm puts this very
    piece back. Returns the slot as text, or None when no slot is free.
    """
    info = next((i for i in scene["piece_twin_ids"].values() if i["twin_id"] == twin_id), None)
    if info is None:
        return None
    color, kind_name = info["piece"].split("_", 1)
    kind = {name: letter for letter, name in KIND_NAME.items()}.get(kind_name)
    if kind is None:
        return None
    for point in trays.free_spare_points():
        if occupant_of(assist, point[0], point[1], ignore=twin_id) is None:
            assist.move(twin_id, point[0], point[1])
            trays.set_aside(color, kind, point)
            return f"({point[0]:.0f}, {point[1]:.0f})"
    return None


def move_piece(
    assist: SimGraspAssist,
    scene: dict,
    geometry,
    source: str,
    dest: str,
    trays: TrayState | None = None,
) -> str:
    """The "move <from> <to>" cheat: reject a blocked target, take a captured piece off first.

    Two rigid bodies placed on the same spot make MuJoCo shove one of them
    sideways, which the camera then reads as a different move. So a piece
    is never put onto an occupied square: an own-colour (or the same)
    square is refused before anything moves, and a capture lifts the captured
    twin off the board and lets it settle before the mover arrives. With
    ``trays`` the captured twin goes to a free spare-tray slot the arm can
    reach (see :func:`set_captured_aside`); otherwise to a spot beside the board.
    """
    colors, names = twin_colors(scene), twin_names(scene)
    sx, sy, _z = geometry.square_center_mm(source)
    dx, dy, _z = geometry.square_center_mm(dest)
    mover = assist.nearest(sx, sy)
    if mover is None:
        raise ValueError(f"no piece twin tracked on {source}")
    if source == dest:
        raise ValueError(f"{source} to {dest} is the same square; pick a different target")
    victim = occupant_of(assist, dx, dy, ignore=mover)
    if victim is not None:
        if colors.get(victim) == colors.get(mover):
            raise ValueError(
                f"{dest} already holds a {names.get(victim, 'piece')}; pick an empty square or use 'swap'"
            )
        if trays is None or set_captured_aside(assist, scene, trays, victim) is None:
            remove_piece(assist, victim)
    assist.move(mover, dx, dy)
    return f"move {source} -> {dest}" + (" (capture)" if victim is not None else "")


def swap_pieces(assist: SimGraspAssist, geometry, first: str, second: str) -> None:
    """Trade two pieces through the parking bay so the twins never overlap."""
    ax, ay, _z = geometry.square_center_mm(first)
    bx, by, _z = geometry.square_center_mm(second)
    a_twin, b_twin = assist.nearest(ax, ay), assist.nearest(bx, by)
    if a_twin is None or b_twin is None or a_twin == b_twin:
        raise ValueError(f"need a piece on both {first} and {second} to swap")
    settle, assist.settle_s = assist.settle_s, 0.0
    try:
        assist.move(a_twin, *assist.hold_bay_mm)
        assist.move(b_twin, ax, ay)
        assist.move(a_twin, bx, by)
    finally:
        assist.settle_s = settle
    time.sleep(PIECE_SETTLE_S)


def add_spare_to_square(
    assist: SimGraspAssist,
    trays: TrayState,
    scene: dict,
    geometry,
    square: str,
    color: str | None = None,
) -> None:
    """``add <sq> [white|black]``: sneak a spare pawn onto an empty square, keeping the tray books in step.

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
    occupant = occupant_of(assist, x_mm, y_mm)
    if occupant is not None:
        held = twin_names(scene).get(occupant, "piece")
        raise ValueError(f"{square} already holds a {held}; pick an empty square")
    if color is not None:
        spares = [spare for spare in spares if spare["color"] == color]
        if not spares:
            raise ValueError(f"there is no {color} spare pawn")

    def off_board(spare: dict) -> bool:
        sx, sy = assist.positions.get(spare["twin_id"], (spare["x_mm"], spare["y_mm"]))
        return not assist.on_board(sx, sy)

    free = [spare for spare in spares if off_board(spare)]
    if not free:
        where = []
        for spare in spares:
            sx, sy = assist.positions.get(spare["twin_id"], (spare["x_mm"], spare["y_mm"]))
            where.append(f"{spare['color']} on {geometry.mm_to_square(sx, sy) or 'the board'}")
        raise ValueError(
            f"the spare pawn is already on the board ({', '.join(where)}), e.g. it "
            "filled in for a removed piece; type 'reset' to put it back in its tray"
        )
    spare = free[0]
    twin_id = spare["twin_id"]
    if trays.take_spare(spare["color"], spare["kind"], prefer_set_aside=False) is None:
        raise ValueError("the spare pawn is not available in the tray; type 'reset'")
    assist.move(twin_id, x_mm, y_mm)


def run_demo_sequence(controller: ClosedLoopController, assist: SimGraspAssist, scene: dict, geometry) -> dict:
    """reset -> verify start -> legal e2e4 -> illegal e4c4 -> illegal capture -> displaced king -> stolen pawn."""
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
    before = engine.board.copy()
    results["legal"] = controller.settle_human_turn()
    report_turn("legal e2e4", before, results["legal"], controller, DEFAULT_OVERLAY)
    if not results["legal"].ok:
        return results

    x_mm, y_mm, _z = geometry.square_center_mm("c4")
    human_move("e4", x_mm, y_mm)
    before = engine.board.copy()
    results["illegal"] = controller.settle_human_turn()
    report_turn("illegal e4c4", before, results["illegal"], controller, DEFAULT_OVERLAY)

    # The pawn takes a black piece it could never reach; the arm puts the pawn
    # back, then returns the captured piece from the spare tray.
    legal = {move.uci() for move in engine.board.legal_moves}
    victims = [
        chess.square_name(sq)
        for sq, piece in engine.board.piece_map().items()
        if piece.color == chess.BLACK
        and piece.piece_type != chess.KING
        and f"e4{chess.square_name(sq)}" not in legal
    ]
    if victims:
        victim = sorted(victims, key=lambda sq: (sq[1], sq[0]))[0]
        move_piece(assist, scene, geometry, "e4", victim, trays=controller.trays)
        before = engine.board.copy()
        results["illegal_capture"] = controller.settle_human_turn()
        report_turn(f"illegal capture e4x{victim}", before, results["illegal_capture"], controller, DEFAULT_OVERLAY)

    king =chess.square_name(engine.board.king(chess.BLACK))
    kx, ky, _z = geometry.square_center_mm(king)
    # Nudge the king 12 mm toward rank 9, past the back edge of e8. Nudging it
    # sideways makes the tall king's cross spill into f8 or d8; this way it stays on
    # e8 and reads 6.7 mm off centre (threshold 6 mm).
    human_move(king, kx, ky - 12.0)
    before = engine.board.copy()
    results["displaced"] = controller.settle_human_turn()
    report_turn(f"displaced king ({king})", before, results["displaced"], controller, DEFAULT_OVERLAY)

    white_pawns = [
        chess.square_name(sq)
        for sq, piece in engine.board.piece_map().items()
        if piece.piece_type == chess.PAWN and piece.color == chess.WHITE
    ]
    # The pawn the human just pushed (e4) is the one the thief takes.
    pawn = "e4" if "e4" in white_pawns else white_pawns[0]
    # The thief sets the pawn down on the table beyond the h-file, out of the overhead view.
    human_move(pawn, 300.0, -40.0)
    before = engine.board.copy()
    results["stolen"] = controller.settle_human_turn()
    report_turn(f"stolen pawn ({pawn})", before, results["stolen"], controller, DEFAULT_OVERLAY)
    return results


def staging_point(geometry) -> tuple[float, float, float] | None:
    """Where every arm move starts and ends: above the parked gripper, at transit height.

    The parked pose is beside the board with the gripper tilted. Moving
    between it and this point is a short joint-space glide; everything
    from here on is a straight, level gripper path, so the arm no longer
    swings up in a big arc on its way out to the board.
    """
    x_mm, y_mm = geometry.arm_to_world(*forward_grasp(PARKED_POSE_DEG)[:2])
    point = (x_mm, y_mm, geometry.transit_z_mm)
    try:
        solve_ik(*geometry.arm_ik_target_mm(*point))
    except Exception:
        return None
    return point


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
    planner = Planner(geometry, limits, motion=DEFAULT_MOTION, staging_mm=staging_point(geometry))
    controller = ClosedLoopController(
        engine, backend, planner, trays, homography, metrics,
        on_step=lambda line: print(f"  {to_ascii(line)}", flush=True),
    )
    return geometry, assist, engine, metrics, controller


def live_demo(backend: CyberwaveRobotBackend, scene: dict) -> int:
    geometry, assist, _engine, metrics, controller = _setup_live_session(backend, scene)
    print("live demo, MQTT on port 8883, simulation will be stopped on exit")
    results = run_demo_sequence(controller, assist, scene, geometry)
    for key, expected in DEMO_RULINGS.items():
        if key in results:
            score_turn(metrics, expected, results[key].kind)
    print(metrics.to_markdown())
    keys = ("legal", "illegal", "illegal_capture", "displaced", "stolen")
    return 0 if all(key in results and results[key].ok for key in keys) else 1


def twin_colors(scene: dict) -> dict[str, str]:
    """Twin id -> "white" / "black" for every movable piece twin."""
    colors = {info["twin_id"]: info["piece"].split("_")[0] for info in scene["piece_twin_ids"].values()}
    for info in scene.get("spare_twin_ids", {}).values():
        colors[info["twin_id"]] = info["color"]
    return colors


def sync_from_camera(assist: SimGraspAssist, controller: ClosedLoopController, scene: dict, geometry, observation) -> None:
    """Re-book piece twins a person moved in the Cyberwave viewer, so the arm grasps the right one."""
    spares = {info["twin_id"]: info for info in scene.get("spare_twin_ids", {}).values()}
    was_off = {t for t in spares if not assist.on_board(*assist.positions.get(t, (1e9, 1e9)))}
    notes = sync_tracked_positions(
        assist.positions,
        twin_colors(scene),
        geometry,
        observation,
        on_board=assist.on_board,
        off_board_spot=OFF_BOARD_SPOT_MM,
    )
    for twin_id in was_off:
        if assist.on_board(*assist.positions[twin_id]):
            info = spares[twin_id]
            controller.trays.take_spare(info["color"], info["kind"])
    for note in notes:
        print(f"  {note}")


def verify_start(controller: ClosedLoopController, engine: ChessEngine, scene: dict) -> bool:
    start = controller.observe().occupancy_map()
    expected = color_map(engine.board)
    wrong = {sq: (start[sq], expected.get(sq, "empty")) for sq in start if start[sq] != expected.get(sq, "empty")}
    if wrong:
        print(f"start position does not match {scene.get('start_fen')}: {wrong} (seen, expected)")
        return False
    print("start position verified from the camera")
    return True


def perform_preset(name: str, assist: SimGraspAssist, controller: ClosedLoopController, scene: dict, geometry) -> str:
    """Carry out one of the one-word cheats on the MuJoCo piece twins. Returns a label."""
    spare_colors = tuple(
        info["color"]
        for info in scene.get("spare_twin_ids", {}).values()
        if not assist.on_board(*assist.positions.get(info["twin_id"], (info["x_mm"], info["y_mm"])))
    )
    preset = choose_preset(name, controller.engine.board, controller.planner.square_is_reachable, spare_colors)

    def twin_on(square: str) -> str:
        x_mm, y_mm, _z = geometry.square_center_mm(square)
        twin_id = assist.nearest(x_mm, y_mm)
        if twin_id is None:
            raise ValueError(f"no piece twin tracked on {square}")
        return twin_id

    if preset.action == "move":
        move_piece(assist, scene, geometry, *preset.squares, trays=controller.trays)
    elif preset.action == "add":
        add_spare_to_square(assist, controller.trays, scene, geometry, preset.squares[0])
    elif preset.action == "remove":
        remove_piece(assist, twin_on(preset.squares[0]))
    elif preset.action == "swap":
        swap_pieces(assist, geometry, *preset.squares)
    elif preset.action == "move2":
        first, second = preset.squares[:2], preset.squares[2:]
        move_piece(assist, scene, geometry, *first, trays=controller.trays)
        move_piece(assist, scene, geometry, *second, trays=controller.trays)
    return f"{name}: {preset.description}"


def run_watch(
    controller: ClosedLoopController,
    assist: SimGraspAssist,
    scene: dict,
    geometry,
    *,
    poll_interval_s: float,
    stable_reads: int,
    overlay_path: Path,
) -> int:
    """Poll the overhead camera until Ctrl+C and settle every stable board change."""
    flag = StopFlag()
    previous = signal.getsignal(signal.SIGINT)

    def on_sigint(_signum, _frame) -> None:
        if flag.requested:
            raise KeyboardInterrupt
        flag.requested = True
        print("\nCtrl+C: stopping watch after the current step (Ctrl+C again to abort it)")

    def handle(observation):
        print("\nboard change seen and stable; refereeing")
        sync_from_camera(assist, controller, scene, geometry, observation)
        before = controller.engine.board.copy()
        result = controller.settle_human_turn()
        report_turn("watch: board change", before, result, controller, overlay_path)
        return result

    watcher = BoardWatcher(
        controller.observe,
        lambda: color_map(controller.engine.board),
        handle,
        poll_interval_s=poll_interval_s,
        stable_reads=stable_reads,
        offset_threshold_mm=controller.offset_threshold_mm,
        should_stop=flag,
    )
    print(
        f"watching the board (camera every {poll_interval_s:.1f}s, {stable_reads} matching reads "
        "before acting). Move, add or remove pieces in the Cyberwave viewer. Ctrl+C to stop."
    )
    signal.signal(signal.SIGINT, on_sigint)
    try:
        stats = watcher.run()
    except KeyboardInterrupt:
        stats = watcher.stats
        print("watch aborted")
    finally:
        signal.signal(signal.SIGINT, previous)
    print(f"watch stopped: {stats.polls} camera reads, {stats.handled} changes handled")
    return 0


HELP = """commands:
  <Enter>           you moved pieces in the Cyberwave viewer:
                    referee the board now
  move <from> <to>  move a piece, e.g. move e2 e4 (legal) or move e4 c4
                    (illegal). Moving onto your own piece is refused;
                    moving onto an enemy piece captures it and sets
                    it down in the spare tray, so if the capture was
                    illegal the arm can put it back
  nudge <sq>        push a piece off its square centre, e.g. nudge e8
  remove <sq>       take a piece off the board, e.g. remove e4
  add <sq> [colour] sneak a spare pawn onto an empty square, e.g. add d4
                    or add d4 black (white is used first)
  watch             keep watching the camera and react on its own
                    (Ctrl+C returns here)
  board             print the current board
  reset             put every piece back on its start square
  help              this list
  quit              stop (MuJoCo is stopped on exit)
one-word cheats (squares picked from the current position):
  illegal           a pawn of the side to move jumps sideways or diagonally
  phantom           the spare pawn appears on an empty centre square
  theft             a piece vanishes; the arm brings a spare of its colour
                    and kind (or halts)
  swap              a white and a black piece trade squares
  double            two pieces jump illegally at once; the arm puts
                    the whole position back"""


PRESET_RULINGS = {
    "illegal": ILLEGAL_MOVE,
    "phantom": EXTRA_PIECE,
    "theft": STOLEN_PIECE,
    "swap": SWAPPED_PIECES,
    "double": UNEXPLAINED,
}
DEMO_RULINGS = {
    "legal": LEGAL_MOVE,
    "illegal": ILLEGAL_MOVE,
    "illegal_capture": ILLEGAL_MOVE,
    "displaced": DISPLACED_PIECE,
    "stolen": STOLEN_PIECE,
}
COMMAND_RULINGS = {"nudge": DISPLACED_PIECE, "remove": STOLEN_PIECE, "add": EXTRA_PIECE}


def expected_ruling(command: str, parts: list[str], board: chess.Board) -> str | None:
    """The ruling a typed command should get, or None when it is unknown (Enter)."""
    if command in PRESET_RULINGS and len(parts) == 1:
        return PRESET_RULINGS[command]
    if command in COMMAND_RULINGS:
        return COMMAND_RULINGS[command]
    if command == "move" and len(parts) == 3:
        uci = parts[1] + parts[2]
        candidates = [uci, uci + "q"]
        legal = {move.uci() for move in board.legal_moves}
        return LEGAL_MOVE if any(c in legal for c in candidates) else ILLEGAL_MOVE
    return None


def score_turn(metrics: TrialMetrics, expected: str | None, detected: str) -> None:
    """Count the ruling against what the command did: cheats in the detection score."""
    if expected is None:
        return
    metrics.record_classification(expected, detected)
    if expected != LEGAL_MOVE:
        metrics.record_cheat(expected, detected)


def live_interactive(
    backend: CyberwaveRobotBackend,
    scene: dict,
    *,
    poll_interval_s: float = 1.5,
    stable_reads: int = 2,
    overlay_path: Path = DEFAULT_OVERLAY,
) -> int:
    geometry, assist, engine, metrics, controller = _setup_live_session(backend, scene)
    print("interactive live mode, MQTT on port 8883, simulation will be stopped on exit")
    reset_scene_pieces(assist, scene, geometry)
    if not verify_start(controller, engine, scene):
        return 1
    print(HELP)
    print(format_hud(engine.board, engine.board, None, None, label="start position"))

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
        command = parts[0] if parts else ""
        if command in ("q", "quit", "exit"):
            break
        if command in ("help", "h", "?"):
            print(HELP)
            continue
        if command == "board":
            print(format_hud(engine.board, engine.board, None, None, label="current position"))
            continue
        if command == "reset":
            reset_scene_pieces(assist, scene, geometry)
            controller.trays.reset()  # spare back in its slot, graveyard empty
            engine.board.set_fen(scene.get("start_fen") or chess.STARTING_FEN)
            print("board reset to start position")
            print(format_hud(engine.board, engine.board, None, None, label="start position"))
            continue
        if command == "watch":
            run_watch(
                controller, assist, scene, geometry,
                poll_interval_s=poll_interval_s, stable_reads=stable_reads, overlay_path=overlay_path,
            )
            continue
        observed_first = None
        try:
            if command in PRESET_NAMES and len(parts) == 1:
                label = perform_preset(command, assist, controller, scene, geometry)
            elif command == "move" and len(parts) == 3:
                label = move_piece(assist, scene, geometry, parts[1], parts[2], trays=controller.trays)
            elif command == "nudge" and len(parts) == 2:
                kx, ky, _z = geometry.square_center_mm(parts[1])
                mover = twin_on(parts[1])
                if occupant_of(assist, kx, ky - 12.0, ignore=mover) is not None:
                    raise ValueError(f"nudging {parts[1]} would push it into a neighbouring piece")
                assist.move(mover, kx, ky - 12.0)
                label = f"nudge {parts[1]}"
            elif command == "remove" and len(parts) == 2:
                remove_piece(assist, twin_on(parts[1]))
                label = f"remove {parts[1]}"
            elif command == "add" and len(parts) in (2, 3):
                if len(parts) == 3 and parts[2] not in ("white", "black"):
                    raise ValueError("add takes a square and optionally white or black, e.g. add d4 black")
                color = parts[2] if len(parts) == 3 else None
                add_spare_to_square(assist, controller.trays, scene, geometry, parts[1], color)
                label = " ".join(["add"] + parts[1:])
            elif not parts:
                turn += 1
                label = f"viewer turn {turn}"
                observed_first = controller.observe()
                sync_from_camera(assist, controller, scene, geometry, observed_first)
            else:
                print("unrecognized command; type help for the list")
                continue
        except (ValueError, KeyError) as exc:
            print(f"error: {exc}")
            continue

        before = engine.board.copy()
        expected = expected_ruling(command, parts, before)
        result = controller.settle_human_turn()
        score_turn(metrics, expected, result.kind)
        report_turn(label, before, result, controller, overlay_path)

    print(metrics.to_markdown())
    return 0


def live_watch(
    backend: CyberwaveRobotBackend, scene: dict, *, poll_interval_s: float, stable_reads: int, overlay_path: Path
) -> int:
    geometry, assist, engine, metrics, controller = _setup_live_session(backend, scene)
    print("watch mode, MQTT on port 8883, simulation will be stopped on exit")
    reset_scene_pieces(assist, scene, geometry)
    if not verify_start(controller, engine, scene):
        return 1
    print(format_hud(engine.board, engine.board, None, None, label="start position"))
    run_watch(
        controller, assist, scene, geometry,
        poll_interval_s=poll_interval_s, stable_reads=stable_reads, overlay_path=overlay_path,
    )
    print(metrics.to_markdown())
    return 0


def report_turn(title: str, before: chess.Board, result, controller: ClosedLoopController, overlay_path: Path | None) -> None:
    """Trace, ASCII HUD, numbered annotated frames and the live overlay for one turn."""
    _print_turn(title, result, controller)
    print(format_hud(before, controller.engine.board, controller.turn_observation, controller.turn_verdict, result, label=title))
    if overlay_path is None or controller.turn_frame is None or controller.turn_observation is None:
        return
    try:
        image = render_overlay(
            controller.turn_frame,
            controller.homography,
            controller.geometry,
            controller.turn_observation,
            before,
            controller.turn_verdict,
            title,
            [result.trace[-1]] if result.trace else [],
            offset_threshold_mm=controller.offset_threshold_mm,
        )
        path = write_overlay(overlay_path, image)
        print(f"  vision overlay: {path}")
    except Exception as exc:  # an overlay must never break a live run
        print(f"  (vision overlay not saved: {exc})")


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
    if controller is None or controller.on_step is None:
        for line in result.trace:
            print(f"  {to_ascii(line)}")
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
    parser.add_argument("--watch", action="store_true", help="Poll the camera and react to pieces moved in the Cyberwave viewer.")
    parser.add_argument("--poll-interval", type=float, default=1.5, help="Seconds between camera reads in watch mode (default 1.5).")
    parser.add_argument("--stable-reads", type=int, default=2, help="Matching reads before a change counts (default 2).")
    parser.add_argument("--overlay-path", type=Path, default=DEFAULT_OVERLAY, help="Annotated overhead PNG updated after each detection.")
    args = parser.parse_args()
    modes = sum(bool(flag) for flag in (args.check_motion, args.demo, args.interactive, args.watch))
    if modes != 1:
        parser.error("choose one of --check-motion, --demo, --interactive or --watch")
    if args.poll_interval <= 0 or args.stable_reads < 1:
        parser.error("--poll-interval must be positive and --stable-reads at least 1")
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
        watch_options = {
            "poll_interval_s": args.poll_interval,
            "stable_reads": args.stable_reads,
            "overlay_path": args.overlay_path,
        }
        if args.interactive:
            return live_interactive(backend, scene, **watch_options)
        if args.watch:
            return live_watch(backend, scene, **watch_options)
        return live_demo(backend, scene)
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
