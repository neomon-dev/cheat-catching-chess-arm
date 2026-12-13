"""Watch-mode debouncing, one-word cheats, the ASCII HUD, cosine easing and the vision overlay."""

import math

import chess
import numpy as np
import pytest

from chess_arm.board import BoardGeometry
from chess_arm.controller import build_offline_cell
from chess_arm.hud import ascii_board, format_hud, render_overlay, ruling, to_ascii, write_overlay
from chess_arm.planner import EASE_PEAK_RATE, MAX_STEP_DEG, Planner, ease_cosine, glide_path, segment_steps
from chess_arm.presets import PresetError, choose_preset
from chess_arm.sabotage import SWAPPED_PIECES, classify, color_map, observation_from_board
from chess_arm.watch import BoardWatcher, StopFlag, board_signature, sync_tracked_positions

FEN = "4k2r/4p3/8/8/8/8/4P3/4K2R w - - 0 1"


def _cell():
    return build_offline_cell(FEN, depth=2, seed=5)


# --- watch mode -----------------------------------------------------------


def _scripted_watcher(cell, frames, **kwargs):
    """A watcher whose camera plays back a list of board mutations, one per poll."""
    script = list(frames)

    def observe():
        if script:
            step = script.pop(0)
            if step is not None:
                step()
        return cell.controller.observe()

    handled = []

    def handle(_observation):
        result = cell.controller.settle_human_turn()
        handled.append(result)
        return result

    watcher = BoardWatcher(
        observe,
        lambda: color_map(cell.engine.board),
        handle,
        poll_interval_s=0.0,
        sleep=lambda _s: None,
        log=lambda _msg: None,
        **kwargs,
    )
    return watcher, handled


def test_watch_waits_for_two_matching_reads_before_acting():
    cell = _cell()
    # Poll 1: calm. Poll 2: pawn mid-drag on d3. Poll 3: dropped on c4. Poll 4: still c4 -> act.
    frames = [
        None,
        lambda: cell.robot.relocate("e2", "d3"),
        lambda: cell.robot.relocate("d3", "c4"),
        None,
        None,
        None,
    ]
    watcher, handled = _scripted_watcher(cell, frames, stable_reads=2)
    for _ in range(3):
        watcher.poll_once()
    assert handled == []  # never fired mid-drag
    watcher.poll_once()
    assert len(handled) == 1
    assert handled[0].kind == "illegal_move" and handled[0].ok, handled[0].trace
    assert cell.robot.piece_on("e2") is not None and cell.robot.piece_on("c4") is None
    # The board is back to the engine position: further polls stay quiet.
    watcher.poll_once()
    watcher.poll_once()
    assert len(handled) == 1
    assert watcher.stats.ignored_unstable >= 1


def test_watch_plays_a_legal_move_and_follows_the_game():
    cell = _cell()
    watcher, handled = _scripted_watcher(cell, [lambda: cell.robot.relocate("e2", "e4"), None, None, None])
    watcher.run(max_polls=4)
    assert len(handled) == 1 and handled[0].kind == "legal_move" and handled[0].ok
    assert len(cell.engine.board.move_stack) == 2  # human move + engine reply


def test_watch_does_not_loop_on_a_change_it_could_not_fix():
    cell = _cell()
    # Two pieces vanish and one appears. The arm puts the stray piece into one
    # hole, then halts: no spare rook. The partly fixed board is refereed once
    # more, halts again, and the watcher then leaves it alone.
    def mess():
        cell.robot.steal("e2")
        cell.robot.steal("h1")
        cell.robot.add("a5", "white")

    watcher, handled = _scripted_watcher(cell, [mess] + [None] * 8)
    watcher.run(max_polls=9)
    assert handled[0].kind == "unexplained" and not handled[0].ok
    assert len(handled) <= 2 and not any(result.ok for result in handled)


def test_watch_stops_on_the_flag_between_polls():
    cell = _cell()
    flag = StopFlag()
    calls = []

    def observe():
        calls.append(1)
        if len(calls) == 3:
            flag.requested = True  # Ctrl+C arrives during the third read
        return cell.controller.observe()

    watcher = BoardWatcher(
        observe, lambda: color_map(cell.engine.board), lambda _o: None,
        poll_interval_s=1.0, sleep=lambda _s: None, should_stop=flag, log=lambda _m: None,
    )
    stats = watcher.run()
    assert stats.polls == 3


def test_board_signature_tracks_off_centre_squares():
    board = chess.Board(FEN)
    calm = board_signature(observation_from_board(board))
    nudged = board_signature(observation_from_board(board, offsets={"e8": (0.0, 9.0)}))
    assert calm != nudged and nudged[1] == ("e8",)


def test_sync_rebooks_pieces_moved_outside_the_program():
    geometry = BoardGeometry()
    board = chess.Board(FEN)
    positions, colors = {}, {}
    for sq, piece in board.piece_map().items():
        name = chess.square_name(sq)
        twin = f"twin_{name}"
        x, y, _z = geometry.square_center_mm(name)
        positions[twin] = (x, y)
        colors[twin] = "white" if piece.color else "black"
    positions["spare"] = (-500.0, -500.0)
    colors["spare"] = "white"
    left, right = geometry.origin_x_mm, geometry.origin_x_mm + geometry.width_mm
    on_board = lambda x, y: left <= x <= right and geometry.origin_y_mm <= y <= geometry.near_edge_y_mm
    # In the viewer: e2 pawn dragged to c4, h8 rook taken away, spare dropped on d5.
    seen = observation_from_board(board, overrides={"e2": "empty", "c4": "white", "h8": "empty", "d5": "white"})
    notes = sync_tracked_positions(positions, colors, geometry, seen, on_board=on_board)
    assert geometry.mm_to_square(*positions["twin_e2"]) == "c4"
    assert geometry.mm_to_square(*positions["spare"]) == "d5"
    assert not on_board(*positions["twin_h8"])
    assert len(notes) == 3


# --- presets ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected_kind",
    [("illegal", "illegal_move"), ("phantom", "extra_piece"), ("theft", "stolen_piece"), ("swap", "swapped_pieces")],
)
def test_each_preset_is_caught_and_undone(name, expected_kind):
    cell = _cell()
    preset = choose_preset(name, cell.engine.board, cell.planner.square_is_reachable)
    if preset.action == "move":
        cell.robot.relocate(*preset.squares)
    elif preset.action == "add":
        cell.trays.take_spare("white", "p")
        cell.robot.add_spare(preset.squares[0])
    elif preset.action == "remove":
        cell.robot.steal(preset.squares[0])
    else:
        cell.robot.swap(*preset.squares)
    result = cell.controller.settle_human_turn()
    assert result.kind == expected_kind and result.ok, result.trace
    assert cell.controller.observe().occupancy_map() == color_map(cell.engine.board)


def test_illegal_preset_moves_a_pawn_sideways_or_diagonally():
    preset = choose_preset("illegal", chess.Board(FEN))
    src, dst = preset.squares
    assert src == "e2" and chess.square_rank(chess.parse_square(dst)) in (1, 2)


def test_swap_needs_one_white_and_one_black_piece():
    board = chess.Board(FEN)
    a, b = choose_preset("swap", board).squares
    assert board.piece_at(chess.parse_square(a)).color != board.piece_at(chess.parse_square(b)).color
    swapped = board.copy()
    pa, pb = swapped.remove_piece_at(chess.parse_square(a)), swapped.remove_piece_at(chess.parse_square(b))
    swapped.set_piece_at(chess.parse_square(a), pb)
    swapped.set_piece_at(chess.parse_square(b), pa)
    assert classify(board, observation_from_board(swapped)).kind == SWAPPED_PIECES


def test_theft_falls_back_when_no_spare_colour_matches():
    preset = choose_preset("theft", chess.Board(FEN), spare_colors=())
    assert preset.squares[0] in ("e2", "e7")
    with pytest.raises(PresetError):
        choose_preset("theft", chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1"))
    with pytest.raises(PresetError):
        choose_preset("teleport", chess.Board(FEN))


# --- HUD ----------------------------------------------------------------------


def test_hud_is_ascii_and_shows_the_ruling_and_diff():
    cell = _cell()
    before = cell.engine.board.copy()
    cell.robot.relocate("e2", "d2")
    result = cell.controller.settle_human_turn()
    text = format_hud(before, cell.engine.board, cell.controller.turn_observation, cell.controller.turn_verdict, result, label="illegal")
    text.encode("ascii")  # PowerShell 5.1 safe
    assert "ruling       : ILLEGAL" in text
    assert "detected     : e2 -> d2" in text
    assert "side to move : white" in text
    assert "[P]" in text and "[.]" in text


def test_ascii_board_layout_and_rulings():
    lines = ascii_board({"e1": "K", "e8": "k"}, marked=["e8"])
    assert lines[0].strip() == "a  b  c  d  e  f  g  h"
    assert lines[2].startswith(" 8 |") and "[k]" in lines[2]
    assert len({len(line) for line in lines[1:-1]}) <= 2
    assert ruling("extra_piece") == "PHANTOM" and ruling("stolen_piece") == "MISSING"
    assert ruling("unexplained") == "MULTI-CHANGE" and ruling("legal_move") == "LEGAL"
    assert to_ascii("e2 \u2192 e4 3.0\u00b0") == "e2 -> e4 3.0 deg"


# --- easing -------------------------------------------------------------------


def test_cosine_ease_has_the_right_shape():
    assert ease_cosine(0.0) == 0.0 and ease_cosine(1.0) == pytest.approx(1.0)
    assert ease_cosine(0.5) == pytest.approx(0.5)
    assert ease_cosine(0.25) == pytest.approx(0.5 * (1 - math.cos(math.pi * 0.25)))
    # Slow at the ends, fastest in the middle.
    assert ease_cosine(0.05) < 0.01 and ease_cosine(0.55) - ease_cosine(0.45) > 0.15


def test_glide_path_is_cosine_eased_and_respects_the_step_limit():
    start = {"1": 0.0, "2": 0.0}
    end = {"1": 60.0, "2": -30.0}
    path = glide_path(start, end, MAX_STEP_DEG)
    count = segment_steps(start, end, MAX_STEP_DEG)
    assert len(path) == count == math.ceil(EASE_PEAK_RATE * 60.0 / MAX_STEP_DEG)
    for k, sample in enumerate(path, start=1):
        assert sample["1"] == pytest.approx(60.0 * ease_cosine(k / count))
    steps = [abs(b["1"] - a["1"]) for a, b in zip([start] + path, path)]
    assert max(steps) <= MAX_STEP_DEG + 1e-9
    assert steps[0] < steps[len(steps) // 2] / 4


def test_planned_transfer_starts_and_stops_gently():
    geometry = BoardGeometry()
    poses = Planner(geometry).plan_pick_place(geometry.grasp_mm("e2"), geometry.grasp_mm("e4"), "e2e4").poses
    for before, after in zip(poses, poses[1:]):
        for name in before.joints:
            assert abs(after.joints[name] - before.joints[name]) <= MAX_STEP_DEG + 1e-6


# --- overlay ------------------------------------------------------------------


@pytest.mark.parametrize("cheat, banner_red", [("illegal", True), ("legal", False)])
def test_overlay_renders_a_banner_and_writes_a_png(tmp_path, cheat, banner_red):
    cv2 = pytest.importorskip("cv2")
    cell = _cell()
    before = cell.engine.board.copy()
    if cheat == "illegal":
        cell.robot.relocate("e2", "d2")
    else:
        cell.robot.relocate("e2", "e4")
    result = cell.controller.settle_human_turn()
    image = render_overlay(
        cell.controller.turn_frame, cell.homography, cell.geometry, cell.controller.turn_observation,
        before, cell.controller.turn_verdict, "test", result.trace[-1:],
    )
    assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[0] > cell.controller.turn_frame.shape[0]
    r, g, _b = image[5, 5].tolist()
    assert (r > g + 60) == banner_red
    path = write_overlay(tmp_path / "overlay.png", image)
    loaded = cv2.imread(str(path))
    assert loaded is not None and loaded.shape == image.shape
    assert not (tmp_path / "overlay.tmp.png").exists()


def test_double_cheat_is_undone_as_one_position_restore():
    from chess_arm.presets import choose_preset

    cell = _cell()
    preset = choose_preset("double", cell.engine.board)
    assert preset.action == "move2" and len(set(preset.squares)) == 4
    cell.robot.relocate(*preset.squares[:2])
    cell.robot.relocate(*preset.squares[2:])
    result = cell.controller.settle_human_turn()
    assert result.kind == "unexplained" and result.ok, result.trace
    assert cell.controller.settle_human_turn().kind == "no_change"
