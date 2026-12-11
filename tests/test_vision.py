"""Homography round-trip and occupancy on rendered pixels."""

import json
from pathlib import Path

import numpy as np
import pytest

from chess_arm.board import BoardGeometry, geometry_from_scene
from chess_arm.sabotage import classify
from chess_arm.vision import (
    PlanarHomography,
    Sprite,
    SyntheticOverheadCamera,
    detect_board,
    dlt_homography,
    nadir_homography,
    scene_homography,
)
import chess


def _camera():
    return SyntheticOverheadCamera(BoardGeometry(), noise_sigma=2.0, lighting=0.18, seed=1)


def test_homography_roundtrip_on_the_board():
    geometry = BoardGeometry()
    camera = _camera()
    homography = camera.homography
    assert homography.method == "cv2.findHomography"
    points = []
    for square in geometry.squares():
        x_mm, y_mm, _z = geometry.square_center_mm(square)
        points.append((x_mm, y_mm))
    original = np.asarray(points, dtype=np.float64)
    pixels = homography.mm_to_pixel(original)
    assert pixels[:, 0].min() > 0 and pixels[:, 0].max() < camera.image_size[0]
    assert pixels[:, 1].min() > 0 and pixels[:, 1].max() < camera.image_size[1]
    restored = homography.pixel_to_mm(pixels)
    assert np.max(np.abs(restored - original)) < 0.2


def test_numpy_dlt_matches_opencv_on_mapped_points():
    geometry = BoardGeometry()
    camera = _camera()
    src = np.asarray(geometry.corners_mm(), dtype=np.float64)
    width, height = camera.image_size
    from chess_arm.vision import default_pixel_corners

    dst = default_pixel_corners(width, height)
    numpy_h = PlanarHomography(dlt_homography(src, dst), method="numpy.dlt")
    grid_x = np.linspace(geometry.origin_x_mm, geometry.origin_x_mm + geometry.width_mm, 5)
    grid_y = np.linspace(geometry.origin_y_mm, geometry.origin_y_mm + geometry.height_mm, 5)
    xx, yy = np.meshgrid(grid_x, grid_y)
    samples = np.stack([xx.ravel(), yy.ravel()], axis=1)
    opencv_px = camera.homography.mm_to_pixel(samples)
    numpy_px = numpy_h.mm_to_pixel(samples)
    assert np.max(np.abs(opencv_px - numpy_px)) < 0.5


def test_empty_board_is_empty_and_a_placed_piece_is_seen():
    geometry = BoardGeometry()
    camera = _camera()
    blank = camera.render([])
    observation = detect_board(blank, camera.homography, geometry)
    assert set(observation.occupancy_map().values()) == {"empty"}

    x_mm, y_mm, _z = geometry.square_center_mm("e4")
    frame = camera.render([Sprite(x_mm, y_mm, "white"), Sprite(*geometry.square_center_mm("a8")[:2], "black")])
    seen = detect_board(frame, camera.homography, geometry)
    colors = seen.occupancy_map()
    assert colors["e4"] == "white"
    assert colors["a8"] == "black"
    assert colors["d4"] == "empty"
    dx, dy = seen.offset_mm("e4")
    assert (dx * dx + dy * dy) ** 0.5 < 1.5


def test_centroid_reports_a_deliberate_offset():
    geometry = BoardGeometry()
    camera = _camera()
    x_mm, y_mm, _z = geometry.square_center_mm("d5")
    frame = camera.render([Sprite(x_mm + 7.5, y_mm - 1.5, "black")])
    seen = detect_board(frame, camera.homography, geometry)
    assert seen.occupancy_map()["d5"] == "black"
    dx, dy = seen.offset_mm("d5")
    assert dx == pytest.approx(7.5, abs=2.0)
    assert dy == pytest.approx(-1.5, abs=2.0)
    assert (dx * dx + dy * dy) ** 0.5 > 6.0


def test_nadir_homography_keeps_the_board_inside_a_640x360_frame():
    from chess_arm.vision import nadir_homography

    geometry = BoardGeometry()
    # Camera over the board centre, the pose recorded in the scene config.
    camera_xy = (geometry.pan_axis_x_mm, geometry.pan_axis_y_mm - geometry.near_edge_mm - geometry.height_mm / 2)
    homography = nadir_homography(geometry, camera_xy, 420.0, (640, 360), 58.72)
    corners = np.asarray(geometry.corners_mm(), dtype=np.float64)
    pixels = homography.mm_to_pixel(corners)
    assert pixels[:, 0].min() > 0 and pixels[:, 0].max() < 640
    assert pixels[:, 1].min() > 0 and pixels[:, 1].max() < 360
    restored = homography.pixel_to_mm(pixels)
    assert np.max(np.abs(restored - corners)) < 0.3


def test_starting_position_colors_match_python_chess():
    geometry = BoardGeometry()
    camera = _camera()
    board = chess.Board()
    sprites = []
    for square, piece in board.piece_map().items():
        name = chess.square_name(square)
        x_mm, y_mm, _z = geometry.square_center_mm(name)
        sprites.append(Sprite(x_mm, y_mm, "white" if piece.color else "black"))
    seen = detect_board(camera.render(sprites), camera.homography, geometry)
    expected = {
        chess.square_name(square): "white" if piece.color else "black"
        for square, piece in board.piece_map().items()
    }
    for square, color in seen.occupancy_map().items():
        assert color == expected.get(square, "empty")
    verdict = classify(board, seen)
    assert verdict.kind == "no_change"


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "mujoco_overhead_start.png"
# The real MuJoCo frame in the fixture was captured from the v3 six-piece start
# position; the live scene now starts from the 12-piece showcase (scene start_fen),
# so the fixture's own position is pinned here.
FIXTURE_FEN = "4k2r/4p3/8/8/8/8/4P3/4K2R w - - 0 1"


def _real_frame_rgb():
    cv2 = pytest.importorskip("cv2")
    bgr = cv2.imread(str(FIXTURE))
    assert bgr is not None and bgr.shape == (360, 640, 3)
    return np.ascontiguousarray(bgr[..., ::-1])


def _scene():
    return json.loads((ROOT / "config" / "scene_config.json").read_text(encoding="utf-8"))


def _expected_from_scene(scene):
    """Occupancy of the fixture frame (its pinned FEN, not the live scene's)."""
    board = chess.Board(FIXTURE_FEN)
    return {
        chess.square_name(square): "white" if piece.color else "black"
        for square, piece in board.piece_map().items()
    }


def test_scene_pieces_match_start_fen():
    scene = _scene()
    board = chess.Board(scene["start_fen"])
    fen_pieces = {
        chess.square_name(square): ("white_" if piece.color else "black_") + chess.piece_name(piece.piece_type)
        for square, piece in board.piece_map().items()
    }
    twins = {square: info["piece"] for square, info in scene["piece_twin_ids"].items()}
    assert twins == fen_pieces


def test_real_mujoco_frame_classifies_all_64_squares():
    scene = _scene()
    geometry = geometry_from_scene(scene)
    homography = scene_homography(scene, geometry)
    seen = detect_board(_real_frame_rgb(), homography, geometry).occupancy_map()
    expected = _expected_from_scene(scene)
    wrong = {s: (seen[s], expected.get(s, "empty")) for s in seen if seen[s] != expected.get(s, "empty")}
    assert len(seen) == 64
    assert wrong == {}


def test_real_mujoco_frame_offsets_stay_under_the_displacement_threshold():
    scene = _scene()
    geometry = geometry_from_scene(scene)
    homography = scene_homography(scene, geometry)
    observation = detect_board(_real_frame_rgb(), homography, geometry)
    for square in _expected_from_scene(scene):
        dx, dy = observation.offset_mm(square)
        assert (dx * dx + dy * dy) ** 0.5 < 5.0, square
    verdict = classify(chess.Board(FIXTURE_FEN), observation)
    assert verdict.kind == "no_change"


@pytest.mark.parametrize("shift_px", [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
def test_real_mujoco_frame_tolerates_one_pixel_of_calibration_error(shift_px):
    scene = _scene()
    geometry = geometry_from_scene(scene)
    moved = [
        [u + shift_px[0], v + shift_px[1]] for u, v in scene["overhead_homography"]["board_corners_px"]
    ]
    scene = {**scene, "overhead_homography": {**scene["overhead_homography"], "board_corners_px": moved}}
    seen = detect_board(_real_frame_rgb(), scene_homography(scene, geometry), geometry).occupancy_map()
    expected = _expected_from_scene(scene)
    assert {s for s in seen if seen[s] != expected.get(s, "empty")} == set()


def test_the_old_catalog_homography_does_not_fit_the_real_frame():
    """Regression: the pinhole guess from the catalog numbers is ~6 px off."""
    scene = _scene()
    geometry = geometry_from_scene(scene)
    camera = scene["camera_pose_world"]["xyz_m"]
    guess = nadir_homography(
        geometry, (camera[0] * 1000.0, camera[1] * 1000.0), camera[2] * 1000.0, (640, 360), 58.72
    )
    measured = scene_homography(scene, geometry)
    corners = np.asarray(geometry.corners_mm(), dtype=np.float64)
    gap = np.abs(guess.mm_to_pixel(corners) - measured.mm_to_pixel(corners)).max()
    assert 3.0 < gap < 20.0  # the right orientation, but not good enough to classify squares


def test_real_mujoco_start_frame_is_clear_and_tolerates_exposure_changes():
    from chess_arm.vision import board_ring_occlusion, board_view_clear

    scene = _scene()
    geometry = geometry_from_scene(scene)
    homography = scene_homography(scene, geometry)
    frame = _real_frame_rgb()
    assert board_view_clear(frame, homography, geometry)
    assert board_ring_occlusion(frame, homography, geometry) < 0.06
    expected = _expected_from_scene(scene)
    for gain in (0.85, 0.9, 1.1, 1.2, 1.3):
        varied = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        seen = detect_board(varied, homography, geometry).occupancy_map()
        assert {s: c for s, c in seen.items() if c != "empty"} == expected, gain


def test_arm_lying_across_the_board_is_flagged_as_a_blocked_view():
    """The all-zero SO-101 pose crosses the board; paint that band and expect a blocked view."""
    from chess_arm.vision import board_ring_occlusion, board_view_clear

    scene = _scene()
    geometry = geometry_from_scene(scene)
    homography = scene_homography(scene, geometry)
    frame = _real_frame_rgb().copy()
    height, width = frame.shape[:2]
    # Horizontal band through the middle rows of the board, like the zero-pose arm.
    centre = homography.mm_to_pixel(
        np.array([[geometry.origin_x_mm + geometry.width_mm / 2, geometry.near_edge_y_mm - geometry.height_mm / 2]])
    )[0]
    row = int(round(centre[1]))
    frame[row - 22 : row + 22, :] = (235, 235, 235)
    assert board_ring_occlusion(frame, homography, geometry) > 0.15
    assert not board_view_clear(frame, homography, geometry)


def test_annotate_observation_returns_an_rgb_overlay():
    from chess_arm.board import BoardGeometry
    from chess_arm.robot import MockRobotBackend
    from chess_arm.sabotage import color_map
    from chess_arm.vision import annotate_observation

    geometry = BoardGeometry()
    robot = MockRobotBackend(geometry, "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", image_size=(320, 240))
    expected = color_map(chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"))
    robot.nudge("e8", 0.0, -9.0)
    robot.steal("e2")
    frame = robot.capture_frame()
    observation = detect_board(frame, robot.camera.homography, geometry)
    image = annotate_observation(
        frame, robot.camera.homography, geometry, observation, "turn 1", ["verdict: stolen_piece"],
        expected=expected, alert="Stolen piece",
    )
    assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
    assert image.shape[1] == frame.shape[1] * 2
    assert image.shape[0] > frame.shape[0] * 2
    assert image.std() > 10
