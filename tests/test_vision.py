"""Homography round-trip and occupancy on rendered pixels."""

import numpy as np
import pytest

from chess_arm.board import BoardGeometry
from chess_arm.sabotage import classify
from chess_arm.vision import (
    PlanarHomography,
    Sprite,
    SyntheticOverheadCamera,
    detect_board,
    dlt_homography,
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
