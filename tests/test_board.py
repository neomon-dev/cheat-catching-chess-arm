"""Board geometry: algebraic squares, grid indices, and table millimetres."""

import json
from pathlib import Path

import pytest

from chess_arm.board import BoardGeometry, geometry_from_scene, grid_to_square, iter_squares, square_to_grid

ROOT = Path(__file__).resolve().parents[1]


def test_default_board_is_200_mm_with_25_mm_squares():
    geometry = BoardGeometry()
    assert geometry.pitch_mm == 25
    assert geometry.size_mm == (200, 200)
    assert geometry.near_edge_mm == 80
    assert len(iter_squares()) == 64
    assert iter_squares()[0] == "a1"
    assert iter_squares()[-1] == "h8"


def test_algebraic_grid_roundtrip_is_case_insensitive():
    assert square_to_grid("a1") == (0, 0)
    assert square_to_grid("H8") == (7, 7)
    assert grid_to_square(4, 3) == "e4"
    for square in iter_squares():
        assert grid_to_square(*square_to_grid(square)) == square


@pytest.mark.parametrize("bad", ["", "a", "i1", "a9", "a0", "e4e5", "z5"])
def test_invalid_squares_raise(bad):
    with pytest.raises(ValueError):
        square_to_grid(bad)


def test_square_centers_roundtrip_through_millimetres():
    geometry = BoardGeometry()
    # Rank 1 is nearest the arm; h8 is the far corner along -y.
    assert geometry.square_center_mm("a1") == pytest.approx((-66.7, -115.6, 0.0))
    assert geometry.square_center_mm("h8") == pytest.approx((108.3, -290.6, 0.0))
    assert geometry.square_center_mm("h8")[1] < geometry.square_center_mm("a1")[1]
    assert geometry.square_center_mm("h1")[0] > geometry.square_center_mm("a1")[0]
    assert geometry.grasp_mm("e4")[2] == geometry.grasp_z_mm
    assert geometry.transit_mm("e4")[2] == geometry.transit_z_mm
    for square in geometry.squares():
        x_mm, y_mm, z_mm = geometry.square_center_mm(square)
        assert z_mm == geometry.origin_z_mm
        assert geometry.mm_to_square(x_mm, y_mm) == square
        file, rank = square_to_grid(square)
        assert geometry.grid_to_mm(file, rank)[:2] == pytest.approx((x_mm, y_mm))


def test_points_outside_the_board_have_no_square():
    geometry = BoardGeometry()
    left = geometry.origin_x_mm
    near = geometry.near_edge_y_mm
    assert geometry.mm_to_square(left - 0.1, near - 1) is None
    assert geometry.mm_to_square(left + geometry.width_mm, near - 1) is None
    assert geometry.mm_to_square(left + 0.1, near - 0.1) == "a1"


def test_pan_axis_and_pitch_are_configurable():
    geometry = BoardGeometry(pitch_mm=20, pan_axis_x_mm=0, pan_axis_y_mm=0, near_edge_mm=40, origin_z_mm=5)
    assert geometry.size_mm == (160, 160)
    assert geometry.square_center_mm("a1")[2] == 5
    assert geometry.mm_to_square(*geometry.square_center_mm("d5")[:2]) == "d5"


def test_trays_sit_outside_the_board():
    geometry = BoardGeometry()
    for side in ("north", "south"):
        points = geometry.tray_candidates(side)
        assert len(points) == 12
        for x_mm, y_mm, z_mm in points:
            assert geometry.mm_to_square(x_mm, y_mm) is None
            assert z_mm == geometry.grasp_z_mm
    north_x = [point[0] for point in geometry.tray_candidates("north")]
    south_x = [point[0] for point in geometry.tray_candidates("south")]
    assert min(north_x) > geometry.origin_x_mm + geometry.width_mm
    assert max(south_x) < geometry.origin_x_mm


def test_scene_config_matches_the_default_board_and_has_no_secrets():
    path = ROOT / "config" / "scene_config.json"
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    assert "api_key" not in lowered
    assert "bearer " not in lowered
    cfg = json.loads(text)
    geometry = geometry_from_scene(cfg)
    assert geometry.size_mm == (200.0, 200.0)
    assert geometry.square_center_mm("a1")[:2] == pytest.approx(
        [value * 1000.0 for value in cfg["board"]["a1_center_m"]], abs=0.05
    )
    assert geometry.square_center_mm("h8")[:2] == pytest.approx(
        [value * 1000.0 for value in cfg["board"]["h8_center_m"]], abs=0.05
    )
    assert cfg["environment_id"] == "45151208-ac94-48c0-82a9-cb38895186ed"
    assert cfg["arm_twin_id"]
    assert cfg["camera_twin_id"]
    assert cfg["calibration"]["follower"] == {}


def test_scene_board_top_lifts_grasp_and_transit():
    import json
    from pathlib import Path

    from chess_arm.board import geometry_from_scene, piece_base_z_m
    from chess_arm.kinematics import format_reach_map, so101_simulation_limits, workspace_report

    scene = json.loads((Path(__file__).resolve().parents[1] / "config" / "scene_config.json").read_text())
    geometry = geometry_from_scene(scene)
    top_mm = float(scene["board"]["top_surface_z_m"]) * 1000.0
    assert top_mm == pytest.approx(4.0)
    assert geometry.origin_z_mm == pytest.approx(top_mm)
    assert geometry.grasp_z_mm == pytest.approx(15.0 + top_mm)
    # Travel clears the tallest piece (king, 42 mm on a 4 mm board) by well over
    # a fingertip's depth; 55 mm above the board swept the king's head.
    assert geometry.transit_z_mm == pytest.approx(75.0 + top_mm)
    assert piece_base_z_m(scene) == pytest.approx(0.0043)
    # Grasp sits inside the 18 mm grip band (5-20 mm above the piece base).
    grip_low = piece_base_z_m(scene) * 1000.0 + 5.0
    grip_high = piece_base_z_m(scene) * 1000.0 + 20.0
    assert grip_low <= geometry.grasp_z_mm <= grip_high
    report = workspace_report(geometry, so101_simulation_limits())
    reachable = sum(1 for item in report if item.ok)
    assert reachable == 64, format_reach_map(report)
