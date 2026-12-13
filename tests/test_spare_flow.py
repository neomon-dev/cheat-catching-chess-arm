"""The spare pawn travels: tray slot -> board -> graveyard slot -> board. The tray books must follow it."""

import importlib
import sys
from pathlib import Path

import pytest

from chess_arm.board import BoardGeometry
from chess_arm.controller import build_offline_cell
from chess_arm.planner import TrayState

ROOT = Path(__file__).resolve().parents[1]


def _cell():
    return build_offline_cell("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", depth=2, seed=3)


def test_restock_points_the_spare_at_its_new_slot_and_reset_sends_it_home():
    trays = TrayState.build(BoardGeometry())
    spare = trays.stock("white", "p")
    home = spare.point
    assert trays.take_spare("white", "p") is spare and not spare.available
    slot = trays.take_graveyard()
    assert trays.restock_spare("white", slot) is spare
    assert spare.available and spare.point == slot and spare.home == home
    assert trays.restock_spare("white", slot) is None  # nothing deployed any more
    trays.reset()
    assert spare.point == home and spare.available and trays.graveyard_remaining == len(trays.graveyard)


def test_confiscated_spare_is_recovered_from_the_graveyard_slot_not_the_empty_spare_slot():
    cell = _cell()
    spare = cell.trays.find_spare("white", "p")
    home = spare.point
    # Human sneaks the spare onto d4; the arm confiscates it into a graveyard slot.
    assert cell.trays.take_spare("white", "p") is spare
    cell.robot.add_spare("d4")
    extra = cell.controller.settle_human_turn()
    assert extra.kind == "extra_piece" and extra.ok
    assert spare.available and spare.point != home
    assert not cell.robot.piece_at(home[0], home[1])  # the spare slot really is empty now
    # Now the e2 pawn is stolen: the recovery must pick the spare up from where it lies.
    cell.robot.steal("e2")
    stolen = cell.controller.settle_human_turn()
    assert stolen.kind == "stolen_piece" and stolen.ok, stolen.trace
    assert cell.robot.piece_on("e2") is not None and cell.robot.piece_on("e2").color == "white"
    assert not spare.available  # now deployed on e2


CAPTURE_FEN = "4k2r/4p3/8/8/8/8/4P3/4K2R w - - 0 1"


def test_illegal_capture_puts_the_mover_back_then_the_captured_piece_from_its_tray_slot():
    cell = build_offline_cell(CAPTURE_FEN, depth=2, seed=3)
    slot = cell.trays.free_spare_points()[0]
    cell.trays.set_aside("black", "p", slot)
    cell.robot.relocate("e2", "e7", set_aside=slot)
    result = cell.controller.settle_human_turn()
    assert result.kind == "illegal_move" and result.ok, result.trace
    assert result.alert_types == ["cheating_detected"]
    assert any("took the black pawn" in line for line in result.trace)
    assert any("bringing the captured piece (black pawn) back onto e7" in line for line in result.trace)
    assert cell.robot.piece_on("e2").color == "white"
    assert cell.robot.piece_on("e7").color == "black"
    assert not cell.robot.piece_at(slot[0], slot[1])  # the tray slot is empty again
    # The stocked black spare was not used.
    stocked = [s for s in cell.trays.spares if not s.set_aside and s.color == "black"]
    assert stocked and all(s.available for s in stocked)


def test_illegal_capture_falls_back_to_a_matching_spare_when_the_piece_left_the_table():
    cell = build_offline_cell(CAPTURE_FEN, depth=2, seed=3)
    cell.robot.relocate("e2", "e7")
    result = cell.controller.settle_human_turn()
    assert result.ok, result.trace
    assert any("bringing the spare (black pawn) back onto e7" in line for line in result.trace)
    assert cell.robot.piece_on("e7").color == "black"


def test_illegal_capture_of_a_piece_with_no_replacement_halts_without_a_false_failure():
    cell = build_offline_cell(CAPTURE_FEN, depth=2, seed=3)
    # The trays hold pawns only, so a taken rook that left the table can't be replaced.
    cell.robot.relocate("e2", "h8")
    result = cell.controller.settle_human_turn()
    assert result.kind == "illegal_move" and not result.ok
    assert "manipulation_failed" not in result.alert_types
    assert any("put the captured black rook back on h8 by hand" in line for line in result.trace)
    assert cell.robot.piece_on("e2").color == "white"  # the mover itself was still put back


def test_recovery_halts_instead_of_pantomiming_when_the_spare_slot_is_empty():
    cell = _cell()
    spare = cell.trays.find_spare("white", "p")
    # Books say the spare is in its slot, but the piece is gone (stale books).
    for piece in cell.robot.pieces:
        if piece.location == "spare":
            piece.location = "graveyard"
            piece.x_mm += 400.0
    cell.robot.steal("e2")
    result = cell.controller.settle_human_turn()
    assert not result.ok
    assert any("halting for human approval" in line for line in result.trace)
    assert len(cell.robot.trajectories) == 0  # no arm motion on thin air
    assert spare.available


def _live_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return importlib.import_module("run_live_mujoco")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


class _FakeAssist:
    def __init__(self, positions):
        self.positions = dict(positions)
        self.moves = []

    def on_board(self, x, y):
        return -79.2 <= x <= 120.8 and -323.1 <= y <= -103.1

    def nearest(self, x, y):
        for twin, (px, py) in self.positions.items():
            if (px - x) ** 2 + (py - y) ** 2 <= 14.0**2:
                return twin
        return None

    def move(self, twin, x, y, *a, **k):
        self.positions[twin] = (x, y)
        self.moves.append((twin, x, y))


def test_add_spare_flow_tracks_the_tray_books():
    pytest.importorskip("cv2")
    live = _live_module()
    geometry = BoardGeometry(origin_z_mm=4.0, grasp_z_mm=19.0, transit_z_mm=79.0)
    scene = {"spare_twin_ids": {"p": {"twin_id": "spare", "color": "white", "kind": "p", "x_mm": -300.0, "y_mm": -119.1}}}
    trays = TrayState.build(geometry)
    spare = trays.stock("white", "p")
    assist = _FakeAssist({"spare": (-300.0, -119.1)})

    live.add_spare_to_square(assist, trays, scene, geometry, "h6")
    assert assist.moves[-1][0] == "spare" and not spare.available
    with pytest.raises(ValueError, match=r"already on the board \(white on h6\)"):
        live.add_spare_to_square(assist, trays, scene, geometry, "c3")
    # The controller confiscates it into a graveyard slot and restocks it there.
    slot = trays.take_graveyard()
    assist.positions["spare"] = (slot[0], slot[1])
    assert trays.restock_spare("white", slot) is spare
    live.add_spare_to_square(assist, trays, scene, geometry, "c3")  # works again
    assert assist.moves[-1][0] == "spare"
    trays.reset()  # the interactive 'reset' command
    assert spare.available and spare.point == spare.home


def test_add_picks_the_spare_of_the_asked_colour_and_white_first_otherwise():
    pytest.importorskip("cv2")
    live = _live_module()
    geometry = BoardGeometry(origin_z_mm=4.0, grasp_z_mm=19.0, transit_z_mm=79.0)
    scene = {
        "spare_twin_ids": {
            "w": {"twin_id": "white_spare", "color": "white", "kind": "p", "x_mm": -300.0, "y_mm": -119.1},
            "b": {"twin_id": "black_spare", "color": "black", "kind": "p", "x_mm": -300.0, "y_mm": -93.1},
        }
    }
    trays = TrayState.build(geometry)
    white, black = trays.stock("white", "p"), trays.stock("black", "p")
    assist = _FakeAssist({"white_spare": (-300.0, -119.1), "black_spare": (-300.0, -93.1)})
    live.add_spare_to_square(assist, trays, scene, geometry, "d4", "black")
    assert assist.moves[-1][0] == "black_spare" and not black.available and white.available
    live.add_spare_to_square(assist, trays, scene, geometry, "c3")
    assert assist.moves[-1][0] == "white_spare" and not white.available
    with pytest.raises(ValueError, match="black on d4"):
        live.add_spare_to_square(assist, trays, scene, geometry, "f3", "black")
