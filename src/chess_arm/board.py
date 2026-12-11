"""Compact 8×8 board geometry in the SO-101 base frame.

Squares run ``a1`` .. ``h8``. The default matches the MuJoCo scene:

* 200×200 mm board, 25 mm squares
* rank 1 is nearest the arm; ranks increase along world ``-y``
* files ``a`` → ``h`` increase along world ``+x``
* the near edge is 80 mm in front of the pan axis at
  ``(20.8, -23.1)`` mm

Square centres are the same numbers as ``scene_config.json``
(``a1`` at ``(-66.7, -115.6)`` mm, ``h8`` at ``(108.3, -290.6)`` mm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FILES = "abcdefgh"
RANKS = "12345678"


def square_to_grid(square: str) -> tuple[int, int]:
    """Return ``(file, rank)`` indices, each in ``0 .. 7``, for ``a1`` .. ``h8``."""
    text = square.strip().lower()
    if len(text) != 2 or text[0] not in FILES or text[1] not in RANKS:
        raise ValueError(f"not an algebraic square: {square!r}")
    return FILES.index(text[0]), RANKS.index(text[1])


def grid_to_square(file: int, rank: int) -> str:
    """Return the algebraic name of a zero-based ``(file, rank)`` pair."""
    if not (0 <= file < 8 and 0 <= rank < 8):
        raise ValueError(f"grid index out of range: {(file, rank)}")
    return f"{FILES[file]}{RANKS[rank]}"


def iter_squares() -> list[str]:
    """All 64 squares, rank by rank from ``a1`` through ``h8``."""
    return [grid_to_square(file, rank) for rank in range(8) for file in range(8)]


@dataclass(frozen=True)
class BoardGeometry:
    """Physical 8×8 board plus the grasp and transit heights the arm uses.

    ``pan_axis_*`` is the shoulder-pan axis in the arm base frame, in
    millimetres. ``near_edge_mm`` is the gap from that axis to the rank-1
    edge. The default pitch of 25 mm makes a 200×200 mm board. Grasp and
    transit heights sit in the 12–60 mm band where the catalog IK keeps
    every square inside the URDF stops.
    """

    pitch_mm: float = 25.0
    pan_axis_x_mm: float = 20.8
    pan_axis_y_mm: float = -23.1
    near_edge_mm: float = 80.0
    origin_z_mm: float = 0.0
    grasp_z_mm: float = 15.0
    transit_z_mm: float = 55.0

    def __post_init__(self) -> None:
        if self.pitch_mm <= 0:
            raise ValueError("pitch_mm must be positive")
        if self.near_edge_mm < 0:
            raise ValueError("near_edge_mm must be non-negative")
        if self.transit_z_mm < self.grasp_z_mm:
            raise ValueError("transit height must be at or above the grasp height")

    @property
    def origin_x_mm(self) -> float:
        """Left (a-file) edge of the board."""
        return self.pan_axis_x_mm - 4.0 * self.pitch_mm

    @property
    def origin_y_mm(self) -> float:
        """Far (rank-8) edge. Ranks increase toward ``-y``, so this is the minimum y."""
        return self.pan_axis_y_mm - self.near_edge_mm - self.height_mm

    @property
    def near_edge_y_mm(self) -> float:
        """Rank-1 edge, the side closest to the arm."""
        return self.pan_axis_y_mm - self.near_edge_mm

    @property
    def width_mm(self) -> float:
        return self.pitch_mm * 8

    @property
    def height_mm(self) -> float:
        return self.pitch_mm * 8

    @property
    def size_mm(self) -> tuple[float, float]:
        """``(width, height)`` of the board. Default ``(240, 240)``."""
        return (self.width_mm, self.height_mm)

    def squares(self) -> list[str]:
        return iter_squares()

    def grid_to_mm(
        self,
        file: int,
        rank: int,
        z_mm: float | None = None,
    ) -> tuple[float, float, float]:
        """Centre of a square, as ``(x_mm, y_mm, z_mm)`` in the base frame."""
        if not (0 <= file < 8 and 0 <= rank < 8):
            raise ValueError(f"grid index out of range: {(file, rank)}")
        # Files a→h run +x, centred on the pan axis. Ranks run -y, rank 1 nearest.
        x = self.pan_axis_x_mm + (file - 3.5) * self.pitch_mm
        y = self.pan_axis_y_mm - (self.near_edge_mm + (rank + 0.5) * self.pitch_mm)
        z = self.origin_z_mm if z_mm is None else z_mm
        return (x, y, z)

    def square_to_mm(
        self,
        square: str,
        z_mm: float | None = None,
    ) -> tuple[float, float, float]:
        file, rank = square_to_grid(square)
        return self.grid_to_mm(file, rank, z_mm)

    def square_center_mm(self, square: str) -> tuple[float, float, float]:
        """Square centre on the table surface (``origin_z_mm``)."""
        return self.square_to_mm(square, self.origin_z_mm)

    def grasp_mm(self, square: str) -> tuple[float, float, float]:
        return self.square_to_mm(square, self.grasp_z_mm)

    def transit_mm(self, square: str) -> tuple[float, float, float]:
        return self.square_to_mm(square, self.transit_z_mm)

    def mm_to_grid(self, x_mm: float, y_mm: float) -> tuple[int, int] | None:
        """Square under a table point, or ``None`` when it is off the board.

        The far edges (``origin + 8 * pitch``) are outside the board, so a
        point exactly on the h-file / 8th-rank boundary does not belong to
        a square.
        """
        file = math.floor((x_mm - self.origin_x_mm) / self.pitch_mm + 1e-9)
        rank = math.floor((self.near_edge_y_mm - y_mm) / self.pitch_mm + 1e-9)
        if 0 <= file < 8 and 0 <= rank < 8:
            return file, rank
        return None

    def mm_to_square(self, x_mm: float, y_mm: float) -> str | None:
        grid = self.mm_to_grid(x_mm, y_mm)
        if grid is None:
            return None
        return grid_to_square(*grid)

    def corners_mm(self) -> list[tuple[float, float]]:
        """Outer corners in order: a1 (near-left), h1, h8, a8."""
        left = self.origin_x_mm
        right = left + self.width_mm
        near = self.near_edge_y_mm
        far = self.origin_y_mm
        return [(left, near), (right, near), (right, far), (left, far)]

    def tray_candidates(self, side: str) -> list[tuple[float, float, float]]:
        """Candidate slot centres for a side tray, at grasp height.

        ``north`` is past the h-file (``+x``), the capture graveyard.
        ``south`` is past the a-file (``-x``), the spare tray.
        Both sit beside the board rather than beyond rank 8, where the
        arm is reaching away from its pan axis. Slots clear a 9 mm piece
        (the scene cylinders are 18 mm across). Kinematics drops any slot
        the catalog IK cannot hold.
        """
        if side not in ("north", "south"):
            raise ValueError("side must be 'north' or 'south'")
        # 33 mm from the playing edge: the walnut rim runs to 117.2 mm from
        # the board centre (17.2 mm past the squares) and the felt starts
        # just beyond it, so the first slot's 21 mm base sits on the felt.
        gap_mm = 33.0
        col_pitch = 24.0
        row_pitch = 28.0
        if side == "north":
            x_edge = self.origin_x_mm + self.width_mm + gap_mm
            direction = 1.0
        else:
            x_edge = self.origin_x_mm - gap_mm
            direction = -1.0
        points: list[tuple[float, float, float]] = []
        for col in range(2):
            x = x_edge + direction * col * col_pitch
            for row in range(6):
                y = self.near_edge_y_mm - 16.0 - row * row_pitch
                points.append((x, y, self.grasp_z_mm))
        return points


DEFAULT_GRASP_ABOVE_SURFACE_MM = 15.0
DEFAULT_TRANSIT_ABOVE_SURFACE_MM = 75.0


def piece_base_z_m(scene: dict) -> float:
    """World z (metres) at which a piece base rests in the scene."""
    board = scene.get("board", {})
    if "piece_base_z_m" in board:
        return float(board["piece_base_z_m"])
    if "piece_base_z_m" in scene.get("piece_spec", {}):
        return float(scene["piece_spec"]["piece_base_z_m"])
    return float(board.get("top_surface_z_m", 0.0))


def geometry_from_scene(scene: dict) -> BoardGeometry:
    """Build the board described by a ``scene_config.json`` document."""
    board = scene["board"]
    pan_x, pan_y = board["pan_axis_xy_m"]
    # The refined scene has a 4 mm board slab. Grasp/transit heights are
    # measured above the table (z=0), so lift them by the board top so the
    # gripper meets the piece at the same point on its grip band. Transit is
    # 75 mm above the board: the king is 42 mm tall and the fingertips reach
    # below the tool point, so the old 55 mm swept the tall pieces' heads.
    # Every one of the 64 squares and the tray slots stays inside the URDF
    # stops at this height (tests/test_kinematics.py checks it).
    surface_z_mm = float(board.get("top_surface_z_m", 0.0)) * 1000.0
    return BoardGeometry(
        pitch_mm=float(board["square_pitch_mm"]),
        pan_axis_x_mm=float(pan_x) * 1000.0,
        pan_axis_y_mm=float(pan_y) * 1000.0,
        near_edge_mm=float(board["near_edge_from_pan_axis_mm"]),
        origin_z_mm=surface_z_mm,
        grasp_z_mm=DEFAULT_GRASP_ABOVE_SURFACE_MM + surface_z_mm,
        transit_z_mm=DEFAULT_TRANSIT_ABOVE_SURFACE_MM + surface_z_mm,
    )
