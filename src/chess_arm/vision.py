"""Overhead homography, synthetic camera, and per-square occupancy.

Images in this module are RGB ``uint8`` arrays of shape ``(height, width, 3)``.
Cyberwave's ``capture_frame("numpy")`` is BGR; :meth:`CyberwaveRobotBackend.capture_frame`
converts before anything here sees the frame.

The mapping between the table plane and the image is a homography.
:meth:`PlanarHomography.estimate` uses ``cv2.findHomography`` when OpenCV is
importable and a direct linear transform otherwise. Point mapping uses
``cv2.perspectiveTransform`` on the OpenCV path.

The synthetic camera is a real renderer: each pixel is inverse-mapped onto
the table, painted as a square or a piece, then given a lighting gradient
and Gaussian noise. Detection samples that image. It does not read the
piece list back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from chess_arm.board import BoardGeometry, square_to_grid

try:
    import cv2
except ImportError:  # pragma: no cover - OpenCV is a project dependency
    cv2 = None  # type: ignore[assignment]


_TABLE_RGB = (68, 78, 70)
_LIGHT_SQUARE_RGB = (214, 186, 148)
_DARK_SQUARE_RGB = (118, 78, 52)
_WHITE_BODY_RGB = (250, 250, 248)
_WHITE_RIM_RGB = (70, 84, 150)
_BLACK_BODY_RGB = (12, 12, 14)
_BLACK_RIM_RGB = (214, 176, 64)


@dataclass(frozen=True)
class SquareSighting:
    square: str
    occupancy: str
    offset_mm: tuple[float, float]
    centroid_mm: tuple[float, float]


@dataclass(frozen=True)
class BoardObservation:
    """What one overhead frame says about each square."""

    squares: dict[str, SquareSighting]

    def occupancy_map(self) -> dict[str, str]:
        return {square: sighting.occupancy for square, sighting in self.squares.items()}

    def offset_mm(self, square: str) -> tuple[float, float]:
        return self.squares[square].offset_mm


@dataclass(frozen=True)
class PlanarHomography:
    """Plane (millimetres) ↔ image (pixels). ``matrix`` maps mm → pixels."""

    matrix: np.ndarray
    method: str = "numpy.dlt"
    _inverse: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("a homography is a 3×3 matrix")
        if abs(matrix[2, 2]) < 1e-12:
            raise ValueError("homography is degenerate")
        matrix = matrix / matrix[2, 2]
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "_inverse", np.linalg.inv(matrix))

    @classmethod
    def estimate(cls, src_mm: np.ndarray, dst_px: np.ndarray) -> "PlanarHomography":
        """Fit mm → pixel from N≥4 correspondences.

        OpenCV's ``findHomography`` is used when it is installed. The NumPy
        direct linear transform is the fallback and is also what the tests
        compare against.
        """
        src = np.asarray(src_mm, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(dst_px, dtype=np.float64).reshape(-1, 2)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("homography needs at least four paired points")
        if cv2 is not None:
            fitted, _mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
            if fitted is None:
                raise RuntimeError("cv2.findHomography failed")
            return cls(np.asarray(fitted, dtype=np.float64), method="cv2.findHomography")
        return cls(dlt_homography(src, dst), method="numpy.dlt")

    def mm_to_pixel(self, points_mm: np.ndarray) -> np.ndarray:
        return _transform(self.matrix, points_mm)

    def pixel_to_mm(self, points_px: np.ndarray) -> np.ndarray:
        return _transform(self._inverse, points_px)


def dlt_homography(src_mm: np.ndarray, dst_px: np.ndarray) -> np.ndarray:
    """Direct linear transform. ``src`` is mm, ``dst`` is pixels. Returns 3×3."""
    src = np.asarray(src_mm, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_px, dtype=np.float64).reshape(-1, 2)
    rows: list[list[float]] = []
    for (x_mm, y_mm), (u_px, v_px) in zip(src, dst):
        rows.append([-x_mm, -y_mm, -1.0, 0.0, 0.0, 0.0, u_px * x_mm, u_px * y_mm, u_px])
        rows.append([0.0, 0.0, 0.0, -x_mm, -y_mm, -1.0, v_px * x_mm, v_px * y_mm, v_px])
    _u, _s, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    homography = vt[-1].reshape(3, 3)
    return homography / homography[2, 2]


def _transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3×3 homography. Uses ``cv2.perspectiveTransform`` when available."""
    incoming = np.asarray(points, dtype=np.float64)
    single = incoming.ndim == 1
    pairs = incoming.reshape(1, 2) if single else incoming.reshape(-1, 2)
    if cv2 is not None:
        shaped = pairs.astype(np.float32).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(shaped, matrix.astype(np.float32))
        result = np.asarray(mapped, dtype=np.float64).reshape(-1, 2)
    else:
        result = _transform_numpy(matrix, pairs)
    return result[0] if single else result


def _transform_numpy(matrix: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([pairs, np.ones((len(pairs), 1))], axis=1)
    mapped = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    return mapped[:, :2] / mapped[:, 2:3]


def nadir_homography(
    geometry: BoardGeometry,
    camera_xy_mm: tuple[float, float],
    camera_height_mm: float,
    image_size: tuple[int, int],
    vfov_deg: float,
) -> PlanarHomography:
    """Ideal-pinhole homography for the MuJoCo overhead camera.

    This is only a first guess. The real Cyberwave ``standard-cam`` does not
    match its catalog numbers (its principal point sits ~12 px below the
    frame centre and its scale is ~8 % larger), so the live demo uses
    :func:`calibrated_homography` with corners measured from a real frame.

    The camera looks straight down and its image is rotated against the
    board: image ``+u`` follows world ``-y`` (ranks increase to the right,
    rank 1 on the left) and image ``-v`` follows world ``+x`` (files increase
    upward, file ``h`` at the top). ``vfov_deg`` is the *vertical* field of
    view, which is what matches the measured scale of the 640×360 frame.
    Square pixels are assumed.
    """
    width, height = image_size
    focal = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    camera_x, camera_y = camera_xy_mm

    def project(x_mm: float, y_mm: float) -> tuple[float, float]:
        u_px = width / 2.0 - focal * (y_mm - camera_y) / camera_height_mm
        v_px = height / 2.0 - focal * (x_mm - camera_x) / camera_height_mm
        return (u_px, v_px)

    corners = np.asarray(geometry.corners_mm(), dtype=np.float64)
    pixels = np.asarray([project(x_mm, y_mm) for x_mm, y_mm in corners], dtype=np.float64)
    return PlanarHomography.estimate(corners, pixels)


def calibrated_homography(
    geometry: BoardGeometry,
    corners_px: Sequence[Sequence[float]],
) -> PlanarHomography:
    """Homography from the four measured pixel corners of the 8×8 playing area.

    ``corners_px`` follows :meth:`BoardGeometry.corners_mm`, which is the
    outer corner of ``a1``, ``h1``, ``h8`` and ``a8`` in that order, each as
    ``(u, v)`` in image pixels.
    """
    pixels = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
    if pixels.shape != (4, 2):
        raise ValueError("calibrated_homography needs four (u, v) corners: a1, h1, h8, a8")
    corners = np.asarray(geometry.corners_mm(), dtype=np.float64)
    return PlanarHomography.estimate(corners, pixels)


def scene_homography(scene: dict, geometry: BoardGeometry) -> PlanarHomography:
    """The overhead homography for a ``scene_config.json`` dictionary.

    Uses the measured ``overhead_homography.board_corners_px`` when the
    scene has them and otherwise falls back to the ideal pinhole guess.
    """
    calibration = scene.get("overhead_homography")
    if calibration:
        return calibrated_homography(geometry, calibration["board_corners_px"])
    camera = scene["camera_pose_world"]["xyz_m"]
    resolution = scene["camera_resolution"]
    return nadir_homography(
        geometry,
        (camera[0] * 1000.0, camera[1] * 1000.0),
        camera[2] * 1000.0,
        (int(resolution["sim_latest_frame_px"][0]), int(resolution["sim_latest_frame_px"][1])),
        float(resolution["hfov_deg"]),
    )


def default_pixel_corners(width: int, height: int) -> np.ndarray:
    """Image corners of a mildly perspective overhead view: a1, h1, h8, a8.

    The quadrilateral is a trapezoid, so the mapping is a real homography
    and not a pure scale. Corners stay inside the frame with a margin.
    """
    return np.array(
        [
            [width * 0.16, height * 0.84],
            [width * 0.80, height * 0.78],
            [width * 0.88, height * 0.16],
            [width * 0.12, height * 0.22],
        ],
        dtype=np.float64,
    )


@dataclass
class Sprite:
    """A piece to draw. Only ``x_mm``, ``y_mm``, and ``color`` are read."""

    x_mm: float
    y_mm: float
    color: str


class SyntheticOverheadCamera:
    """Top-down renderer for the compact board.

    ``render`` paints from the homography. It does not stamp squares by
    index, so a wrong homography shows up as a wrong detection.
    """

    def __init__(
        self,
        geometry: BoardGeometry,
        *,
        image_size: tuple[int, int] = (640, 640),
        noise_sigma: float = 2.0,
        lighting: float = 0.18,
        seed: int = 0,
        piece_radius_mm: float = 5.0,
        pixel_corners: np.ndarray | None = None,
    ) -> None:
        self.geometry = geometry
        self.image_size = image_size
        self.noise_sigma = noise_sigma
        self.lighting = lighting
        self.piece_radius_mm = piece_radius_mm
        self._rng = np.random.default_rng(seed)
        height, width = image_size[1], image_size[0]
        corners = (
            default_pixel_corners(width, height)
            if pixel_corners is None
            else np.asarray(pixel_corners, dtype=np.float64)
        )
        self.homography = PlanarHomography.estimate(
            np.asarray(geometry.corners_mm(), dtype=np.float64),
            corners,
        )

    def render(self, pieces: Sequence[Sprite]) -> np.ndarray:
        width, height = self.image_size
        row, col = np.mgrid[0:height, 0:width]
        pixels = np.stack([col, row], axis=-1).reshape(-1, 2).astype(np.float64)
        millimetres = self.homography.pixel_to_mm(pixels).reshape(height, width, 2)
        x_mm = millimetres[:, :, 0]
        y_mm = millimetres[:, :, 1]
        finite = np.isfinite(x_mm) & np.isfinite(y_mm)
        image = np.empty((height, width, 3), dtype=np.float32)
        image[:] = _TABLE_RGB
        geometry = self.geometry
        inside = (
            finite
            & (x_mm >= geometry.origin_x_mm)
            & (x_mm < geometry.origin_x_mm + geometry.width_mm)
            & (y_mm >= geometry.origin_y_mm)
            & (y_mm < geometry.origin_y_mm + geometry.height_mm)
        )
        files = np.zeros(x_mm.shape, dtype=np.int32)
        ranks = np.zeros(y_mm.shape, dtype=np.int32)
        files[inside] = np.floor(
            (x_mm[inside] - geometry.origin_x_mm) / geometry.pitch_mm
        ).astype(np.int32)
        # Rank 0 is the near edge. World y decreases as the rank increases.
        ranks[inside] = np.floor(
            (geometry.near_edge_y_mm - y_mm[inside]) / geometry.pitch_mm
        ).astype(np.int32)
        # a1 is a dark square: file + rank even.
        light = inside & (((files + ranks) % 2) == 1)
        dark = inside & ~light
        image[light] = _LIGHT_SQUARE_RGB
        image[dark] = _DARK_SQUARE_RGB
        for piece in pieces:
            distance = np.hypot(x_mm - piece.x_mm, y_mm - piece.y_mm)
            rim = finite & (distance <= self.piece_radius_mm)
            body = finite & (distance <= self.piece_radius_mm - 1.4)
            rim_rgb, body_rgb = _piece_rgb(piece.color)
            image[rim] = rim_rgb
            image[body] = body_rgb
        if self.lighting:
            gradient = np.linspace(-0.5, 0.5, width, dtype=np.float32)
            gain = (1.0 + self.lighting * gradient).astype(np.float32)
            image *= gain[None, :, None]
        if self.noise_sigma > 0:
            noise = self._rng.normal(0.0, self.noise_sigma, image.shape).astype(np.float32)
            image += noise
        np.clip(image, 0, 255, out=image)
        return image.astype(np.uint8)


def detect_board(
    image: np.ndarray,
    homography: PlanarHomography,
    geometry: BoardGeometry,
    *,
    inset_mm: float = 2.5,
    samples: int = 17,
    foreground_distance: float = 55.0,
    min_fraction: float = 0.08,
    white_luma: float = 115.0,
    core_radius_mm: float = 2.5,
    background_radius: int = 3,
) -> BoardObservation:
    """Occupancy and centroid offset of every square.

    Each square is sampled on a millimetre grid and projected into the image.
    Pixels are split into board and foreground by colour distance from the
    *background colour of that square*: the median of the quiet (low spread)
    squares of the same checker parity within ``background_radius`` squares.
    That is what makes it work when a piece covers most of a square, as the
    real 21 mm bases do on 25 mm squares, where the square's own median pixel
    is the piece. It does not assume which parity is light, so a board built
    with a1 light or dark both work. White versus black is the mean
    luminance of the foreground pixels. The offset is the foreground centroid
    minus the square centre, in millimetres.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("detect_board expects an RGB image of shape (H, W, 3)")
    height, width = image.shape[:2]
    names = geometry.squares()
    seen: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    medians: dict[str, np.ndarray] = {}
    spreads: dict[str, float] = {}
    for square in names:
        samples_mm = _square_samples(geometry, square, inset_mm, samples)
        pixels = homography.mm_to_pixel(samples_mm)
        cols = np.rint(pixels[:, 0]).astype(np.int32)
        rows = np.rint(pixels[:, 1]).astype(np.int32)
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        if int(np.count_nonzero(inside)) < max(8, samples):
            continue
        colours = image[rows[inside], cols[inside]].astype(np.float32)
        median = np.median(colours, axis=0)
        seen[square] = (colours, samples_mm[inside])
        medians[square] = median
        spreads[square] = float(np.percentile(np.linalg.norm(colours - median, axis=1), 90))

    def parity(square: str) -> int:
        file, rank = square_to_grid(square)
        return (file + rank) % 2

    def background(square: str) -> np.ndarray:
        file, rank = square_to_grid(square)
        for radius in (background_radius, 8):
            near = [
                other
                for other in medians
                if parity(other) == parity(square)
                and max(abs(square_to_grid(other)[0] - file), abs(square_to_grid(other)[1] - rank))
                <= radius
            ]
            if near:
                break
        else:  # pragma: no cover - a square always has itself
            return medians[square]
        near.sort(key=lambda other: spreads[other])
        quiet = near[: max(1, (len(near) + 1) // 2)]
        return np.median(np.stack([medians[other] for other in quiet]), axis=0)

    sightings: dict[str, SquareSighting] = {}
    for square in names:
        centre_x, centre_y, _centre_z = geometry.square_center_mm(square)
        empty = SquareSighting(square, "empty", (0.0, 0.0), (centre_x, centre_y))
        if square not in seen:
            sightings[square] = empty
            continue
        colours, kept = seen[square]
        distance = np.linalg.norm(colours - background(square), axis=1)
        foreground = distance >= foreground_distance
        fraction = float(np.count_nonzero(foreground)) / float(len(foreground))
        if fraction < min_fraction:
            sightings[square] = empty
            continue
        points = kept[foreground]
        centroid_x = float(np.mean(points[:, 0]))
        centroid_y = float(np.mean(points[:, 1]))
        # Colour from the piece's core: samples within ``core_radius_mm`` of
        # the foreground centroid. The mean over all foreground pixels
        # includes the piece's grey side wall and cast shadow, which pulled
        # the shaded white rook on h1 under the threshold when the frame was
        # darkened. The core stays ivory for white pieces and dark for black.
        fg_luma = _luma(colours[foreground])
        near_core = np.hypot(points[:, 0] - centroid_x, points[:, 1] - centroid_y) <= core_radius_mm
        luma = float(np.median(fg_luma[near_core])) if np.any(near_core) else float(fg_luma.mean())
        occupancy = "white" if luma >= white_luma else "black"
        sightings[square] = SquareSighting(
            square=square,
            occupancy=occupancy,
            offset_mm=(centroid_x - centre_x, centroid_y - centre_y),
            centroid_mm=(centroid_x, centroid_y),
        )
    return BoardObservation(sightings)


def _square_samples(
    geometry: BoardGeometry,
    square: str,
    inset_mm: float,
    samples: int,
) -> np.ndarray:
    centre_x, centre_y, _z = geometry.square_center_mm(square)
    half = geometry.pitch_mm / 2.0 - inset_mm
    xs = np.linspace(centre_x - half, centre_x + half, samples)
    ys = np.linspace(centre_y - half, centre_y + half, samples)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _piece_rgb(color: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if color == "white":
        return _WHITE_RIM_RGB, _WHITE_BODY_RGB
    if color == "black":
        return _BLACK_RIM_RGB, _BLACK_BODY_RGB
    raise ValueError(f"piece color must be 'white' or 'black', got {color!r}")


def board_ring_occlusion(
    image: np.ndarray,
    homography: PlanarHomography,
    geometry: BoardGeometry,
    *,
    ring_offset_mm: float = 5.0,
    samples_per_side: int = 64,
    deviation: float = 60.0,
) -> float:
    """Fraction of the board frame ring that does not look like the frame.

    The ring runs ``ring_offset_mm`` outside the 8×8 playing area, on the
    walnut frame. Nothing belongs there, so anything that differs strongly
    from the ring's median colour is the arm (or a hand) between the camera
    and the board. The all-zero SO-101 pose lies right across the board and
    crosses the ring twice, which reads as roughly a quarter of the ring.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("board_ring_occlusion expects an RGB image of shape (H, W, 3)")
    height, width = image.shape[:2]
    left = geometry.origin_x_mm - ring_offset_mm
    right = geometry.origin_x_mm + geometry.width_mm + ring_offset_mm
    near = geometry.near_edge_y_mm + ring_offset_mm
    far = geometry.origin_y_mm - ring_offset_mm
    t = np.linspace(0.0, 1.0, samples_per_side, endpoint=False)
    xs = np.concatenate([left + (right - left) * t, np.full_like(t, right), right - (right - left) * t, np.full_like(t, left)])
    ys = np.concatenate([np.full_like(t, near), near + (far - near) * t, np.full_like(t, far), far - (far - near) * t])
    pixels = homography.mm_to_pixel(np.stack([xs, ys], axis=1))
    cols = np.rint(pixels[:, 0]).astype(np.int32)
    rows = np.rint(pixels[:, 1]).astype(np.int32)
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    if not np.any(inside):
        return 1.0
    colours = image[rows[inside], cols[inside]].astype(np.float32)
    median = np.median(colours, axis=0)
    off = np.linalg.norm(colours - median, axis=1) > deviation
    missing = float(np.count_nonzero(~inside)) / float(len(inside))
    return float(np.count_nonzero(off)) / float(len(inside)) + missing


def board_view_clear(
    image: np.ndarray,
    homography: PlanarHomography,
    geometry: BoardGeometry,
    *,
    max_occluded: float = 0.10,
) -> bool:
    """True when nothing stands between the overhead camera and the board."""
    return board_ring_occlusion(image, homography, geometry) <= max_occluded
