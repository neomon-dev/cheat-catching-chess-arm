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

from chess_arm.board import BoardGeometry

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
    hfov_deg: float,
) -> PlanarHomography:
    """Homography for a camera on the board normal, looking straight down.

    Image +u follows world +x. Image +v points toward world -y, so rank 8
    (far from the arm) is toward the bottom of a 640×360 MuJoCo frame when
    the camera sits over the board centre. ``hfov_deg`` is the horizontal
    field of view. Square pixels are assumed.
    """
    width, height = image_size
    focal = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    camera_x, camera_y = camera_xy_mm

    def project(x_mm: float, y_mm: float) -> tuple[float, float]:
        u_px = width / 2.0 + focal * (x_mm - camera_x) / camera_height_mm
        v_px = height / 2.0 - focal * (y_mm - camera_y) / camera_height_mm
        return (u_px, v_px)

    corners = np.asarray(geometry.corners_mm(), dtype=np.float64)
    pixels = np.asarray([project(x_mm, y_mm) for x_mm, y_mm in corners], dtype=np.float64)
    return PlanarHomography.estimate(corners, pixels)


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
    foreground_distance: float = 46.0,
    min_fraction: float = 0.08,
    white_luma: float = 130.0,
) -> BoardObservation:
    """Occupancy and centroid offset of every square.

    Each square is sampled on a millimetre grid, projected into the image,
    and split by colour distance from the median pixel. The median stays
    on the wood when a piece covers well under half the square, which is
    why the pieces are drawn smaller than a square. White versus black is
    the mean luminance of those foreground pixels. The offset is the
    foreground centroid minus the square centre, in millimetres.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("detect_board expects an RGB image of shape (H, W, 3)")
    height, width = image.shape[:2]
    sightings: dict[str, SquareSighting] = {}
    for square in geometry.squares():
        samples_mm = _square_samples(geometry, square, inset_mm, samples)
        pixels = homography.mm_to_pixel(samples_mm)
        cols = np.rint(pixels[:, 0]).astype(np.int32)
        rows = np.rint(pixels[:, 1]).astype(np.int32)
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        if int(np.count_nonzero(inside)) < max(8, samples):
            centre = geometry.square_center_mm(square)
            sightings[square] = SquareSighting(square, "empty", (0.0, 0.0), (centre[0], centre[1]))
            continue
        colours = image[rows[inside], cols[inside]].astype(np.float32)
        kept = samples_mm[inside]
        median = np.median(colours, axis=0)
        distance = np.linalg.norm(colours - median, axis=1)
        foreground = distance >= foreground_distance
        fraction = float(np.count_nonzero(foreground)) / float(len(foreground))
        centre_x, centre_y, _centre_z = geometry.square_center_mm(square)
        if fraction < min_fraction:
            sightings[square] = SquareSighting(
                square, "empty", (0.0, 0.0), (centre_x, centre_y)
            )
            continue
        points = kept[foreground]
        centroid_x = float(np.mean(points[:, 0]))
        centroid_y = float(np.mean(points[:, 1]))
        luma = _luma(colours[foreground]).mean()
        occupancy = "white" if float(luma) >= white_luma else "black"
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
