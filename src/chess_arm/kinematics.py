"""SO-101 inverse kinematics and joint limits for the compact chess board.

:func:`solve_ik` delegates to :mod:`chess_arm.so101_kin`, the catalog
``so101_new_calib`` chain. Solutions are in canonical degrees ``"1"`` ..
``"5"`` (the gripper, ``"6"``, is filled in by the planner). A solution
that misses the target by more than 2 mm, or that cannot keep the tool
within 10° of straight down, is unreachable. The solver does not clamp;
:meth:`JointLimits.clamp` is only the last hardware guard.

The default limit window is the catalog URDF, with no extra margin, which
is what makes all 64 squares commandable. A follower calibration, when the
twin actually has one, replaces this window and keeps a 3° margin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from chess_arm.board import BoardGeometry
from chess_arm.so101_kin import (
    LIMITS_DEG,
    PARKED_DEG,
    JOINTS as _SDK_ARM_JOINTS,
    inverse as _catalog_inverse,
    tool_pose as _catalog_tool_pose,
    within_tolerance as _within_tolerance,
)

CANONICAL_JOINTS = ("1", "2", "3", "4", "5", "6")
SDK_JOINTS = ("_1", "_2", "_3", "_4", "_5", "_6")

# Servo order used by the SO-101: pan, lift, elbow, wrist flex, wrist roll, gripper.
JOINT_ROLES = {
    "1": "shoulder_pan",
    "2": "shoulder_lift",
    "3": "elbow_flex",
    "4": "wrist_flex",
    "5": "wrist_roll",
    "6": "gripper",
}

# Published e4 hover at 60 mm, degrees, from the MuJoCo calibration notes.
E4_HOVER_60_MM_DEG = {"1": -4.33, "2": -1.58, "3": 28.43, "4": 63.15, "5": 0.0}

# Arm clear of the overhead camera. Canonical degrees, catalog names in so101_kin.
PARKED_POSE_DEG = {name[1:]: angle for name, angle in PARKED_DEG.items()}


class UnreachableError(ValueError):
    """The table point is outside the two-link reach of the arm."""


class JointLimitError(ValueError):
    """An IK solution exists but sits outside the usable joint window."""


@dataclass(frozen=True)
class SO101Links:
    """Catalog lengths. The solver uses the full joint chain, not these alone."""

    l1_mm: float = 116.0
    l2_mm: float = 135.0
    tool_z_mm: float = 85.0
    shoulder_height_mm: float = 149.0
    pan_axis_x_mm: float = 20.7909
    pan_axis_y_mm: float = -23.0745


@dataclass(frozen=True)
class JointLimit:
    """Mechanical stop of one joint, in degrees, before the safety margin."""

    minimum_deg: float
    maximum_deg: float

    def __post_init__(self) -> None:
        if self.maximum_deg <= self.minimum_deg:
            raise ValueError("joint maximum must be greater than the minimum")


@dataclass(frozen=True)
class JointLimits:
    """Per-joint stops plus a margin that commands are not allowed to enter.

    The usable window is ``[minimum + margin, maximum - margin]``. Plans
    that land outside it are rejected. :meth:`clamp` is only the final
    guard at the moment of a command.
    """

    limits: dict[str, JointLimit]
    safety_margin_deg: float = 3.0

    def __post_init__(self) -> None:
        if self.safety_margin_deg < 0:
            raise ValueError("safety margin must be non-negative")

    def usable(self, name: str) -> tuple[float, float]:
        stop = self.limits[name]
        lower = stop.minimum_deg + self.safety_margin_deg
        upper = stop.maximum_deg - self.safety_margin_deg
        if lower >= upper:
            raise ValueError(f"safety margin consumes the range of joint {name}")
        return lower, upper

    def violations(self, joints_deg: dict[str, float]) -> dict[str, float]:
        """Joints whose commanded angle is outside the usable window."""
        bad: dict[str, float] = {}
        for name, angle in joints_deg.items():
            if name not in self.limits:
                continue
            lower, upper = self.usable(name)
            if angle < lower - 1e-3 or angle > upper + 1e-3:
                bad[name] = angle
        return bad

    def clamp(self, joints_deg: dict[str, float]) -> dict[str, float]:
        """Copy ``joints_deg`` with every limited joint pulled into the usable window."""
        clamped: dict[str, float] = {}
        for name, angle in joints_deg.items():
            if name not in self.limits:
                clamped[name] = angle
                continue
            lower, upper = self.usable(name)
            clamped[name] = min(upper, max(lower, angle))
        return clamped


def so101_catalog_limits(*, safety_margin_deg: float = 0.0) -> JointLimits:
    """URDF stops for ``_1`` .. ``_6``, keyed by the canonical servo id.

    The default margin is zero: the verified reach map sits on the wrist
    stop at a few far squares, and a margin would mark those squares
    unreachable. A loaded follower calibration uses a 3° margin instead.
    """
    return JointLimits(
        {
            name[1:]: JointLimit(*LIMITS_DEG[name])
            for name in SDK_JOINTS
        },
        safety_margin_deg=safety_margin_deg,
    )


def so101_simulation_limits() -> JointLimits:
    """Limits used until a follower calibration is loaded.

    A fresh MuJoCo twin returns an empty ``calibration.get(robot_type="follower")``.
    The catalog URDF stops are the fallback, and they are what the offline
    planner uses as well.
    """
    return so101_catalog_limits(safety_margin_deg=0.0)


def so101_tutorial_nominal_limits() -> JointLimits:
    """Narrower window than the catalog, kept so the reach map can be compared.

    Wrist flex here stops 2° inside ±95°, which drops the squares whose
    catalog solution sits on the real +95° stop.
    """
    return JointLimits(
        {
            "1": JointLimit(-110.0, 110.0),
            "2": JointLimit(-100.0, 100.0),
            "3": JointLimit(-96.6, 96.6),
            "4": JointLimit(-95.0, 95.0),
            "5": JointLimit(-160.0, 160.0),
            "6": JointLimit(-10.0, 100.0),
        },
        safety_margin_deg=2.0,
    )


_SOLVE_CACHE: dict[tuple[float, float, float, float], dict[str, float]] = {}


def solve_ik(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    *,
    links: SO101Links | None = None,
    wrist_roll_deg: float = 0.0,
) -> dict[str, float]:
    """Joint angles ``"1"`` .. ``"5"`` in degrees for a top-down grasp.

    ``links`` is accepted so older callers keep working; the chain in
    :mod:`chess_arm.so101_kin` is the model that was checked against the
    scene. Joint ``"6"`` is not part of the reach solution.
    """
    del links  # the catalog chain is fixed; see so101_kin.py
    key = (round(x_mm, 3), round(y_mm, 3), round(z_mm, 3), round(wrist_roll_deg, 3))
    cached = _SOLVE_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    joints_rad, error_m, tilt = _catalog_inverse(
        (x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0),
        wrist_roll=math.radians(wrist_roll_deg),
    )
    if not _within_tolerance(error_m, tilt):
        raise UnreachableError(
            f"({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm is unreachable: "
            f"catalog IK error {error_m * 1000:.1f} mm, tool tilt {tilt:.1f}°"
        )
    solved = {
        sdk_name[1:]: math.degrees(joints_rad[sdk_name]) for sdk_name in _SDK_ARM_JOINTS
    }
    _SOLVE_CACHE[key] = solved
    return dict(solved)


def solve_ik_near(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    seed_deg: dict[str, float],
    *,
    wrist_roll_deg: float = 0.0,
) -> dict[str, float]:
    """Like :func:`solve_ik`, but the solution nearest ``seed_deg`` (joints "1".."4").

    Seeding from the previous point of a path keeps the arm on one branch,
    so the joints change smoothly from sample to sample. Falls back to the
    full multi-seed solve when the single seed does not converge.
    """
    from chess_arm.so101_kin import inverse_from

    seed = tuple(math.radians(float(seed_deg.get(name, 0.0))) for name in ("1", "2", "3", "4"))
    joints_rad, error_m, tilt = inverse_from(
        (x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0),
        seed,  # type: ignore[arg-type]
        wrist_roll=math.radians(wrist_roll_deg),
    )
    if not _within_tolerance(error_m, tilt):
        return solve_ik(x_mm, y_mm, z_mm, wrist_roll_deg=wrist_roll_deg)
    return {sdk_name[1:]: math.degrees(joints_rad[sdk_name]) for sdk_name in _SDK_ARM_JOINTS}


def solve_ik_checked(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    limits: JointLimits,
    *,
    links: SO101Links | None = None,
    wrist_roll_deg: float = 0.0,
) -> dict[str, float]:
    """:func:`solve_ik` followed by a usable-window check. Does not clamp."""
    joints = solve_ik(x_mm, y_mm, z_mm, links=links, wrist_roll_deg=wrist_roll_deg)
    bad = limits.violations(joints)
    if bad:
        detail = ", ".join(f"{name}={angle:.1f}°" for name, angle in sorted(bad.items()))
        raise JointLimitError(f"IK solution outside joint limits: {detail}")
    return joints


def forward_grasp(
    joints_deg: dict[str, float],
    *,
    links: SO101Links | None = None,
) -> tuple[float, float, float]:
    """Grasp-centre ``(x, y, z)`` mm from the catalog chain."""
    del links
    q_rad = {
        f"_{name}": math.radians(float(joints_deg[name]))
        for name in "12345"
        if name in joints_deg
    }
    position, _axis = _catalog_tool_pose(q_rad)
    return (float(position[0]) * 1000.0, float(position[1]) * 1000.0, float(position[2]) * 1000.0)


def tool_tilt_deg(joints_deg: dict[str, float]) -> float:
    """How far the gripper axis is from straight down, in degrees."""
    q_rad = {f"_{name}": math.radians(float(joints_deg[name])) for name in "12345" if name in joints_deg}
    _position, axis = _catalog_tool_pose(q_rad)
    from chess_arm.so101_kin import tilt_deg

    return tilt_deg(axis)


def tool_heading_deg(joints_deg: dict[str, float]) -> float:
    """Backward-compatible name. This is :func:`tool_tilt_deg`, not ``q2+q3-q4``."""
    return tool_tilt_deg(joints_deg)


@dataclass(frozen=True)
class SquareReach:
    square: str
    grasp_ok: bool
    transit_ok: bool
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.grasp_ok and self.transit_ok


def _attempt(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    limits: JointLimits,
    geometry: BoardGeometry | None = None,
) -> str:
    """Empty string when the point is commandable, otherwise the reason.

    ``(x, y, z)`` is a world point; ``geometry`` carries the arm pose that
    maps it into the arm's base frame (identity when omitted).
    """
    try:
        target = (x_mm, y_mm, z_mm) if geometry is None else geometry.arm_ik_target_mm(x_mm, y_mm, z_mm)
        solve_ik_checked(*target, limits)
    except UnreachableError as exc:
        return str(exc)
    except JointLimitError as exc:
        return str(exc)
    return ""


def workspace_report(
    geometry: BoardGeometry,
    limits: JointLimits | None = None,
) -> list[SquareReach]:
    """Reachability of every square at the grasp height and the transit height."""
    window = limits or so101_simulation_limits()
    report: list[SquareReach] = []
    for square in geometry.squares():
        gx, gy, gz = geometry.grasp_mm(square)
        tx, ty, tz = geometry.transit_mm(square)
        grasp_reason = _attempt(gx, gy, gz, window, geometry)
        transit_reason = _attempt(tx, ty, tz, window, geometry)
        reason = ""
        if grasp_reason:
            reason = f"grasp: {grasp_reason}"
        elif transit_reason:
            reason = f"transit: {transit_reason}"
        report.append(
            SquareReach(
                square=square,
                grasp_ok=not grasp_reason,
                transit_ok=not transit_reason,
                reason=reason,
            )
        )
    return report


def format_reach_map(report: list[SquareReach]) -> str:
    """Eight-rank text map. ``O`` is commandable at grasp and transit, ``.`` is not."""
    flags = {item.square: item.ok for item in report}
    lines = ["   a b c d e f g h"]
    for rank in range(8, 0, -1):
        cells = " ".join("O" if flags[f"{file}{rank}"] else "." for file in "abcdefgh")
        lines.append(f"{rank}  {cells}")
    return "\n".join(lines)


def limits_from_calibration_dict(
    joint_calibration: dict[str, dict[str, float]],
    *,
    safety_margin_deg: float = 3.0,
) -> JointLimits:
    """Build limits from a calibration mapping whose ranges are in radians.

    Keys may be canonical ``"1"`` .. ``"6"``, SDK names ``"_1"`` .. ``"_6"``,
    or the URDF role names (``shoulder_pan``, ``elbow_flex``, ``gripper``, …).
    Joints that are absent keep the offline simulation window. The SO-101
    tutorial returns ``range_min`` / ``range_max`` in radians; values are
    converted with :func:`math.degrees`.
    """
    role_to_canonical = {role: name for name, role in JOINT_ROLES.items()}
    parsed: dict[str, JointLimit] = {}
    for raw_name, entry in joint_calibration.items():
        canonical = _canonical_joint_name(str(raw_name), role_to_canonical)
        if canonical is None or "range_min" not in entry or "range_max" not in entry:
            continue
        lower = math.degrees(float(entry["range_min"]))
        upper = math.degrees(float(entry["range_max"]))
        if upper < lower:
            lower, upper = upper, lower
        if math.isclose(lower, upper):
            continue
        parsed[canonical] = JointLimit(lower, upper)
    base = so101_simulation_limits().limits
    merged = dict(base)
    merged.update(parsed)
    return JointLimits(merged, safety_margin_deg=safety_margin_deg)


def _canonical_joint_name(name: str, roles: dict[str, str]) -> str | None:
    text = name.strip().lower()
    if text in CANONICAL_JOINTS:
        return text
    if text.startswith("_") and text[1:] in CANONICAL_JOINTS:
        return text[1:]
    return roles.get(text)
