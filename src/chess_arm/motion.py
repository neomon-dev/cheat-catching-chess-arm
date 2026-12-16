"""Smooth arm motion: straight gripper paths, rounded corners, one speed profile per move.

The old planner blended joint angles between eight keyframes per transfer
and eased every segment to a stop. Blending joints makes the gripper bow
upwards on a long move (it rose to about 90 mm crossing the board, which
looked like the arm rearing up), and easing every segment made one
transfer stop about nine times.

Here a transfer is planned in gripper space instead:

* the gripper moves in straight lines (down to the piece, up, level
  across the board at transit height, down to the drop);
* corners it only passes through are rounded, so it does not stop there;
* each stretch between two real stops (jaws closing, jaws opening) gets a
  single speed profile with smooth (cosine) acceleration and braking;
* the result is one joint sample per control tick at :attr:`MotionLimits.rate_hz`,
  solved by inverse kinematics seeded from the previous sample so the
  joints stay on one branch and change continuously.

The arm only comes to rest where it has to: with the jaws at the piece
before they close or open. The simulator applies set-points at about
19 Hz and shows exactly what it is sent (no servo smoothing), so the
smoothness of this sample stream is what the viewer shows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from chess_arm.kinematics import (
    CANONICAL_JOINTS,
    JointLimitError,
    JointLimits,
    UnreachableError,
    solve_ik_checked,
    solve_ik_near,
)


@dataclass(frozen=True)
class MotionLimits:
    """Speeds and timing of the smooth planner."""

    rate_hz: float = 35.0
    # Gripper speed along a path, and its acceleration (cosine ramps).
    speed_mm_s: float = 150.0
    accel_mm_s2: float = 340.0
    # Corners the gripper passes through are rounded with up to this radius.
    corner_mm: float = 14.0
    # Retime a stretch when any joint would move faster than this.
    max_joint_deg_s: float = 110.0
    # Jaws opening or closing, then a short pause with the arm still.
    gripper_s: float = 0.45
    dwell_s: float = 0.12
    # Solve IK at every n-th sample; joints in between are interpolated.
    ik_every: int = 2

    @property
    def dt(self) -> float:
        return 1.0 / self.rate_hz


DEFAULT_MOTION = MotionLimits()


def scurve_positions(length: float, speed: float, accel: float, dt: float) -> list[float]:
    """Arc positions, one per tick, from 0 to ``length`` with cosine-shaped speed ramps.

    Speed rises from rest as ``(1 - cos)/2``, cruises, and falls back to
    rest the same way, so velocity and acceleration are continuous (no
    jerk spikes). A stretch too short to reach ``speed`` peaks lower.
    The first entry is the first step after the start; the last is
    exactly ``length``.
    """
    if length <= 1e-9:
        return []
    ramp_t = speed * math.pi / (2.0 * accel)
    if length < speed * ramp_t:
        speed = math.sqrt(2.0 * accel * length / math.pi)
        ramp_t = speed * math.pi / (2.0 * accel)
    cruise_t = max(0.0, (length - speed * ramp_t) / speed)
    total = 2.0 * ramp_t + cruise_t
    count = max(2, math.ceil(total / dt))

    def ramp_distance(t: float) -> float:
        return speed * (t / 2.0 - ramp_t / (2.0 * math.pi) * math.sin(math.pi * t / ramp_t))

    out: list[float] = []
    for index in range(1, count + 1):
        t = total * index / count
        if t <= ramp_t:
            s = ramp_distance(t)
        elif t <= ramp_t + cruise_t:
            s = speed * ramp_t / 2.0 + speed * (t - ramp_t)
        else:
            s = length - ramp_distance(total - t)
        out.append(min(length, max(0.0, s)))
    out[-1] = length
    return out


def ease_positions(count: int) -> list[float]:
    """``count`` cosine-eased blends in (0, 1], ending at 1."""
    return [0.5 * (1.0 - math.cos(math.pi * index / count)) for index in range(1, count + 1)]


Point = tuple[float, float, float]


class RoundedPath:
    """A polyline through ``points`` with each inner corner replaced by a quadratic curve.

    ``position(s)`` gives the point at arc length ``s``; ``marks`` gives the
    arc length at which the path passes (closest to) each input point.
    """

    def __init__(self, points: list[Point], corner_mm: float, step_mm: float = 0.5) -> None:
        pts = [points[0]]
        for point in points[1:]:
            if _dist(point, pts[-1]) > 1e-6:
                pts.append(point)
        dense: list[Point] = [pts[0]]
        marks_at: list[int] = [0]
        for index in range(1, len(pts)):
            if index < len(pts) - 1:
                prev_len = _dist(pts[index - 1], pts[index])
                next_len = _dist(pts[index], pts[index + 1])
                radius = min(corner_mm, 0.45 * prev_len, 0.45 * next_len)
            else:
                radius = 0.0
            corner = pts[index]
            start = _toward(corner, pts[index - 1], radius) if radius > 0 else corner
            _append_line(dense, start, step_mm)
            if radius > 0:
                end = _toward(corner, pts[index + 1], radius)
                steps = max(4, int(math.ceil(2.0 * radius / step_mm)))
                for k in range(1, steps + 1):
                    u = k / steps
                    a = (1 - u) * (1 - u)
                    b = 2 * (1 - u) * u
                    c = u * u
                    dense.append(tuple(a * start[i] + b * corner[i] + c * end[i] for i in range(3)))  # type: ignore[arg-type]
                    if k == steps // 2:
                        marks_at.append(len(dense) - 1)
            else:
                marks_at.append(len(dense) - 1)
        self.points = dense
        self.cumulative = [0.0]
        for index in range(1, len(dense)):
            self.cumulative.append(self.cumulative[-1] + _dist(dense[index - 1], dense[index]))
        self.length = self.cumulative[-1]
        # One mark per distinct input point (duplicates collapse onto the same arc length).
        self.marks = [self.cumulative[i] for i in marks_at]
        self._kept = pts

    def position(self, s: float) -> Point:
        if s <= 0:
            return self.points[0]
        if s >= self.length:
            return self.points[-1]
        lo, hi = 0, len(self.cumulative) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.cumulative[mid] <= s:
                lo = mid
            else:
                hi = mid
        span = self.cumulative[hi] - self.cumulative[lo]
        u = 0.0 if span <= 0 else (s - self.cumulative[lo]) / span
        a, b = self.points[lo], self.points[hi]
        return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]))

    def mark_for(self, point: Point) -> float:
        """Arc length where the path passes the input point closest to ``point``."""
        best = min(range(len(self._kept)), key=lambda i: _dist(self._kept[i], point))
        return self.marks[best]


def _dist(a: Point, b: Point) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _toward(origin: Point, target: Point, distance: float) -> Point:
    length = _dist(origin, target)
    if length <= 1e-9:
        return origin
    u = distance / length
    return (origin[0] + u * (target[0] - origin[0]), origin[1] + u * (target[1] - origin[1]), origin[2] + u * (target[2] - origin[2]))


def _append_line(dense: list[Point], end: Point, step_mm: float) -> None:
    start = dense[-1]
    length = _dist(start, end)
    steps = max(1, int(math.ceil(length / step_mm)))
    for k in range(1, steps + 1):
        u = k / steps
        dense.append((start[0] + u * (end[0] - start[0]), start[1] + u * (end[1] - start[1]), start[2] + u * (end[2] - start[2])))


@dataclass
class Waypoint:
    """A world point the gripper goes through, with what happens there."""

    x_mm: float
    y_mm: float
    z_mm: float
    label: str
    event: str | None = None
    verify: bool = False


@dataclass
class Sample:
    """One control tick: arm joints (degrees, "1".."5"), gripper point and labels."""

    joints: dict[str, float]
    point: Point
    label: str
    event: str | None = None
    verify: bool = False


def _mark(sample: "Sample", waypoint: Waypoint) -> None:
    """Put a waypoint's label and event on a sample, never dropping an event already there.

    Two waypoints can land on one sample (a drop square that is also the
    next pick square); the one with an event wins.
    """
    if sample.event is not None and waypoint.event is None:
        sample.verify = sample.verify or waypoint.verify
        return
    sample.label = waypoint.label
    sample.event = waypoint.event
    sample.verify = sample.verify or waypoint.verify


class PathSolver:
    """Turns gripper paths into joint samples at the control rate."""

    def __init__(self, ik_target, limits: JointLimits, motion: MotionLimits = DEFAULT_MOTION) -> None:
        # ik_target(x, y, z) -> the (x, y, z) the base-frame IK solves for.
        self.ik_target = ik_target
        self.limits = limits
        self.motion = motion

    def solve(self, x: float, y: float, z: float, seed: dict[str, float] | None) -> dict[str, float]:
        tx, ty, tz = self.ik_target(x, y, z)
        if seed is None:
            return solve_ik_checked(tx, ty, tz, self.limits)
        joints = solve_ik_near(tx, ty, tz, seed)
        bad = self.limits.violations(joints)
        if bad:
            raise JointLimitError(f"IK solution outside joint limits at ({x:.1f}, {y:.1f}, {z:.1f}): {bad}")
        return joints

    def run(
        self,
        waypoints: list[Waypoint],
        seed: dict[str, float] | None,
        gripper_deg: float,
    ) -> list[Sample]:
        """Samples from the first waypoint (excluded) to the last, starting and ending at rest.

        Inner waypoints are passed through on a rounded corner; their label
        and event go on the sample nearest to where the path passes them.
        Falls back to a joint-space move (still one smooth speed profile)
        when a point on the straight path has no IK solution.
        """
        points = [(w.x_mm, w.y_mm, w.z_mm) for w in waypoints]
        path = RoundedPath(points, self.motion.corner_mm)
        if path.length <= 1e-6:
            return []
        speed = self.motion.speed_mm_s
        for _attempt in range(4):
            try:
                samples, peak = self._sample(path, waypoints, seed, gripper_deg, speed)
            except (UnreachableError, JointLimitError):
                return self._joint_space(waypoints, seed, gripper_deg)
            if peak <= self.motion.max_joint_deg_s * 1.02:
                return samples
            speed *= max(0.3, self.motion.max_joint_deg_s / peak)
        return samples

    def _sample(
        self,
        path: RoundedPath,
        waypoints: list[Waypoint],
        seed: dict[str, float] | None,
        gripper_deg: float,
        speed: float,
    ) -> tuple[list[Sample], float]:
        m = self.motion
        positions = scurve_positions(path.length, speed, m.accel_mm_s2, m.dt)
        # IK at every ik_every-th sample and at the last; joints in between
        # are interpolated, which is invisible at these spacings.
        nodes = sorted(set(list(range(m.ik_every - 1, len(positions), m.ik_every)) + [len(positions) - 1]))
        solved: dict[int, dict[str, float]] = {}
        current = seed
        for index in nodes:
            x, y, z = path.position(positions[index])
            current = self.solve(x, y, z, current)
            solved[index] = current
        start_joints = seed if seed is not None else solved[nodes[0]]
        samples: list[Sample] = []
        previous_index, previous_joints = -1, start_joints
        for index in nodes:
            target = solved[index]
            for k in range(previous_index + 1, index + 1):
                u = (k - previous_index) / (index - previous_index)
                joints = {
                    name: previous_joints[name] + u * (target[name] - previous_joints[name])
                    for name in target
                    if name in previous_joints
                }
                joints["6"] = gripper_deg
                samples.append(Sample(joints, path.position(positions[k]), ""))
            previous_index, previous_joints = index, target
        # Labels and events at the samples nearest each waypoint.
        last = len(samples) - 1
        for position, waypoint in enumerate(waypoints[1:], start=1):
            mark = path.mark_for((waypoint.x_mm, waypoint.y_mm, waypoint.z_mm))
            at = last if position == len(waypoints) - 1 else min(range(len(positions)), key=lambda i: abs(positions[i] - mark))
            _mark(samples[at], waypoint)
        for k, sample in enumerate(samples):
            if not sample.label:
                sample.label = f"{waypoints[-1].label} ({k + 1}/{len(samples)})"
        peak = 0.0
        joints_before = start_joints
        for sample in samples:
            step = max(abs(sample.joints[n] - joints_before[n]) for n in sample.joints if n in joints_before and n != "6")
            peak = max(peak, step / m.dt)
            joints_before = sample.joints
        return samples, peak

    def _joint_space(self, waypoints: list[Waypoint], seed: dict[str, float] | None, gripper_deg: float) -> list[Sample]:
        """Fallback: joint-space blends through the waypoints' IK, one smooth profile."""
        m = self.motion
        frames = []
        current = seed
        for waypoint in waypoints:
            current = self.solve(waypoint.x_mm, waypoint.y_mm, waypoint.z_mm, None)
            frames.append(current)
        start = seed if seed is not None else frames[0]
        chain = [start] + frames[1:]
        # Arc length in joint space, degrees.
        lengths = [0.0]
        for a, b in zip(chain, chain[1:]):
            lengths.append(lengths[-1] + max(abs(b[n] - a[n]) for n in b if n in a))
        total = lengths[-1]
        if total <= 1e-6:
            return []
        positions = scurve_positions(total, m.max_joint_deg_s * 0.6, m.max_joint_deg_s * 2.0, m.dt)
        samples: list[Sample] = []
        for s in positions:
            seg = max(0, min(len(chain) - 2, next((i for i in range(len(chain) - 1) if lengths[i + 1] >= s - 1e-9), len(chain) - 2)))
            span = lengths[seg + 1] - lengths[seg]
            u = 0.0 if span <= 0 else (s - lengths[seg]) / span
            a, b = chain[seg], chain[seg + 1]
            joints = {n: a[n] + u * (b[n] - a[n]) for n in b if n in a}
            joints["6"] = gripper_deg
            wa, wb = waypoints[seg], waypoints[seg + 1]
            point = (wa.x_mm + u * (wb.x_mm - wa.x_mm), wa.y_mm + u * (wb.y_mm - wa.y_mm), wa.z_mm + u * (wb.z_mm - wa.z_mm))
            samples.append(Sample(joints, point, ""))
        for position, waypoint in enumerate(waypoints[1:], start=1):
            at = len(samples) - 1 if position == len(waypoints) - 1 else min(
                range(len(positions)), key=lambda i: abs(positions[i] - lengths[position])
            )
            _mark(samples[at], waypoint)
        for k, sample in enumerate(samples):
            if not sample.label:
                sample.label = f"{waypoints[-1].label} ({k + 1}/{len(samples)})"
        return samples

    def gripper(
        self,
        joints: dict[str, float],
        point: Point,
        start_deg: float,
        end_deg: float,
        label: str,
        event: str | None,
    ) -> list[Sample]:
        """Jaws open or close with the arm still, then a short pause; the event is on the last sample."""
        m = self.motion
        count = max(2, math.ceil(m.gripper_s / m.dt))
        dwell = max(1, math.ceil(m.dwell_s / m.dt))
        samples = []
        for k, blend in enumerate(ease_positions(count), start=1):
            arm = {n: v for n, v in joints.items() if n != "6"}
            arm["6"] = start_deg + blend * (end_deg - start_deg)
            samples.append(Sample(arm, point, f"{label} ({k}/{count})"))
        for k in range(dwell):
            arm = {n: v for n, v in joints.items() if n != "6"}
            arm["6"] = end_deg
            samples.append(Sample(arm, point, f"{label} (hold)"))
        samples[-1].label = label
        samples[-1].event = event
        return samples


def joint_glide(start: dict[str, float], end: dict[str, float], max_joint_deg_s: float, accel_deg_s2: float, dt: float) -> list[dict[str, float]]:
    """Joint-space move from ``start`` (excluded) to ``end`` (included) with one smooth speed profile."""
    names = [n for n in end if n in start]
    span = max((abs(end[n] - start[n]) for n in names), default=0.0)
    if span < 0.25:
        return []
    out = []
    for s in scurve_positions(span, max_joint_deg_s, accel_deg_s2, dt):
        u = s / span
        out.append({n: (start[n] + u * (end[n] - start[n])) if n in start else end[n] for n in end})
    return out


__all__ = [
    "CANONICAL_JOINTS",
    "DEFAULT_MOTION",
    "MotionLimits",
    "PathSolver",
    "RoundedPath",
    "Sample",
    "Waypoint",
    "ease_positions",
    "joint_glide",
    "scurve_positions",
]
