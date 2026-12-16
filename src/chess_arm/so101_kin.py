"""Catalog SO-101 kinematics (so101_new_calib).

This is the chain used to verify the MuJoCo chess scene: the public
SO-101 URDF joint origins, with the same tool point and the same
least-squares objective as the checked ``so101_kin.py`` calibration
script. At the published e4 hover (60 mm) the solver returns

``_1 = -4.33°, _2 = -1.58°, _3 = 28.43°, _4 = 63.15°, _5 = 0``.

The pan axis in the arm base frame is ``(0.0207909, -0.0230745)`` m and
the shoulder-lift joint sits at 149.1 mm above the table, which is the
``shoulder_lift_height_mm: 149`` figure in the scene config. Link lengths
along the chain are 116 mm and 135 mm.

Joint angles below are radians in, radians out, keyed by the catalog
names ``_1`` .. ``_5``. ``_6`` is the gripper and is not part of the reach.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

# Child-frame origins of _1 .. _5, xyz metres and URDF fixed-axis rpy.
_CHAIN_XYZ = (
    (0.0207909, -0.0230745, 0.0948817),
    (-0.0303992, -0.0182778, -0.0542),
    (-0.11257, -0.028, 0.0),
    (-0.1349, 0.0052, 0.0),
    (0.0, -0.0611, 0.0181),
)
_CHAIN_RPY = (
    (-3.14159, 0.0, 1.5708),
    (1.5707927, -1.5707927, 3.1415927),
    (0.0, 0.0, 1.5708),
    (0.0, 0.0, -1.5708),
    (1.5708, 0.0, 3.14159),
)
# Grasp centre between the finger pads, in the gripper frame.
TOOL_LOCAL_M = np.array([-0.010, 0.0, -0.085])
JOINTS = ("_1", "_2", "_3", "_4", "_5")
# Catalog / URDF stops, degrees. Elbow is asymmetric: -100 to +90.
LIMITS_DEG = {
    "_1": (-110.0, 110.0),
    "_2": (-100.0, 100.0),
    "_3": (-100.0, 90.0),
    "_4": (-95.0, 95.0),
    "_5": (-160.0, 160.0),
    "_6": (-10.0, 100.0),
}
# Straight down under the camera at the all-zero pose. Park off to +x,
# beside the base and clear of the board, before an overhead frame.
PARKED_DEG = {
    "_1": -90.0,
    "_2": -30.0,
    "_3": 60.0,
    "_4": 40.0,
    "_5": 0.0,
    "_6": 40.0,
}
_POSITION_WEIGHT = 10.0
_AXIS_WEIGHT = 0.3
_SEEDS = (
    (0.0, 0.0, 0.0, 0.0),
    (0.0, -0.8, 0.8, 0.8),
    (0.0, 0.5, -0.5, 1.0),
    (0.3, -0.3, 1.2, 0.5),
    (-0.3, 0.8, 0.3, -0.5),
)
_MAX_POSITION_ERROR_M = 0.002
_MAX_TILT_DEG = 10.0


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_XYZ = tuple(np.array(xyz, dtype=float) for xyz in _CHAIN_XYZ)
_R0 = tuple(_rpy_matrix(*rpy) for rpy in _CHAIN_RPY)
_LO = np.radians([LIMITS_DEG[name][0] for name in JOINTS[:4]])
_HI = np.radians([LIMITS_DEG[name][1] for name in JOINTS[:4]])


def tool_pose(q_rad: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Grasp position (m) and the tool axis (unit, gripper frame -Z) in the base frame."""
    transform = np.eye(4)
    for index, name in enumerate(JOINTS):
        local = np.eye(4)
        local[:3, :3] = _R0[index] @ _rz(float(q_rad.get(name, 0.0)))
        local[:3, 3] = _XYZ[index]
        transform = transform @ local
    position = transform[:3, :3] @ TOOL_LOCAL_M + transform[:3, 3]
    axis = transform[:3, :3] @ np.array([0.0, 0.0, -1.0])
    return position, axis


def tilt_deg(axis: np.ndarray) -> float:
    """Angle between the tool axis and straight down. 0 means the pads face the table."""
    return float(math.degrees(math.acos(float(np.clip(-axis[2], -1.0, 1.0)))))


def inverse(
    target_m: np.ndarray,
    *,
    wrist_roll: float = 0.0,
) -> tuple[dict[str, float], float, float]:
    """Top-down IK.

    Returns ``(q_rad for _1.._5, position error metres, tilt degrees)``.
    The residual is the calibration script's: position in metres scaled by
    10, and the tool-axis error scaled by 0.3. Five seeds, box-constrained
    to the catalog stops. The caller rejects a solution whose position
    error or tilt is past the verified tolerance.
    """
    target = np.asarray(target_m, dtype=float)
    down = np.array([0.0, 0.0, -1.0])

    def residual(values: np.ndarray) -> np.ndarray:
        joints = dict(zip(JOINTS[:4], values))
        joints["_5"] = wrist_roll
        position, axis = tool_pose(joints)
        return np.concatenate([(position - target) * _POSITION_WEIGHT, (axis - down) * _AXIS_WEIGHT])

    best = None
    for seed in _SEEDS:
        fitted = least_squares(
            residual,
            np.clip(seed, _LO, _HI),
            bounds=(_LO, _HI),
        )
        if best is None or fitted.cost < best.cost:
            best = fitted
    if best is None:
        raise RuntimeError("IK produced no solution")
    joints = dict(zip(JOINTS[:4], best.x))
    joints["_5"] = wrist_roll
    position, axis = tool_pose(joints)
    return joints, float(np.linalg.norm(position - target)), tilt_deg(axis)


def inverse_from(
    target_m: np.ndarray,
    seed_rad: tuple[float, float, float, float],
    *,
    wrist_roll: float = 0.0,
) -> tuple[dict[str, float], float, float]:
    """Top-down IK from one seed: the nearest solution to a known pose.

    Used along a path, seeded with the previous sample, so consecutive
    samples stay on the same branch and the joints move continuously.
    Same objective and return value as :func:`inverse`.
    """
    target = np.asarray(target_m, dtype=float)
    down = np.array([0.0, 0.0, -1.0])

    def residual(values: np.ndarray) -> np.ndarray:
        joints = dict(zip(JOINTS[:4], values))
        joints["_5"] = wrist_roll
        position, axis = tool_pose(joints)
        return np.concatenate([(position - target) * _POSITION_WEIGHT, (axis - down) * _AXIS_WEIGHT])

    fitted = least_squares(residual, np.clip(np.asarray(seed_rad, dtype=float), _LO, _HI), bounds=(_LO, _HI))
    joints = dict(zip(JOINTS[:4], fitted.x))
    joints["_5"] = wrist_roll
    position, axis = tool_pose(joints)
    return joints, float(np.linalg.norm(position - target)), tilt_deg(axis)


def within_tolerance(error_m: float, tilt: float) -> bool:
    return error_m <= _MAX_POSITION_ERROR_M and tilt <= _MAX_TILT_DEG
