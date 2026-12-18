"""Rotation and angle helpers.

Conventions used throughout :mod:`simweave.flight`:

* World frame: right-handed, **Z up** (x east/forward, y north/left, z up).
* Body frame: x forward, y left, z up.
* Euler angles are ZYX (yaw about world z, then pitch about y, then roll about
  x), so ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` maps body vectors to world.
  Positive roll banks to the right (right side down); positive pitch is nose
  down; positive yaw is counter-clockwise seen from above.
"""

from __future__ import annotations

import math

import numpy as np


def wrap_angle(angle):
    """Wrap an angle (or array of angles) in radians to ``[-pi, pi)``."""
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Body-to-world rotation matrix for ZYX Euler angles (radians)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def euler_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """``(roll, pitch, yaw)`` from a body-to-world rotation matrix.

    Pitch is returned in ``[-pi/2, pi/2]``. At the gimbal-lock singularity
    (pitch = +/-90 degrees) yaw is set to zero and roll absorbs the rotation.
    """
    sp = -float(R[2, 0])
    pitch = math.asin(max(-1.0, min(1.0, sp)))
    if abs(sp) > 1.0 - 1e-12:
        return math.atan2(-R[1, 2], R[1, 1]), pitch, 0.0
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Unit quaternion ``[w, x, y, z]`` for ZYX Euler angles."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def quaternion_to_euler(q) -> tuple[float, float, float]:
    """ZYX Euler angles ``(roll, pitch, yaw)`` from a quaternion ``[w, x, y, z]``."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=float) / np.linalg.norm(q))
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return euler_from_rotation(R)


# ----------------------------------------------------------------------
# Quaternion algebra. Quaternions are ``[w, x, y, z]`` (scalar first) and
# map body vectors to world vectors, matching :func:`rotation_matrix`.
# ----------------------------------------------------------------------
def quat_multiply(a, b) -> np.ndarray:
    """Hamilton product ``a (x) b``; the rotation ``b`` is applied first."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conjugate(q) -> np.ndarray:
    """Conjugate (the inverse rotation for a unit quaternion)."""
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_normalize(q) -> np.ndarray:
    """``q`` scaled to unit length."""
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n == 0.0:
        raise ValueError("Cannot normalise a zero quaternion.")
    return q / n


def quat_to_rotation(q) -> np.ndarray:
    """Body-to-world rotation matrix of a quaternion.

    ``q`` need not be exactly unit length (an integrator stage may leave it
    slightly off); it is normalised implicitly.
    """
    w, x, y, z = np.asarray(q, dtype=float).tolist()
    s = 2.0 / (w * w + x * x + y * y + z * z)
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ]
    )


def rotation_to_quat(R) -> np.ndarray:
    """Unit quaternion (``w >= 0``) of a rotation matrix (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = quat_normalize(q)
    return -q if q[0] < 0.0 else q


def quat_rotate(q, v) -> np.ndarray:
    """Rotate body vector ``v`` into the world frame."""
    return quat_to_rotation(q) @ np.asarray(v, dtype=float)


def quat_from_rotvec(rotvec) -> np.ndarray:
    """Unit quaternion for a rotation vector (axis times angle, radians)."""
    rv = np.asarray(rotvec, dtype=float)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return quat_normalize([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]])
    axis = rv / angle
    half = 0.5 * angle
    return np.concatenate(([math.cos(half)], math.sin(half) * axis))


def quat_to_rotvec(q) -> np.ndarray:
    """Rotation vector of a quaternion (the shortest rotation, angle <= pi)."""
    q = quat_normalize(q)
    if q[0] < 0.0:
        q = -q
    vec = q[1:]
    s = float(np.linalg.norm(vec))
    if s < 1e-12:
        return 2.0 * vec
    return vec * (2.0 * math.atan2(s, q[0]) / s)


def quaternions_to_euler(Q) -> np.ndarray:
    """ZYX Euler angles ``(roll, pitch, yaw)`` for an ``(N, 4)`` array of
    quaternions, as an ``(N, 3)`` array. Vectorised form of
    :func:`quaternion_to_euler`."""
    Q = np.asarray(Q, dtype=float).reshape(-1, 4)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    w, x, y, z = Q.T
    sp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sp)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    gimbal = np.abs(sp) > 1.0 - 1e-12
    if gimbal.any():  # same convention as euler_from_rotation: yaw -> 0
        roll = np.where(gimbal, np.arctan2(-2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + z * z)), roll)
        yaw = np.where(gimbal, 0.0, yaw)
    return np.column_stack([roll, pitch, yaw])
