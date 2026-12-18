"""A quaternion 6-DOF rigid body that vehicles are built on.

State (13 elements, then whatever the subclass appends)::

    x y z   vx vy vz   qw qx qy qz   p q r   [actuator states ...]

Position and velocity are in the world frame (Z up), the attitude is a unit
quaternion ``[w, x, y, z]`` that maps body vectors to world vectors, and
``p q r`` are the body rates in the body frame. Euler angles are not state;
:meth:`RigidBody6DOF.euler` derives them.

Equations::

    p_dot = v
    v_dot = R @ F_body / m + g_vec
    q_dot = 0.5 * q (x) [0, omega]
    I omega_dot = M_body - omega x (I omega)

``F_body`` and ``M_body`` are summed over the vehicle's :class:`ForceModel`
objects (gravity is added once, here). A force model must be a pure function
of its arguments: ``derivatives`` runs several times per RK4 step, so a model
that carried mutable state would advance it several times per step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from simweave.continuous.solver import DynamicSystem
from simweave.flight.frames import (
    euler_to_quaternion,
    quat_from_rotvec,
    quat_multiply,
    quat_to_rotation,
    quat_to_rotvec,
    quaternion_to_euler,
)

BASE_LABELS = (
    "x", "y", "z", "vx", "vy", "vz",
    "qw", "qx", "qy", "qz", "p", "q", "r",
)
N_BASE = len(BASE_LABELS)

#: Slices into the state vector.
POS = slice(0, 3)
VEL = slice(3, 6)
QUAT = slice(6, 10)
RATES = slice(10, 13)


@dataclass
class Environment:
    """What the vehicle flies in: gravity (m/s^2) and an optional wind model
    ``wind(t, position) -> ndarray(3)`` (world frame, m/s)."""

    wind: object | None = None
    gravity: float = 9.81

    def wind_at(self, t: float, position) -> np.ndarray:
        if self.wind is None:
            return np.zeros(3)
        return np.asarray(self.wind(t, position), dtype=float)


@runtime_checkable
class ForceModel(Protocol):
    """A source of force and moment on the body.

    ``force_moment`` returns the force (N) and the body-frame moment (N m)
    about the centre of mass, gravity excluded. The force is in the body frame
    unless the model sets the class attribute ``force_frame = "world"``
    (drag is naturally a world-frame force, and this saves a rotation). It must
    be a pure function of its arguments.
    """

    def force_moment(
        self, t: float, state: np.ndarray, inputs, env: Environment
    ) -> tuple[np.ndarray, np.ndarray]: ...


class RigidBody6DOF(DynamicSystem):
    """Rigid body with a quaternion attitude and pluggable force models.

    Parameters
    ----------
    mass:
        kg.
    inertia:
        A diagonal triple ``(Ixx, Iyy, Izz)`` or a full symmetric 3x3 tensor,
        kg m^2, about the centre of mass in body axes.
    force_models:
        Objects with a ``force_moment`` method (see :class:`ForceModel`).
    environment:
        :class:`Environment`; defaults to still air, ``g = 9.81``.
    position, velocity, quaternion, omega:
        Initial pose and motion (world-frame position and velocity, body-rate
        omega). ``quaternion`` may instead be given as ``euler=(roll, pitch,
        yaw)``.
    extra_state:
        Initial values of any actuator states a subclass appends; the
        subclass supplies their derivatives through :meth:`extra_derivatives`.
    """

    STATE_UNITS: dict[str, type] = {}

    def __init__(
        self,
        mass: float,
        inertia,
        force_models=(),
        environment: Environment | None = None,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        quaternion=None,
        euler=None,
        omega=(0.0, 0.0, 0.0),
        extra_state=(),
    ) -> None:
        if quaternion is not None and euler is not None:
            raise ValueError("Give quaternion or euler, not both.")
        self.mass = float(mass)
        self.inertia = inertia
        self.force_models = list(force_models)
        self.environment = environment if environment is not None else Environment()
        if quaternion is None:
            quaternion = euler_to_quaternion(*euler) if euler is not None else (1.0, 0.0, 0.0, 0.0)
        q = np.asarray(quaternion, dtype=float)
        if q.shape != (4,) or np.linalg.norm(q) == 0.0:
            raise ValueError("quaternion must have four components and be non-zero.")
        q = q / np.linalg.norm(q)
        if q[0] < 0.0:
            q = -q
        parts = []
        for name, v, n in (("position", position, 3), ("velocity", velocity, 3), ("omega", omega, 3)):
            arr = np.asarray(v, dtype=float)
            if arr.shape != (n,):
                raise ValueError(f"{name} must have {n} components.")
            parts.append(arr)
        self._x0 = np.concatenate(
            [parts[0], parts[1], q, parts[2], np.asarray(extra_state, dtype=float).ravel()]
        )

    # ------------------------------------------------------------------
    # mass properties
    # ------------------------------------------------------------------
    @property
    def mass(self) -> float:
        return self._mass

    @mass.setter
    def mass(self, value: float) -> None:
        value = float(value)
        if value <= 0.0:
            raise ValueError("mass must be positive.")
        self._mass = value

    @property
    def inertia(self) -> np.ndarray:
        """The 3x3 inertia tensor (a copy; assign to change it)."""
        return self._I.copy()

    @inertia.setter
    def inertia(self, value) -> None:
        arr = np.asarray(value, dtype=float)
        if arr.shape == (3,):
            arr = np.diag(arr)
        if arr.shape != (3, 3):
            raise ValueError("inertia must be three moments or a 3x3 tensor.")
        if not np.allclose(arr, arr.T):
            raise ValueError("inertia tensor must be symmetric.")
        if np.any(np.linalg.eigvalsh(arr) <= 0.0):
            raise ValueError("inertia tensor must be positive definite.")
        self._I = arr
        self._Iinv = np.linalg.inv(arr)

    @property
    def gravity(self) -> float:
        return self.environment.gravity

    @gravity.setter
    def gravity(self, value: float) -> None:
        self.environment.gravity = float(value)

    @property
    def wind(self):
        return self.environment.wind

    @wind.setter
    def wind(self, value) -> None:
        self.environment.wind = value

    # ------------------------------------------------------------------
    # DynamicSystem interface
    # ------------------------------------------------------------------
    def initial_state(self) -> np.ndarray:
        return self._x0.copy()

    def state_labels(self) -> tuple[str, ...]:
        extra = self._x0.size - N_BASE
        return BASE_LABELS + tuple(f"s{i}" for i in range(extra))

    def validate_state(self, state: np.ndarray) -> None:
        super().validate_state(state)
        if state.size != self._x0.size:
            raise ValueError(f"State must have {self._x0.size} elements.")

    def extra_derivatives(self, t: float, state: np.ndarray, inputs) -> np.ndarray:
        """Derivatives of the states a subclass appended (default: none)."""
        return np.empty(0)

    def derivatives(self, t: float, state: np.ndarray, inputs=None) -> np.ndarray:
        env = self.environment
        qw, qx, qy, qz = state[QUAT].tolist()
        p, q, r = state[RATES].tolist()

        force = np.zeros(3)  # body frame
        force_w = np.zeros(3)  # world frame
        moment = np.zeros(3)
        for model in self.force_models:
            f, m = model.force_moment(t, state, inputs, env)
            if getattr(model, "force_frame", "body") == "world":
                force_w += f
            else:
                force += f
            moment += m

        R = quat_to_rotation((qw, qx, qy, qz))
        acc = (R @ force + force_w) / self._mass
        acc[2] -= env.gravity

        # gyroscopic term omega x (I omega), written out: np.cross is slow
        # for a single pair of 3-vectors and this runs four times per RK4 step
        hx, hy, hz = (self._I @ state[RATES]).tolist()
        gyro = np.array([q * hz - r * hy, r * hx - p * hz, p * hy - q * hx])
        omega_dot = self._Iinv @ (moment - gyro)

        q_dot = 0.5 * np.array(
            [
                -qx * p - qy * q - qz * r,
                qw * p + qy * r - qz * q,
                qw * q - qx * r + qz * p,
                qw * r + qx * q - qy * p,
            ]
        )
        extra = self.extra_derivatives(t, state, inputs)
        return np.concatenate([state[VEL], acc, q_dot, omega_dot, extra])

    def post_step(self, state: np.ndarray) -> np.ndarray:
        """Renormalise the quaternion (with ``w >= 0``), then apply
        :meth:`ground_contact`."""
        s = state.copy()
        q = s[QUAT]
        q /= math.sqrt(float(q @ q))
        if q[0] < 0.0:
            s[QUAT] = -q
        return self.ground_contact(s)

    def ground_contact(self, state: np.ndarray) -> np.ndarray:
        """Hook for a subclass's ground model (default: none)."""
        return state

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def euler(state: np.ndarray) -> tuple[float, float, float]:
        """``(roll, pitch, yaw)`` in radians from a state vector."""
        return quaternion_to_euler(state[QUAT])

    @staticmethod
    def rotation(state: np.ndarray) -> np.ndarray:
        """Body-to-world rotation matrix from a state vector."""
        return quat_to_rotation(state[QUAT])

    # ------------------------------------------------------------------
    # manifold hooks (used by linearize() and trim())
    # ------------------------------------------------------------------
    def retract(self, state: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Apply a minimal-coordinate perturbation ``dx`` (one element fewer
        than the state): the quaternion moves by a small body-frame rotation
        vector, everything else adds."""
        dx = np.asarray(dx, dtype=float)
        if dx.size != state.size - 1:
            raise ValueError(f"dx must have {state.size - 1} elements.")
        out = np.empty_like(state)
        out[0:6] = state[0:6] + dx[0:6]
        out[QUAT] = quat_multiply(state[QUAT], quat_from_rotvec(dx[6:9]))
        out[10:] = state[10:] + dx[9:]
        return out

    def local(self, state: np.ndarray, other: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`retract`: the ``dx`` taking ``state`` to ``other``."""
        conj = state[QUAT] * np.array([1.0, -1.0, -1.0, -1.0])
        dq = quat_multiply(conj, other[QUAT])
        out = np.empty(state.size - 1)
        out[0:6] = other[0:6] - state[0:6]
        out[6:9] = quat_to_rotvec(dq)
        out[9:] = other[10:] - state[10:]
        return out

    def tangent(self, ref: np.ndarray, state: np.ndarray, xdot: np.ndarray) -> np.ndarray:
        """Rate of change of :meth:`local` ``(ref, .)`` at ``state`` along the
        ambient derivative ``xdot``, in minimal coordinates.

        Position, velocity, body rates and actuator states pass through. The
        attitude coordinate is the rotation vector ``delta`` of ``state``
        relative to ``ref`` (``q = q_ref (x) exp(delta)``), whose rate is
        ``Jr^-1(delta) @ omega`` with ``omega`` the body rate carried by
        ``xdot``. At ``state == ref`` that is just ``omega``.
        """
        q = state[QUAT]
        n2 = float(q @ q)
        conj = q * np.array([1.0, -1.0, -1.0, -1.0])
        omega = 2.0 * quat_multiply(conj, xdot[QUAT])[1:] / n2
        delta = self.local(ref, state)[6:9]
        theta = float(np.linalg.norm(delta))
        if theta < 1e-6:
            c = 1.0 / 12.0
        else:
            c = 1.0 / theta**2 - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))
        cross = np.cross(delta, omega)
        delta_dot = omega + 0.5 * cross + c * np.cross(delta, cross)
        out = np.empty(state.size - 1)
        out[0:6] = xdot[0:6]
        out[6:9] = delta_dot
        out[9:] = xdot[10:]
        return out

    def minimal_labels(self) -> tuple[str, ...]:
        """Names of the minimal coordinates (the attitude is a rotation vector)."""
        labels = self.state_labels()
        return labels[:6] + ("rot_x", "rot_y", "rot_z") + labels[10:]

    @property
    def trim_mask(self) -> np.ndarray:
        """Minimal-coordinate derivatives that :func:`~simweave.continuous.trim`
        drives to zero by default: everything except the position rates (a
        vehicle at trim is still moving through space)."""
        return np.arange(3, self._x0.size - 1)
