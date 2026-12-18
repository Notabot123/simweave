"""Force models for :class:`~simweave.flight.rigid_body.RigidBody6DOF`.

Each model is a pure function of ``(t, state, inputs, env)`` returning the
body-frame force (N) and moment (N m). The models here read their parameters
from the vehicle they belong to *at call time*, so changing
``vehicle.mass``-style attributes afterwards (a payload, a degraded rotor
through :class:`~simweave.faults.FaultInjector`) takes effect immediately.
"""

from __future__ import annotations

import math

import numpy as np

_ZERO3 = np.zeros(3)


class RotorForces:
    """Thrust and torque of four rotors in "X" layout.

    The actual rotor thrusts are states ``state[offset:offset + 4]`` (the
    lagged response is the vehicle's job). ``vehicle`` must expose
    ``motor_eff_1..4``, ``arm_length`` and ``torque_ratio``.
    """

    def __init__(self, vehicle, offset: int) -> None:
        self.vehicle = vehicle
        self.offset = offset

    def force_moment(self, t, state, inputs, env):
        v = self.vehicle
        o = self.offset
        e1 = state[o] * v.motor_eff_1
        e2 = state[o + 1] * v.motor_eff_2
        e3 = state[o + 2] * v.motor_eff_3
        e4 = state[o + 3] * v.motor_eff_4
        d = v.arm_length / math.sqrt(2.0)
        k = v.torque_ratio
        return (
            np.array([0.0, 0.0, e1 + e2 + e3 + e4]),
            np.array([d * (-e1 + e2 + e3 - e4), d * (-e1 - e2 + e3 + e4), k * (-e1 + e2 - e3 + e4)]),
        )


class LinearDrag:
    """Drag on the velocity relative to the air: ``(c_lin + c_quad |v|) v``.

    ``vehicle`` must expose ``drag_lin`` and ``drag_quad``. The force acts at
    the centre of mass (no moment), expressed in the world frame.
    """

    force_frame = "world"

    def __init__(self, vehicle) -> None:
        self.vehicle = vehicle

    def force_moment(self, t, state, inputs, env):
        v = self.vehicle
        lin, quad = v.drag_lin, v.drag_quad
        if lin == 0.0 and quad == 0.0:
            return _ZERO3, _ZERO3
        rel = state[3:6] - env.wind_at(t, state[0:3])
        coeff = lin
        if quad:
            coeff += quad * math.sqrt(float(rel @ rel))
        return -coeff * rel, _ZERO3
