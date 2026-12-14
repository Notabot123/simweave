"""Quadrotor rigid-body dynamics with first-order rotor response.

A :class:`~simweave.flight.rigid_body.RigidBody6DOF` with rotor thrust and
drag force models. State vector (17)::

    x y z   vx vy vz   qw qx qy qz   p q r   f1 f2 f3 f4

position and velocity in the world frame (Z up), the attitude quaternion
(body to world), body rates ``p q r`` in the body frame, and the *actual*
thrust of each rotor, which follows the commanded thrust with time constant
``motor_tau``. Euler angles are derived (``Quadrotor.euler(state)``) and are
the ``roll``, ``pitch`` and ``yaw`` columns of a flight result. The input is
the four commanded rotor thrusts (N); see :class:`~simweave.flight.mixer.Mixer`
for turning a collective thrust and body torques into rotor commands.

Modelling notes: rotor gyroscopic and blade-flapping effects are ignored,
inertia is diagonal, and drag acts on the velocity relative to the air. The
quaternion attitude has no singularity, so large tilts and flips integrate.
"""

from __future__ import annotations

import math

import numpy as np

from simweave.continuous.analysis import TrimResult, trim
from simweave.flight.forces import LinearDrag, RotorForces
from simweave.flight.frames import euler_to_quaternion
from simweave.flight.params import QuadrotorParams
from simweave.flight.rigid_body import (
    BASE_LABELS,
    N_BASE,
    Environment,
    RigidBody6DOF,
)
from simweave.units.si import AngularVelocity, Distance, Force, Velocity

_LABELS = BASE_LABELS + ("f1", "f2", "f3", "f4")


class Quadrotor(RigidBody6DOF):
    """Quadrotor in "X" layout. See the module docstring for the state layout.

    Parameters
    ----------
    params:
        Physical parameters; defaults to :class:`QuadrotorParams`.
    position, yaw:
        Initial position (m) and heading (rad).
    hover:
        If true, start with all rotors already producing hover thrust;
        otherwise the rotors start at zero thrust (vehicle on the ground).
    wind:
        Optional :class:`~simweave.flight.wind.Wind` callable.
    motor_eff:
        Per-rotor thrust effectiveness (1.0 = healthy). These are exposed as
        the scalar attributes ``motor_eff_1`` .. ``motor_eff_4`` so a
        :class:`~simweave.faults.FaultInjector` can degrade one rotor.

    Notes
    -----
    The commanded rotor thrusts are supplied through ``simulate(...,
    controller=...)`` or ``inputs=``; with no input the rotors are commanded
    to zero thrust.
    """

    STATE_UNITS = {
        "x": Distance, "y": Distance, "z": Distance,
        "vx": Velocity, "vy": Velocity, "vz": Velocity,
        "p": AngularVelocity, "q": AngularVelocity, "r": AngularVelocity,
        "f1": Force, "f2": Force, "f3": Force, "f4": Force,
    }

    def __init__(
        self,
        params: QuadrotorParams | None = None,
        position=(0.0, 0.0, 0.0),
        yaw: float = 0.0,
        hover: bool = False,
        wind=None,
        motor_eff=(1.0, 1.0, 1.0, 1.0),
    ) -> None:
        self.params = params if params is not None else QuadrotorParams()
        p = self.params
        # Plain attributes (not read through ``params``) so fault injection
        # and parameter sweeps can perturb them on the instance.
        self.arm_length = p.arm_length
        self.max_thrust = p.max_thrust
        self.torque_ratio = p.torque_ratio
        self.motor_tau = p.motor_tau
        self.drag_lin = p.drag_lin
        self.drag_quad = p.drag_quad
        eff = tuple(float(e) for e in motor_eff)
        if len(eff) != 4:
            raise ValueError("motor_eff needs four values.")
        self.motor_eff_1, self.motor_eff_2, self.motor_eff_3, self.motor_eff_4 = eff

        pos = np.asarray(position, dtype=float)
        if pos.shape != (3,):
            raise ValueError("position must have three components.")
        super().__init__(
            mass=p.mass,
            inertia=p.inertia,
            force_models=[RotorForces(self, offset=N_BASE), LinearDrag(self)],
            environment=Environment(wind=wind, gravity=p.gravity),
            position=pos,
            quaternion=euler_to_quaternion(0.0, 0.0, yaw),
            extra_state=(p.mass * p.gravity / 4.0,) * 4 if hover else (0.0,) * 4,
        )

    # ------------------------------------------------------------------
    # principal moments, kept as plain scalars for fault injection
    # ------------------------------------------------------------------
    def _moment(i):  # noqa: N805 - property factory
        def get(self) -> float:
            return float(self._I[i, i])

        def put(self, value: float) -> None:
            tensor = self._I.copy()
            tensor[i, i] = float(value)
            self.inertia = tensor

        return property(get, put)

    Ixx = _moment(0)
    Iyy = _moment(1)
    Izz = _moment(2)
    del _moment

    # ------------------------------------------------------------------
    # state construction
    # ------------------------------------------------------------------
    def hover_state(self, position=(0.0, 0.0, 0.0), yaw: float = 0.0) -> np.ndarray:
        """State at rest with every rotor already producing hover thrust."""
        x0 = np.zeros(N_BASE + 4)
        x0[0:3] = np.asarray(position, dtype=float)
        x0[6:10] = euler_to_quaternion(0.0, 0.0, yaw)
        x0[N_BASE:] = self.mass * self.gravity / 4.0
        return x0

    def state_labels(self) -> tuple[str, ...]:
        return _LABELS

    def trim_hover(self, position=(0.0, 0.0, 0.0), yaw: float = 0.0) -> TrimResult:
        """Hover operating point found with :func:`~simweave.continuous.trim`.

        Starts from half the hover thrust and solves for the rotor thrusts
        (states and commands) that give zero acceleration and zero moment at
        the current mass, inertia and rotor effectiveness. With a degraded
        rotor the result shows how the others compensate; ``result.x`` and
        ``result.u`` feed :func:`~simweave.continuous.linearize`.
        """
        x0 = self.hover_state(position, yaw)
        x0[N_BASE:] *= 0.5
        u0 = x0[N_BASE:].copy()
        n_min = x0.size - 1
        return trim(
            self, x0, u0,
            free_x=np.arange(n_min - 4, n_min),  # the four rotor thrusts
            free_u=np.arange(4),
        )

    @property
    def hover_thrust(self) -> float:
        """Thrust per rotor that balances the current weight, N."""
        return self.mass * self.gravity / 4.0

    # ------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------
    def derivatives(self, t: float, state: np.ndarray, inputs=None) -> np.ndarray:
        if inputs is None:
            cmd = np.zeros(4)
        else:
            u = np.asarray(inputs, dtype=float).ravel()
            if u.size != 4:
                raise ValueError("Quadrotor input must be four rotor thrusts.")
            cmd = np.clip(u, 0.0, self.max_thrust)
        return super().derivatives(t, state, cmd)

    def extra_derivatives(self, t: float, state: np.ndarray, cmd) -> np.ndarray:
        """First-order rotor response toward the (saturated) commands."""
        return (cmd - state[N_BASE:N_BASE + 4]) / self.motor_tau

    def ground_contact(self, state: np.ndarray) -> np.ndarray:
        """Ground contact: the floor at ``z = 0`` stops downward motion, and a
        vehicle that cannot lift off stays upright and still."""
        if state[2] > 1e-9:
            return state
        s = state.copy()
        s[2] = 0.0
        if s[5] < 0.0:
            s[5] = 0.0
        f = s[N_BASE:N_BASE + 4]
        thrust = (
            f[0] * self.motor_eff_1 + f[1] * self.motor_eff_2
            + f[2] * self.motor_eff_3 + f[3] * self.motor_eff_4
        )
        if thrust < self.mass * self.gravity:
            s[3] = s[4] = 0.0
            w, x, y, z = s[6:10]
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            s[6:10] = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
            s[10:13] = 0.0
        return s

    # ------------------------------------------------------------------
    # energy
    # ------------------------------------------------------------------
    def power(self, thrusts) -> np.ndarray:
        """Electrical rotor power (W) for rotor thrusts, by momentum theory:
        ``P = f^1.5 / (sqrt(2 rho A) * figure_of_merit)`` summed over rotors.

        Accepts ``(..., 4)`` and returns the total over the last axis.
        """
        p = self.params
        f = np.maximum(np.asarray(thrusts, dtype=float), 0.0)
        per_rotor = f**1.5 / (math.sqrt(2.0 * p.air_density * p.disk_area) * p.figure_of_merit)
        return per_rotor.sum(axis=-1)
