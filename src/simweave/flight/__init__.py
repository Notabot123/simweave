"""Flight dynamics: quadrotor physics, control allocation and wind models.

Importing this package needs only numpy. Conventions (Z-up world, body x
forward / y left / z up, ZYX Euler angles) are described in
:mod:`simweave.flight.frames`.
"""

from simweave.continuous.analysis import Linearization, Mode, TrimError, TrimResult, linearize, trim
from simweave.flight.control import CascadedController, ControllerGains
from simweave.flight.forces import LinearDrag, RotorForces
from simweave.flight.frames import (
    euler_from_rotation,
    euler_to_quaternion,
    quat_conjugate,
    quat_from_rotvec,
    quat_multiply,
    quat_normalize,
    quat_rotate,
    quat_to_rotation,
    quat_to_rotvec,
    quaternion_to_euler,
    quaternions_to_euler,
    rotation_matrix,
    rotation_to_quat,
    wrap_angle,
)
from simweave.flight.mixer import Mixer
from simweave.flight.params import QuadrotorParams
from simweave.flight.quadrotor import Quadrotor
from simweave.flight.results import FlightResult, fly
from simweave.flight.rigid_body import Environment, ForceModel, RigidBody6DOF
from simweave.flight.trajectory import Figure8, Hold, Mission, Quintic, RefPoint
from simweave.flight.wind import ConstantWind, GustWind, TurbulentWind, Wind

__all__ = [
    "linearize",
    "trim",
    "Linearization",
    "Mode",
    "TrimResult",
    "TrimError",
    "RigidBody6DOF",
    "ForceModel",
    "Environment",
    "RotorForces",
    "LinearDrag",
    "Quadrotor",
    "QuadrotorParams",
    "Mixer",
    "Wind",
    "CascadedController",
    "ControllerGains",
    "Mission",
    "Figure8",
    "Quintic",
    "Hold",
    "RefPoint",
    "FlightResult",
    "fly",
    "ConstantWind",
    "GustWind",
    "TurbulentWind",
    "rotation_matrix",
    "euler_from_rotation",
    "euler_to_quaternion",
    "quaternion_to_euler",
    "quaternions_to_euler",
    "quat_multiply",
    "quat_conjugate",
    "quat_normalize",
    "quat_rotate",
    "quat_to_rotation",
    "quat_from_rotvec",
    "quat_to_rotvec",
    "rotation_to_quat",
    "wrap_angle",
]
