"""Quaternion helpers, the RigidBody6DOF base, and the quaternion Quadrotor.

The Euler-angle quadrotor of phase 1 is kept in ``euler_quadrotor_reference``
as an independent check of the quaternion model.
"""

import math

import numpy as np
import pytest

from simweave.continuous import simulate
from simweave.flight import (
    ConstantWind,
    Environment,
    ForceModel,
    Mission,
    Quadrotor,
    RigidBody6DOF,
    fly,
)
from simweave.flight.frames import (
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

from .euler_quadrotor_reference import EulerQuadrotor


class Schedule:
    """Time-varying rotor commands, held between control ticks."""

    def __init__(self, base):
        self.base = base

    def reset(self):
        pass

    def update(self, t, state, dt):
        wobble = np.array(
            [math.sin(2.0 * t), math.sin(3.0 * t + 1.0), math.sin(5.0 * t), math.sin(7.0 * t + 2.0)]
        )
        return self.base * (1.0 + 0.08 * wobble)


# --------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------
def test_quaternion_matches_euler_rotation_and_round_trips():
    rng = np.random.default_rng(3)
    for _ in range(100):
        roll, pitch, yaw = rng.uniform(-3, 3), rng.uniform(-1.5, 1.5), rng.uniform(-3, 3)
        q = euler_to_quaternion(roll, pitch, yaw)
        R = rotation_matrix(roll, pitch, yaw)
        assert quat_to_rotation(q) == pytest.approx(R, abs=1e-12)
        assert abs(rotation_to_quat(R) @ q) == pytest.approx(1.0, abs=1e-12)
        assert quaternion_to_euler(q) == pytest.approx((roll, pitch, yaw), abs=1e-9)
        assert quaternions_to_euler([q])[0] == pytest.approx((roll, pitch, yaw), abs=1e-9)


def test_quaternion_product_composes_rotations():
    a = euler_to_quaternion(0.3, -0.2, 1.1)
    b = euler_to_quaternion(-0.7, 0.4, 0.2)
    composed = quat_to_rotation(quat_multiply(a, b))
    assert composed == pytest.approx(quat_to_rotation(a) @ quat_to_rotation(b), abs=1e-12)
    ident = quat_multiply(a, quat_conjugate(a))
    assert ident == pytest.approx([1, 0, 0, 0], abs=1e-12)
    v = np.array([1.0, -2.0, 0.5])
    assert quat_rotate(a, v) == pytest.approx(quat_to_rotation(a) @ v, abs=1e-12)


def test_rotation_vector_round_trip_and_small_angles():
    rv = np.array([0.4, -0.3, 0.9])
    assert quat_to_rotvec(quat_from_rotvec(rv)) == pytest.approx(rv, abs=1e-12)
    tiny = np.array([1e-14, 0.0, -2e-14])
    assert quat_to_rotvec(quat_from_rotvec(tiny)) == pytest.approx(tiny, abs=1e-20)
    assert quat_from_rotvec(np.zeros(3)) == pytest.approx([1, 0, 0, 0])
    with pytest.raises(ValueError):
        quat_normalize([0.0, 0.0, 0.0, 0.0])


# --------------------------------------------------------------------------
# the base class
# --------------------------------------------------------------------------
class NoForces(RigidBody6DOF):
    """Torque-free, force-free body (gravity switched off)."""

    def __init__(self, inertia, omega, **kw):
        super().__init__(
            mass=2.0, inertia=inertia, environment=Environment(gravity=0.0),
            omega=omega, **kw,
        )


def test_base_class_validates_inputs():
    with pytest.raises(ValueError):
        RigidBody6DOF(mass=-1.0, inertia=(1, 1, 1))
    with pytest.raises(ValueError):
        RigidBody6DOF(mass=1.0, inertia=(1, 1, -1))
    with pytest.raises(ValueError):
        RigidBody6DOF(mass=1.0, inertia=np.array([[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]))
    with pytest.raises(ValueError):
        RigidBody6DOF(mass=1.0, inertia=(1, 1, 1), quaternion=(1, 0, 0, 0), euler=(0, 0, 0))
    with pytest.raises(ValueError):
        RigidBody6DOF(mass=1.0, inertia=(1, 1, 1), position=(0, 0))


def test_free_body_falls_under_gravity_only():
    body = RigidBody6DOF(mass=3.0, inertia=(1, 1, 1), position=(0, 0, 100.0))
    res = simulate(body, (0.0, 2.0), dt=0.01)
    assert res.state[-1, 2] == pytest.approx(100.0 - 0.5 * 9.81 * 4.0, abs=1e-9)
    assert np.allclose(res.state[:, 6:10], [1, 0, 0, 0])


def test_torque_free_asymmetric_body_conserves_momentum_and_energy():
    inertia = (0.3, 0.5, 0.9)
    body = NoForces(inertia, omega=(2.0, 0.3, 1.5), euler=(0.4, -0.3, 0.8))
    res = simulate(body, (0.0, 20.0), dt=0.002)
    tensor = np.diag(inertia)

    def invariants(row):
        w = row[10:13]
        R = quat_to_rotation(row[6:10])
        return R @ (tensor @ w), 0.5 * w @ (tensor @ w)

    L0, E0 = invariants(res.state[0])
    for row in res.state[::500]:
        L, E = invariants(row)
        assert L == pytest.approx(L0, abs=1e-6)
        assert E == pytest.approx(E0, abs=1e-6)
    assert np.linalg.norm(res.state[:, 6:10], axis=1) == pytest.approx(1.0, abs=1e-12)


def test_full_inertia_tensor_gives_off_axis_coupling():
    inertia = np.array([[0.5, 0.0, 0.1], [0.0, 0.4, 0.0], [0.1, 0.0, 0.7]])
    body = NoForces(inertia, omega=(1.0, 0.0, 1.0))
    res = simulate(body, (0.0, 5.0), dt=0.002)
    L = quat_to_rotation(res.state[-1, 6:10]) @ (inertia @ res.state[-1, 10:13])
    L0 = inertia @ np.array([1.0, 0.0, 1.0])
    assert L == pytest.approx(L0, abs=1e-6)


def test_post_step_renormalises_and_fixes_the_quaternion_sign():
    body = NoForces((1, 1, 1), omega=(0, 0, 0))
    s = body.initial_state()
    s[6:10] = (-2.0, 0.0, 0.0, 0.0)
    out = body.post_step(s)
    assert out[6:10] == pytest.approx([1, 0, 0, 0])


def test_unit_norm_holds_over_a_long_spin():
    body = NoForces((1, 1, 1), omega=(30.0, 5.0, -12.0))
    res = simulate(body, (0.0, 60.0), dt=0.005)
    assert np.abs(np.linalg.norm(res.state[:, 6:10], axis=1) - 1.0).max() < 1e-12


def test_retract_and_local_are_inverses():
    body = NoForces((1, 2, 3), omega=(0.1, 0.2, 0.3), euler=(0.5, -0.4, 2.0))
    s = body.initial_state()
    dx = np.random.default_rng(5).normal(scale=0.2, size=s.size - 1)
    moved = body.retract(s, dx)
    assert np.linalg.norm(moved[6:10]) == pytest.approx(1.0, abs=1e-12)
    assert body.local(s, moved) == pytest.approx(dx, abs=1e-12)
    assert body.local(s, s) == pytest.approx(np.zeros(s.size - 1))
    with pytest.raises(ValueError):
        body.retract(s, dx[:-1])


def test_force_model_protocol_and_world_frame_forces():
    class Push:
        force_frame = "world"

        def force_moment(self, t, state, inputs, env):
            return np.array([6.0, 0.0, 0.0]), np.zeros(3)

    class BodyPush:
        def force_moment(self, t, state, inputs, env):
            return np.array([6.0, 0.0, 0.0]), np.zeros(3)

    assert isinstance(Push(), ForceModel)
    world = RigidBody6DOF(2.0, (1, 1, 1), [Push()], Environment(gravity=0.0), euler=(0, 0, math.pi / 2))
    body = RigidBody6DOF(2.0, (1, 1, 1), [BodyPush()], Environment(gravity=0.0), euler=(0, 0, math.pi / 2))
    a_world = world.derivatives(0.0, world.initial_state())[3:6]
    a_body = body.derivatives(0.0, body.initial_state())[3:6]
    assert a_world == pytest.approx([3.0, 0.0, 0.0])
    assert a_body == pytest.approx([0.0, 3.0, 0.0], abs=1e-12)  # yawed 90 degrees


# --------------------------------------------------------------------------
# the quaternion quadrotor
# --------------------------------------------------------------------------
def spinning_quad(rates):
    quad = Quadrotor(position=(0, 0, 1000.0))
    x0 = quad.initial_state()
    x0[10:13] = rates
    return quad, x0


def test_full_roll_and_flip_pass_through_the_old_singularity():
    # roll once about x: attitude returns to level
    quad, x0 = spinning_quad((2.0 * math.pi, 0.0, 0.0))
    res = simulate(quad, (0.0, 1.0), dt=0.001, x0=x0)
    assert res.state[-1, 6:10] == pytest.approx([1, 0, 0, 0], abs=1e-6)
    # pitch through 90 degrees and on to 120: the tilt is 120, no NaN
    quad, x0 = spinning_quad((0.0, 2.0 * math.pi / 3.0, 0.0))
    res = simulate(quad, (0.0, 1.0), dt=0.001, x0=x0)
    assert np.isfinite(res.state).all()
    qx, qy = res.state[-1, 7], res.state[-1, 8]
    assert math.acos(1.0 - 2.0 * (qx * qx + qy * qy)) == pytest.approx(math.radians(120.0), abs=1e-6)


def test_matches_the_euler_model_for_tilt_limited_motion():
    cmd = Schedule(np.full(4, 1.1 * Quadrotor().hover_thrust))
    wind = ConstantWind((2.0, -1.0, 0.0))
    new = Quadrotor(hover=True, position=(0, 0, 50), yaw=0.4, wind=wind)
    ref = EulerQuadrotor(hover=True, position=(0, 0, 50), yaw=0.4, wind=wind)
    kw = dict(dt=0.002, control_dt=0.002, controller=cmd)
    a = simulate(new, (0.0, 3.0), **kw)
    b = simulate(ref, (0.0, 3.0), **kw)
    assert np.degrees(np.abs(b.state[:, 6:8]).max()) > 3.0  # it actually tilts
    assert a.state[:, 0:6] == pytest.approx(b.state[:, 0:6], abs=1e-6)
    assert a.state[:, 10:13] == pytest.approx(b.state[:, 9:12], abs=1e-6)
    assert a.state[:, 13:17] == pytest.approx(b.state[:, 12:16], abs=1e-9)
    euler = quaternions_to_euler(a.state[:, 6:10])
    # the Euler model's yaw is unwrapped; compare angles modulo 2 pi
    assert wrap_angle(euler - b.state[:, 6:9]) == pytest.approx(0.0, abs=1e-6)


def test_ground_contact_matches_the_euler_model():
    cmd = Schedule(np.full(4, 0.9 * Quadrotor().hover_thrust))
    new, ref = Quadrotor(yaw=0.7), EulerQuadrotor(yaw=0.7)
    kw = dict(dt=0.005, control_dt=0.005, controller=cmd)
    a = simulate(new, (0.0, 2.0), **kw)
    b = simulate(ref, (0.0, 2.0), **kw)
    assert a.state[:, 0:6] == pytest.approx(b.state[:, 0:6], abs=1e-9)
    assert wrap_angle(quaternions_to_euler(a.state[:, 6:10])[:, 2] - b.state[:, 8]) == pytest.approx(0.0, abs=1e-9)


def test_principal_moments_are_live_attributes_for_fault_injection():
    quad = Quadrotor(hover=True, position=(0, 0, 50))
    x0 = quad.initial_state()
    x0[13:17] = (1.0, 1.0, 2.5, 2.5)  # a yaw-free pitch moment
    base = quad.derivatives(0.0, x0, np.full(4, 2.0))[10:13]
    quad.Iyy *= 2.0
    assert quad.Iyy == pytest.approx(0.024)
    assert quad.inertia[1, 1] == pytest.approx(0.024)
    changed = quad.derivatives(0.0, x0, np.full(4, 2.0))[10:13]
    assert changed[1] == pytest.approx(base[1] / 2.0)
    assert changed[0] == pytest.approx(base[0])


def test_quadrotor_exposes_environment_attributes():
    wind = ConstantWind((1.0, 0.0, 0.0))
    quad = Quadrotor(wind=wind)
    assert quad.wind is wind and quad.environment.wind is wind
    quad.wind = None
    assert quad.environment.wind is None
    assert quad.gravity == quad.params.gravity


# --------------------------------------------------------------------------
# regression: the headline demo-27 numbers from phase 1 (0.10.1)
# --------------------------------------------------------------------------
def test_figure8_mission_reproduces_the_phase_1_metrics():
    mission = Mission.figure8(height=3.0, a=4.0, b=2.0, period=20.0)
    flight = fly(Quadrotor(wind=ConstantWind((4.0, 0.0, 0.0))), mission)
    m = flight.metrics()
    assert m["rms_error"] == pytest.approx(0.0224653, abs=1e-5)
    assert m["max_error"] == pytest.approx(0.0721521, abs=1e-5)
    assert m["max_tilt_deg"] == pytest.approx(16.9277, abs=1e-3)
    assert m["energy_wh"] == pytest.approx(1.027934, rel=1e-4)
    assert m["touchdown_speed"] == pytest.approx(-0.397450, abs=1e-4)
    assert m["landing_error"] == pytest.approx(0.000728, abs=1e-4)


def test_flight_result_columns_are_unchanged():
    mission = Mission.figure8(height=3.0, a=4.0, b=2.0, period=20.0)
    flight = fly(Quadrotor(), mission, t_end=6.0)
    cols = list(flight.to_dict())
    assert cols == [
        "time", "x", "y", "z", "roll", "pitch", "yaw",
        "vx", "vy", "vz", "p", "q", "r", "f1", "f2", "f3", "f4",
    ]
    data = flight.to_dict()
    assert np.allclose(np.column_stack([data["roll"], data["pitch"], data["yaw"]]), flight.euler)
    assert flight.quaternion.shape == (len(flight.time), 4)
    view = flight.to_viewer()
    assert view["roll"] == pytest.approx(data["roll"]) and view["x"] == pytest.approx(data["y"])
    tilt = np.arccos(np.cos(data["roll"]) * np.cos(data["pitch"]))
    assert flight.tilt() == pytest.approx(tilt, abs=1e-6)
