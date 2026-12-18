"""linearize() and trim() on the quaternion rigid body and the quadrotor."""

import math

import numpy as np
import pytest

from simweave.continuous import simulate
from simweave.faults import FaultInjector, FaultProfile, ParameterFault
from simweave.flight import Environment, Quadrotor, RigidBody6DOF, linearize, trim
from simweave.flight.frames import euler_to_quaternion


class Hold:
    def __init__(self, u):
        self.u = np.asarray(u, dtype=float)

    def reset(self):
        pass

    def update(self, t, state, dt):
        return self.u


def expm(M, terms=40):
    """Matrix exponential by scaling and squaring (numpy only)."""
    s = max(0, int(math.ceil(math.log2(max(np.linalg.norm(M, 1), 1e-12)))) + 1)
    X = M / 2.0**s
    out, term = np.eye(M.shape[0]), np.eye(M.shape[0])
    for k in range(1, terms):
        term = term @ X / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


# --------------------------------------------------------------------------
# the tangent hook
# --------------------------------------------------------------------------
def test_tangent_matches_a_finite_difference_of_local():
    body = RigidBody6DOF(2.0, (0.3, 0.5, 0.9), environment=Environment(gravity=0.0))
    rng = np.random.default_rng(7)
    ref = body.initial_state()
    ref[6:10] = euler_to_quaternion(0.3, -0.5, 1.2)
    for _ in range(5):
        state = body.retract(ref, rng.normal(scale=0.5, size=ref.size - 1))
        state[10:13] = rng.normal(size=3)
        xdot = body.derivatives(0.0, state)
        tau = 1e-6
        plus, minus = state + tau * xdot, state - tau * xdot
        fd = (body.local(ref, plus) - body.local(ref, minus)) / (2 * tau)
        assert body.tangent(ref, state, xdot) == pytest.approx(fd, abs=1e-6)


def test_minimal_labels_and_trim_mask():
    quad = Quadrotor()
    labels = quad.minimal_labels()
    assert labels[6:9] == ("rot_x", "rot_y", "rot_z") and len(labels) == 16
    assert list(quad.trim_mask) == list(range(3, 16))


# --------------------------------------------------------------------------
# quadrotor hover
# --------------------------------------------------------------------------
def test_trim_hover_solves_for_equal_thrusts():
    quad = Quadrotor()
    res = quad.trim_hover((1.0, 2.0, 10.0), yaw=0.5)
    assert res.converged and res.residual_norm < 1e-9
    assert res.x[13:] == pytest.approx(quad.hover_thrust, abs=1e-8)
    assert res.u == pytest.approx(quad.hover_thrust, abs=1e-8)
    assert res.x[0:3] == pytest.approx([1.0, 2.0, 10.0])
    assert Quadrotor.euler(res.x)[2] == pytest.approx(0.5, abs=1e-12)


def test_trim_hover_compensates_a_weak_rotor():
    quad = Quadrotor(motor_eff=(0.8, 1.0, 1.0, 1.0))
    res = quad.trim_hover((0, 0, 10))
    assert res.converged
    assert res.x[13] * 0.8 == pytest.approx(quad.hover_thrust, abs=1e-8)
    assert res.x[14:] == pytest.approx(quad.hover_thrust, abs=1e-8)


def test_hover_linearization_has_the_textbook_structure():
    quad = Quadrotor()
    hover = quad.trim_hover((0, 0, 10))
    lin = linearize(quad, hover.x, hover.u)
    g, m, tau = quad.gravity, quad.mass, quad.motor_tau
    A, B = lin.A, lin.B
    assert A.shape == (16, 16) and B.shape == (16, 4)
    # position integrates velocity; velocity feels drag and tilt
    assert A[0:3, 3:6] == pytest.approx(np.eye(3), abs=1e-6)
    assert A[3:6, 3:6] == pytest.approx(-quad.drag_lin / m * np.eye(3), abs=1e-6)
    assert A[3, 7] == pytest.approx(g, abs=1e-5)  # +pitch (nose down) accelerates forward
    assert A[4, 6] == pytest.approx(-g, abs=1e-5)  # +roll (bank right) accelerates right
    # attitude integrates body rates
    assert A[6:9, 9:12] == pytest.approx(np.eye(3), abs=1e-6)
    # each rotor lags its command with time constant tau
    assert A[12:, 12:] == pytest.approx(-np.eye(4) / tau, abs=1e-4)
    assert B[12:, :] == pytest.approx(np.eye(4) / tau, abs=1e-4)
    # rotor thrust gives vertical acceleration 1/m each
    assert A[5, 12:] == pytest.approx(np.full(4, 1.0 / m), abs=1e-6)
    modes = sorted(lin.eigenvalues.real)
    assert modes[:4] == pytest.approx([-1.0 / tau] * 4, abs=1e-3)
    assert modes[4:7] == pytest.approx([-quad.drag_lin / m] * 3, abs=1e-3)
    assert modes[7:] == pytest.approx([0.0] * 9, abs=0.06)  # chains of integrators
    assert not lin.is_stable() and lin.is_stable(strict=False, tol=0.06)


def test_linear_model_predicts_the_nonlinear_response_to_a_small_disturbance():
    quad = Quadrotor()
    hover = quad.trim_hover((0, 0, 50))
    lin = linearize(quad, hover.x, hover.u)
    shape = np.zeros(16)
    shape[3:5] = (2.0, -1.0)  # a gentle horizontal velocity
    shape[6:9] = (1.0, -2.0, 1.5)  # an attitude error
    shape[9:12] = (2.0, 0.0, -1.0)  # body rates
    horizon = 0.4
    errors = {}
    for scale in (0.01, 0.0025):
        delta0 = scale * shape
        x0 = quad.retract(hover.x, delta0)
        res = simulate(quad, (0.0, horizon), dt=0.001, x0=x0, controller=Hold(hover.u))
        actual = quad.local(hover.x, res.state[-1])
        predicted = expm(lin.A * horizon) @ delta0
        errors[scale] = np.linalg.norm(actual - predicted)
        assert np.linalg.norm(actual) > 20 * errors[scale]  # prediction is close
        assert np.linalg.norm(actual) > 1e-3 * scale * 100  # and the response is real
    # what is left is second order: quartering the disturbance cuts it ~16x
    assert errors[0.01] / errors[0.0025] > 10.0


def test_linearize_looks_through_a_fault_injector():
    quad = Quadrotor()
    profile = FaultProfile(onset_time=0.0, failure_time=1.0, mode="motor", shape="linear")
    injector = FaultInjector(quad, [ParameterFault(param="motor_eff_1", profile=profile, max_delta=-0.2)])
    hover = quad.trim_hover((0, 0, 10))
    lin = linearize(injector, hover.x, hover.u)
    assert lin.A.shape == (16, 16)  # minimal coordinates, not the 17 ambient states
    assert lin.A[3:6, 6:9] == pytest.approx(linearize(quad, hover.x, hover.u).A[3:6, 6:9], abs=1e-5)


# --------------------------------------------------------------------------
# a torque-free body: Euler's equations
# --------------------------------------------------------------------------
@pytest.mark.parametrize("axis, unstable", [(0, False), (1, True), (2, False)])
def test_spin_stability_about_each_principal_axis(axis, unstable):
    inertia = np.array([0.3, 0.5, 0.9])
    body = RigidBody6DOF(2.0, inertia, environment=Environment(gravity=0.0))
    x = body.initial_state()
    spin = 4.0
    x[10 + axis] = spin
    lin = linearize(body, x)
    i1 = inertia[axis]
    i2, i3 = np.delete(inertia, axis)
    lam2 = spin**2 * (i3 - i1) * (i1 - i2) / (i2 * i3)  # Euler's equations, perturbed
    # the rate block of A has eigenvalues +/- sqrt(lam2): check them directly
    rates = lin.A[9:12, 9:12]
    expected = math.sqrt(abs(lam2))
    assert np.sort(np.abs(np.linalg.eigvals(rates)))[-1] == pytest.approx(expected, rel=1e-5)
    has_growth = max(np.linalg.eigvals(rates).real) > 1e-6
    assert has_growth == unstable


def test_trim_accepts_user_supplied_guesses_and_free_sets():
    quad = Quadrotor()
    res = trim(
        quad, quad.hover_state((0, 0, 10)), np.full(4, 2.0),
        free_x=np.arange(12, 16), free_u=np.arange(4),  # minimal indices of the rotor states
    )
    assert res.converged
    assert res.x[13:] == pytest.approx(quad.hover_thrust, abs=1e-8)
