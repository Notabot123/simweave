"""linearize() and trim() on ordinary systems."""

import math

import numpy as np
import pytest

from simweave.continuous import (
    DynamicSystem,
    MassSpringDamper,
    SimplePendulum,
    TrimError,
    linearize,
    trim,
)


def test_mass_spring_damper_matrices_and_modes():
    m, c, k = 2.0, 3.0, 50.0
    lin = linearize(MassSpringDamper(m, c, k), u0=0.0)
    assert lin.A == pytest.approx(np.array([[0.0, 1.0], [-k / m, -c / m]]), abs=1e-7)
    assert lin.B == pytest.approx(np.array([[0.0], [1.0 / m]]), abs=1e-7)
    assert lin.labels == ("x", "x_dot")
    assert lin.is_stable()
    (mode,) = lin.modes()
    wn = math.sqrt(k / m)
    assert mode.natural_frequency == pytest.approx(wn, rel=1e-6)
    assert mode.damping == pytest.approx(c / (2.0 * math.sqrt(k * m)), rel=1e-6)
    assert mode.damped_frequency == pytest.approx(wn * math.sqrt(1.0 - mode.damping**2), rel=1e-6)
    assert mode.frequency_hz == pytest.approx(mode.damped_frequency / (2.0 * math.pi))
    assert mode.time_constant == pytest.approx(2.0 * m / c, rel=1e-6)
    assert mode.is_oscillatory


def test_no_input_gives_an_empty_b_and_real_modes_report_time_constants():
    lin = linearize(MassSpringDamper(1.0, 20.0, 50.0))  # overdamped
    assert lin.B.shape == (2, 0) and lin.u0 is None
    modes = lin.modes()
    assert len(modes) == 2 and not any(m.is_oscillatory for m in modes)
    assert all(m.damping == 1.0 and m.time_constant > 0 for m in modes)


def test_pendulum_stable_at_the_bottom_unstable_at_the_top():
    pend = SimplePendulum(length=2.0, gravity=9.81)
    rate = math.sqrt(9.81 / 2.0)
    down = linearize(pend, x0=[0.0, 0.0])
    assert down.modes()[0].natural_frequency == pytest.approx(rate, rel=1e-5)
    assert down.modes()[0].damping == pytest.approx(0.0, abs=1e-6)
    assert down.is_stable(strict=False) and not down.is_stable()
    up = linearize(pend, x0=[math.pi, 0.0])
    assert max(up.eigenvalues.real) == pytest.approx(rate, rel=1e-5)
    assert not up.is_stable(strict=False)


def test_linearize_respects_the_step_argument_and_validates():
    with pytest.raises(ValueError):
        linearize(MassSpringDamper(1, 1, 1), eps=0.0)
    a = linearize(MassSpringDamper(1, 1, 1), eps=1e-4).A
    b = linearize(MassSpringDamper(1, 1, 1), eps=1e-7).A
    assert a == pytest.approx(b, abs=1e-6)  # linear system: step size is irrelevant


def test_trim_finds_the_static_deflection():
    msd = MassSpringDamper(2.0, 3.0, 50.0)
    res = trim(msd, x_guess=[0.0, 0.0], u_guess=10.0)
    assert res.converged and res.residual_norm < 1e-9
    assert res.x == pytest.approx([10.0 / 50.0, 0.0], abs=1e-9)
    assert res.u == pytest.approx([10.0])


def test_trim_can_solve_for_an_input_with_a_constraint():
    # which force holds the mass 0.3 m from rest?
    msd = MassSpringDamper(2.0, 3.0, 50.0)
    res = trim(
        msd, x_guess=[0.3, 0.0], u_guess=0.0,
        free_x=[], free_u=[0], constraints=lambda x, u: x[0] - 0.3,
        residual=[1],  # only the acceleration must vanish
    )
    assert res.u[0] == pytest.approx(50.0 * 0.3, abs=1e-8)


def test_trim_pendulum_with_holding_torque():
    pend = SimplePendulum(length=1.0, mass=1.0, gravity=9.81)
    theta = 0.7
    res = trim(
        pend, x_guess=[theta, 0.0], u_guess=0.0,
        free_x=[], free_u=[0], residual=[1],
    )
    assert res.u[0] == pytest.approx(9.81 * math.sin(theta), abs=1e-8)


class Drift(DynamicSystem):
    """x' = 1: there is no equilibrium."""

    def initial_state(self):
        return np.array([0.0])

    def derivatives(self, t, state, inputs=None):
        return np.array([1.0])


def test_trim_failure_raises_or_reports():
    with pytest.raises(TrimError):
        trim(Drift())
    res = trim(Drift(), raise_on_failure=False)
    assert not res.converged and res.residual_norm == pytest.approx(1.0)


def test_trim_validates_its_arguments():
    msd = MassSpringDamper(1, 1, 1)
    with pytest.raises(ValueError):
        trim(msd, free_x=[], free_u=[])  # nothing to solve for
    with pytest.raises(ValueError):
        trim(msd, free_x=[5])
    with pytest.raises(ValueError):
        trim(msd, free_u=[0])  # no u_guess
    with pytest.raises(ValueError):
        trim(msd, u_guess=0.0, residual=[9])
