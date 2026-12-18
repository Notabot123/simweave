"""Linearisation and trim for any :class:`~simweave.continuous.DynamicSystem`.

:func:`linearize` returns the state-space matrices ``A`` and ``B`` of
``x_dot = f(t, x, u)`` about an operating point, with eigenvalue and mode
helpers. :func:`trim` finds an operating point by driving chosen derivative
components to zero.

Systems whose state is not a plain vector (a quaternion attitude, for
instance) can supply three optional methods so that perturbations and
derivatives are expressed in *minimal* coordinates, with no redundant
quaternion-norm state:

``retract(state, dx)``
    Move ``state`` by a minimal-coordinate perturbation ``dx``.
``local(state, other)``
    The ``dx`` that takes ``state`` to ``other`` (the inverse of ``retract``).
``tangent(ref, state, xdot)``
    The rate of ``local(ref, .)`` at ``state`` along the derivative ``xdot``.

:class:`~simweave.flight.RigidBody6DOF` provides them. Without them the
perturbation is ``state + dx`` and the derivative is used as it comes. A
wrapper that exposes ``.system`` (such as a
:class:`~simweave.faults.FaultInjector`) is looked through for these methods.
Controller hooks (``control_update``) are bypassed: the open-loop plant is
what is linearised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Linearization", "Mode", "TrimError", "TrimResult", "linearize", "trim"]


class TrimError(RuntimeError):
    """:func:`trim` did not reach the requested tolerance."""


@dataclass(frozen=True)
class Mode:
    """One eigenvalue (or conjugate pair) of a linearised system.

    ``natural_frequency`` is ``|lambda|`` (rad/s); ``damping`` is the damping
    ratio (negative when the mode grows, and ``+/-1`` for a real eigenvalue);
    ``damped_frequency`` is the imaginary part (rad/s); ``time_constant`` is
    ``-1 / Re(lambda)`` in seconds (negative for growth, ``inf`` for a
    marginal mode).
    """

    eigenvalue: complex
    natural_frequency: float
    damping: float
    damped_frequency: float
    time_constant: float

    @property
    def is_oscillatory(self) -> bool:
        return self.damped_frequency > 0.0

    @property
    def frequency_hz(self) -> float:
        return self.damped_frequency / (2.0 * math.pi)


@dataclass
class Linearization:
    """``dx = A dx + B du`` about ``(x0, u0)`` in minimal coordinates."""

    A: np.ndarray
    B: np.ndarray
    x0: np.ndarray
    u0: np.ndarray | None
    t: float = 0.0
    labels: tuple[str, ...] = field(default_factory=tuple)

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)

    def is_stable(self, strict: bool = True, tol: float = 1e-6) -> bool:
        """True if every eigenvalue has a negative real part (``strict``), or
        a non-positive one within ``tol`` (marginal modes allowed)."""
        re = self.eigenvalues.real
        return bool(np.all(re < -tol)) if strict else bool(np.all(re <= tol))

    def modes(self, tol: float = 1e-8) -> list[Mode]:
        """Modes sorted by natural frequency: conjugate pairs appear once."""
        out: list[Mode] = []
        for lam in self.eigenvalues:
            scale = max(1.0, abs(lam))
            if lam.imag < -tol * scale:
                continue  # the conjugate partner is reported instead
            wn = abs(lam)
            oscillatory = lam.imag > tol * scale
            if oscillatory:
                zeta = -lam.real / wn
                wd = lam.imag
            else:
                lam = complex(lam.real, 0.0)
                zeta = 1.0 if lam.real < 0 else (-1.0 if lam.real > 0 else 0.0)
                wd = 0.0
            tc = math.inf if lam.real == 0.0 else -1.0 / lam.real
            out.append(Mode(lam, wn, zeta, wd, tc))
        return sorted(out, key=lambda m: m.natural_frequency)


@dataclass
class TrimResult:
    """Outcome of :func:`trim`: the operating point and how well it solves."""

    x: np.ndarray
    u: np.ndarray | None
    residual: np.ndarray
    residual_norm: float
    iterations: int
    converged: bool


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _hooks(system):
    """The object providing retract/local/tangent, looking through ``.system``
    wrappers; ``None`` if the state is a plain vector."""
    obj = system
    while obj is not None:
        if all(hasattr(obj, n) for n in ("retract", "local", "tangent")):
            return obj
        obj = getattr(obj, "system", None)
    return None


class _Space:
    """Perturbation and derivative handling for one system."""

    def __init__(self, system) -> None:
        self.system = system
        self.hooks = _hooks(system)

    def n_min(self, x: np.ndarray) -> int:
        if self.hooks is None:
            return x.size
        return int(np.asarray(self.hooks.local(x, x)).size)

    def retract(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        if self.hooks is None:
            return x + dx
        return np.asarray(self.hooks.retract(x, dx), dtype=float)

    def derivative(self, t: float, ref: np.ndarray, x: np.ndarray, u) -> np.ndarray:
        xdot = np.asarray(self.system.derivatives(t, x, u), dtype=float)
        if self.hooks is None:
            return xdot
        return np.asarray(self.hooks.tangent(ref, x, xdot), dtype=float)

    def step_sizes(self, x: np.ndarray, eps: float) -> np.ndarray:
        if self.hooks is None:
            return eps * np.maximum(1.0, np.abs(x))
        return np.full(self.n_min(x), eps)

    def labels(self, x: np.ndarray) -> tuple[str, ...]:
        hook = getattr(self.hooks, "minimal_labels", None) if self.hooks else None
        if hook is not None:
            return tuple(hook())
        fn = getattr(self.system, "state_labels", None)
        labels = tuple(fn()) if fn is not None else ()
        return labels if len(labels) == self.n_min(x) else tuple(f"x{i}" for i in range(self.n_min(x)))


class _Input:
    """Normalises an input guess to a vector and rebuilds what the system expects."""

    def __init__(self, u) -> None:
        if u is None:
            self.vec = None
            self._scalar = False
        else:
            arr = np.asarray(u, dtype=float)
            self._scalar = arr.ndim == 0
            self.vec = np.atleast_1d(arr).astype(float).ravel()

    @property
    def size(self) -> int:
        return 0 if self.vec is None else self.vec.size

    def build(self, vec):
        if vec is None:
            return None
        return float(vec[0]) if self._scalar else np.array(vec, dtype=float)


def _as_state(system, x0) -> np.ndarray:
    x = np.asarray(system.initial_state() if x0 is None else x0, dtype=float).ravel()
    return x.copy()


# ----------------------------------------------------------------------
# linearize
# ----------------------------------------------------------------------
def linearize(system, x0=None, u0=None, t: float = 0.0, eps: float = 1e-6) -> Linearization:
    """Linearise ``system`` about state ``x0`` and input ``u0``.

    Central differences of ``system.derivatives``, with a step of
    ``eps * max(1, |x_i|)`` per state (``eps`` in minimal coordinates for a
    system with attitude hooks). ``x0`` defaults to the initial state, ``u0``
    to no input (``B`` then has no columns).

    The result describes small deviations from the operating point; it is
    only a valid model of the *motion* if that point is an equilibrium (use
    :func:`trim` to find one) or if you accept the frozen-point
    approximation.
    """
    if eps <= 0:
        raise ValueError("eps must be positive.")
    x = _as_state(system, x0)
    space = _Space(system)
    inp = _Input(u0)
    u_obj = inp.build(inp.vec)
    n = space.n_min(x)
    m = inp.size

    h = space.step_sizes(x, eps)
    A = np.empty((n, n))
    for i in range(n):
        d = np.zeros(n)
        d[i] = h[i]
        fp = space.derivative(t, x, space.retract(x, d), u_obj)
        fm = space.derivative(t, x, space.retract(x, -d), u_obj)
        A[:, i] = (fp - fm) / (2.0 * h[i])

    B = np.empty((n, m))
    for j in range(m):
        hj = eps * max(1.0, abs(inp.vec[j]))
        up, um = inp.vec.copy(), inp.vec.copy()
        up[j] += hj
        um[j] -= hj
        fp = space.derivative(t, x, x, inp.build(up))
        fm = space.derivative(t, x, x, inp.build(um))
        B[:, j] = (fp - fm) / (2.0 * hj)

    return Linearization(
        A=A, B=B, x0=x, u0=None if inp.vec is None else inp.vec.copy(), t=float(t),
        labels=space.labels(x),
    )


# ----------------------------------------------------------------------
# trim
# ----------------------------------------------------------------------
def trim(
    system,
    x_guess=None,
    u_guess=None,
    *,
    residual=None,
    free_x=None,
    free_u=None,
    constraints=None,
    t: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 50,
    eps: float = 1e-6,
    raise_on_failure: bool = True,
) -> TrimResult:
    """Find ``(x, u)`` for which chosen derivative components are zero.

    Damped Gauss-Newton with a central-difference Jacobian; numpy only.

    Parameters
    ----------
    x_guess, u_guess:
        Starting point (defaults: the initial state, no input).
    residual:
        Indices (minimal coordinates) of the derivative components that must be
        zero. Default: the system's ``trim_mask`` if it has one (a rigid body
        excludes the position rates), otherwise every component.
    free_x, free_u:
        Indices of the minimal state coordinates and of the input elements the
        solver may change. Default: all states, no inputs (the equilibrium
        state for a fixed input).
    constraints:
        Optional ``f(x, u) -> array`` of extra quantities that must also be
        zero (airspeed minus a target, say). ``x`` is the ambient state and
        ``u`` the input vector (``None`` for no input).
    tol:
        Converged when every residual is below ``tol`` in magnitude.

    Raises
    ------
    TrimError
        If it does not converge (unless ``raise_on_failure=False``, in which
        case the best point found is returned with ``converged=False``).
    """
    x = _as_state(system, x_guess)
    space = _Space(system)
    inp = _Input(u_guess)
    n = space.n_min(x)

    if residual is None:
        mask = getattr(_hooks(system) or system, "trim_mask", None)
        residual = np.arange(n) if mask is None else np.asarray(mask, dtype=int)
    residual = np.atleast_1d(np.asarray(residual, dtype=int))
    fx = np.arange(n) if free_x is None else np.atleast_1d(np.asarray(free_x, dtype=int))
    fu = np.array([], dtype=int) if free_u is None else np.atleast_1d(np.asarray(free_u, dtype=int))
    if fx.size + fu.size == 0:
        raise ValueError("trim needs at least one free state or input.")
    if fx.size and (fx.min() < 0 or fx.max() >= n):
        raise ValueError(f"free_x indices must be in [0, {n}).")
    if fu.size and (inp.vec is None or fu.min() < 0 or fu.max() >= inp.size):
        raise ValueError("free_u indices need a matching u_guess.")
    if residual.size and (residual.min() < 0 or residual.max() >= n):
        raise ValueError(f"residual indices must be in [0, {n}).")

    u = None if inp.vec is None else inp.vec.copy()

    def evaluate(xv: np.ndarray, uv) -> np.ndarray:
        parts = [space.derivative(t, xv, xv, inp.build(uv))[residual]]
        if constraints is not None:
            parts.append(np.atleast_1d(np.asarray(constraints(xv, uv), dtype=float)).ravel())
        return np.concatenate(parts)

    def jacobian(xv: np.ndarray, uv) -> np.ndarray:
        cols = []
        for i in fx:
            h = eps
            d = np.zeros(n)
            d[i] = h
            cols.append((evaluate(space.retract(xv, d), uv) - evaluate(space.retract(xv, -d), uv)) / (2 * h))
        for j in fu:
            h = eps * max(1.0, abs(uv[j]))
            up, um = uv.copy(), uv.copy()
            up[j] += h
            um[j] -= h
            cols.append((evaluate(xv, up) - evaluate(xv, um)) / (2 * h))
        return np.column_stack(cols)

    r = evaluate(x, u)
    iterations = 0
    while iterations < max_iter and np.max(np.abs(r), initial=0.0) > tol:
        iterations += 1
        J = jacobian(x, u)
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        norm0 = float(np.linalg.norm(r))
        alpha, improved = 1.0, False
        while alpha > 1e-4:
            dx = np.zeros(n)
            dx[fx] = alpha * step[: fx.size]
            x_new = space.retract(x, dx)
            u_new = None if u is None else u.copy()
            if fu.size:
                u_new[fu] = u[fu] + alpha * step[fx.size:]
            r_new = evaluate(x_new, u_new)
            if np.all(np.isfinite(r_new)) and np.linalg.norm(r_new) < norm0 * (1.0 - 1e-4 * alpha):
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
        x, u, r = x_new, u_new, r_new

    norm = float(np.max(np.abs(r), initial=0.0))
    converged = norm <= tol
    if not converged and raise_on_failure:
        raise TrimError(
            f"trim did not converge after {iterations} iterations "
            f"(largest residual {norm:.3g}, tolerance {tol:.3g})."
        )
    return TrimResult(x=x, u=u, residual=r, residual_norm=norm, iterations=iterations, converged=converged)
