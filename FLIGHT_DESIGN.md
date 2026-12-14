# Flight dynamics design plan (`simweave.flight`)

Status: phase 1 (sections 1-12) shipped in 0.9.0; phase 2 is planned in the addendum (sections 13-21). Written against `main` at 0.8.2.
Target release: 0.9.0 (new public subpackage, additive, no breaking changes).

## 1. Goal

Simulate a quadcopter flying a mission end to end: take off, hold, fly a
figure-8, hold, land. The result is a time series that can replace the
hard-coded path in the EdgeWeave 3D drone demo
(`workflow_app_learn/.../user_blocks/drone_flight_nodes.py`), which already
emits `time, x, y, z, roll, pitch, yaw` "so it can be swapped for a true
simulated quadrotor later". Keep the design extensible to general flight
dynamics, but do not build the general framework before a second vehicle
exists (section 9).

## 2. Feasibility summary

High. The existing pieces cover most of the plumbing:

| Need | Already in SimWeave | Gap |
|---|---|---|
| ODE integration | `DynamicSystem`, fixed-step `simulate()` (euler/rk4) | No state-feedback controller hook, no post-step hook |
| Plant model | pattern in `continuous/systems/*` | Write `Quadrotor` (new) |
| Control | `PIDController` (scalar) | No output limits, anti-windup, or derivative-on-measurement |
| Faults | `FaultInjector` perturbs named scalar params | Needs per-motor scalar params to hit one rotor |
| Monte Carlo | `run_monte_carlo` (process pool, seeded) | None; scenario callable must be picklable |
| Hybrid DES | `ContinuousProcess`, `Service`, `ArrivalGenerator` | None for a first demo |
| Plotting | `simweave.viz`, lazy plotly import | New 3D trajectory plot |

Only numpy is needed for the core. scipy stays optional (splines only).

## 3. Findings that shape the design

1. **`simulate()` cannot do closed-loop control.** It resolves inputs with
   `inputs(t)`, time only (`continuous/solver.py`, `_resolve_inputs`). A
   controller needs the state.
2. **The existing workaround is unsound for stateful controllers.**
   `ThermalRC.derivatives` calls `self.controller(T, dt)` with a hard-coded
   `dt = 1e-3` (`continuous/systems/thermal.py:78`), and `PIDController`
   mutates its integral and previous error on every call. RK4 evaluates
   `derivatives` four times per step, so the integral advances four times per
   step by the wrong dt. Do not copy this pattern. (Side finding: demo 20 and
   any user of `ThermalRC(controller=...)` are affected; fixing it is a
   separate small PR, see PR 1.)
3. **Real flight controllers are sampled-data.** The controller runs at a fixed
   rate (100-500 Hz) and holds its output (zero-order hold) between ticks while
   the plant integrates continuously. The solver should model that directly.
4. **EdgeWeave already solved the geometry.** The drone node derives roll,
   pitch and yaw from the acceleration needed (differential flatness: thrust
   vector `T = a + g*up`). The same math drives the attitude setpoint in the
   cascaded controller, and doubles as a consistency check.

## 4. Package layout

```
src/simweave/flight/
  __init__.py        # public re-exports, numpy-only import
  frames.py          # rotation matrices, euler<->quaternion, wrap_angle
  params.py          # QuadrotorParams dataclass (+ unit-aware construction)
  quadrotor.py       # Quadrotor(DynamicSystem)
  mixer.py           # X-config allocation matrix: (T, tau) <-> 4 rotor thrusts
  wind.py            # Wind models: constant, gust (1-cos), seeded turbulence
  control.py         # CascadedController (position->velocity->attitude->rate)
  trajectory.py      # Figure8, quintic segments, Mission (takeoff/hover/.../land)
  results.py         # FlightResult: frame/dict export, metrics, viewer adapter
src/simweave/viz/flight.py   # plot_trajectory_3d, plot_flight_summary (lazy plotly)
```

`import simweave.flight` must work on a base install (numpy only), guarded by
a test in the style of `tests/test_base_install_imports.py`. Plotly is imported
lazily inside the plot functions (see the 0.8.2 changelog).

## 5. Plant model: `Quadrotor`

- **World frame:** Z up (ENU-like). **Body frame:** x forward, y left, z up.
  ZYX Euler angles (yaw, pitch, roll). The EdgeWeave viewer is Y-up, so the
  viewer mapping is an adapter on `FlightResult`, not baked into the physics.
- **State (16):** `x y z vx vy vz roll pitch yaw p q r f1 f2 f3 f4`, where
  `f1..f4` are the actual rotor thrusts (first-order motor lag with time
  constant `motor_tau`). `STATE_UNITS` maps the labels to the existing unit
  classes so `wrap_states` works.
- **Input (4):** commanded rotor thrusts in newtons (what a mixer outputs).
  Optional external wind through a `Wind` model, not through `inputs`.
- **Equations:**
  - translation: `m*a = R(roll,pitch,yaw) @ [0,0,sum(f)] - m*g*z_hat - drag`
    with linear (optionally plus quadratic) drag on airspeed `v - wind`.
  - rotation: `I*omega_dot = tau - omega x (I*omega)`, where `tau` comes from
    the allocation matrix (arm length, rotor torque-to-thrust ratio) and
    Euler rates follow from the standard kinematic map.
  - motors: `f_dot = (f_cmd - f) / motor_tau`, saturated to `[0, f_max]` at the
    command.
- **Ground contact:** a `post_step` rule clamps `z >= 0` and kills downward
  velocity and body rates when landed/disarmed (section 6).
- **Euler limitation:** the kinematic map is singular at pitch = +/-90 degrees.
  That is fine for a tilt-limited mission (limit about 35 degrees) and is
  documented. Aerobatics (flips) would need quaternions; that arrives with the
  phase 2 6-DOF base (section 9) and is out of scope now.
- **Default parameters** (a roughly 1.2 kg sport quad; to be validated in the
  hover test, not tuned to look good): `m=1.2`, `Ixx=Iyy~0.012`, `Izz~0.022`
  kg m^2, arm `0.17 m`, `f_max~7 N` per rotor (thrust-to-weight about 2.4),
  torque/thrust ratio about `0.016 m`, `motor_tau=0.03 s`, linear drag
  about `0.1 N s/m`.
- **Fault hooks:** expose scalars `motor_eff_1..4` (default 1.0) scaling each
  rotor's thrust, so `FaultInjector` with a `ParameterFault` can degrade one
  motor over time. This needs no change to `faults/`.

## 6. Solver changes (the one core edit)

Two small, backward-compatible additions to `continuous/solver.py`:

1. **Sampled-data controller.**
   `simulate(system, t_span, dt, ..., controller=None, control_dt=None)`.
   A `Controller` protocol: `reset()` and `update(t, state, dt_c) -> ndarray`.
   Every `control_dt` (a whole multiple of `dt`, validated) the loop calls
   `update` once and holds the result across the RK4 sub-evaluations by passing
   a held-value function as `inputs`. Held values are logged in
   `result.inputs`. `ContinuousProcess` gets the same option so hybrid DES runs
   work. With `controller=None` behaviour is byte-identical to today.
2. **`post_step(state) -> state` hook** (optional method on the system),
   called after each accepted step. Used for ground contact now and for
   quaternion renormalisation later. Absent method means no change.

`PIDController` gets backward-compatible keyword options: `output_limits`,
anti-windup (clamp or back-calculation), `derivative_on_measurement`, optional
derivative low-pass `tau_d`. Default arguments reproduce current output.

## 7. Control and trajectories

**Cascaded controller** (`flight/control.py`), single `control_dt` (default
250 Hz) with an optional divider so outer loops run slower:

```
reference (pos, vel, acc, yaw)
  -> position P  -> velocity setpoint (speed-limited)
  -> velocity PID (+ reference acceleration feedforward) -> desired accel a
  -> thrust vector T = m(a + g*z_hat): collective = |T|, body-z target = T/|T|
     (tilt-limited; same flatness geometry as the EdgeWeave node)
  -> attitude P -> body-rate setpoint
  -> rate PID -> body torques
  -> mixer -> 4 rotor thrusts (desaturate: preserve attitude torques over
     collective thrust when clipping)
```

Gains come from sensible defaults scaled by mass and inertia, overridable by
the user. All loops use the upgraded PID so anti-windup works through
saturation.

**Trajectories** (`flight/trajectory.py`) share one protocol:
`ref(t) -> (pos, vel, acc, yaw)`.

- `Figure8(a, b, z0, period)`: `x = a sin(wt)`, `y = (b/2) sin(2wt)`, optional
  altitude oscillation, analytic derivatives (same shape as the EdgeWeave
  default path). Yaw modes: fixed, or face velocity (hold the last yaw when
  speed is near zero).
- `quintic(state0, state1, T)`: minimum-jerk segment with position, velocity
  and acceleration boundary conditions on each axis. This is the glue that lets
  hover (zero velocity) blend into the figure-8 (non-zero velocity) smoothly.
- `Mission([...])`: sequence of `Takeoff(height)`, `Hover(T)`, `Fly(Figure8,
  laps)`, `Land(rate)`. Landing descends with a limited final rate and then
  disarms, so the ground-contact rule triggers. Segment joins are
  continuous in position, velocity and acceleration.
- Stretch: `WaypointTrajectory` (C2 spline, scipy optional) as a port of the
  EdgeWeave node, so arbitrary waypoint lists also fly under physics.

## 8. Results, metrics, integrations

- `FlightResult` wraps `SimulationResult` plus the reference. Exports a dict of
  arrays (and a pandas DataFrame when pandas is installed; pandas is not a
  base dependency) with columns `time, x, y, z, roll, pitch, yaw` first, then
  velocities, rates, rotor thrusts. `to_viewer(y_up=True)` does the axis and
  angle-convention mapping for EdgeWeave.
- Metrics: RMS and max position error vs reference, max tilt, fraction of time
  any rotor is saturated, ideal-rotor energy (momentum theory, with figure of
  merit) in Wh, touchdown speed and lateral landing error.
- **Plots:** `plot_trajectory_3d(result, reference=None)` and
  `plot_flight_summary(result)` (error, tilt, rotor thrusts), themed like the
  other viz helpers.
- **Faults:** one-rotor degradation demo with `FaultInjector`; the controller
  compensates until a rotor saturates, then yaw/altitude drift. This is a
  realistic predictive-maintenance story linking to the existing blog.
- **Monte Carlo:** `run_monte_carlo` over random wind and payload mass,
  returning tracking RMS and landing dispersion. The scenario must be a
  module-level function so the process pool can pickle it.
- **Hybrid DES (stretch):** drone delivery. Orders arrive via
  `ArrivalGenerator`; a `Service` stage uses mission duration and battery
  energy from the flight sim (looked up from a pre-run payload/distance sweep)
  as service and recharge time.

## 9. Broader flight dynamics (phase 2; superseded by sections 13-21)

Recommended order: ship the quadrotor first, then generalise from real code.

- `RigidBody6DOF` base with quaternion attitude (using the `post_step`
  renormalisation hook), and a `ForceModel` protocol (gravity, propulsion,
  aero) summed into force and moment.
- ISA atmosphere (`density(h)`), wind/turbulence (Dryden, seeded).
- Fixed-wing small-UAV model with linear aerodynamic coefficients.
- `trim()` and `linearize()` (numerical Jacobian, eigenvalues) as generic
  continuous-systems tools; useful well beyond flight.

Why defer: an abstraction drawn from a single vehicle is usually wrong. The
`frames.py` helpers (rotations, euler/quaternion) are written in phase 1 so
phase 2 reuses them.

## 10. Test strategy

- **frames/mixer:** rotation matrices orthonormal, euler/quaternion round trip,
  mixer matrix invertible, `thrusts -> (T, tau) -> thrusts` identity.
- **Plant physics (no controller):** free fall matches `z = -g t^2/2` (RK4 is
  exact for this); hover thrust `m g / 4` per rotor holds `z` constant to
  numerical tolerance; yaw torque gives `r_dot = tau / Izz`; constant drag
  reaches the analytic terminal velocity.
- **Solver hook:** a P controller on a first-order plant under ZOH matches the
  analytic discrete-time solution; `controller=None` leaves all existing tests
  untouched; `post_step` is called once per step; `control_dt` not a multiple
  of `dt` raises.
- **PID:** limits clamp, anti-windup stops integrator growth during
  saturation, defaults reproduce the old output.
- **Closed loop:** hover from a 1 m offset converges with bounded overshoot;
  figure-8 tracking RMS below a threshold fixed after the first measured run;
  constant 5 m/s wind steady-state error near zero (integral action);
  takeoff reaches height; landing touches down below a speed limit; saturation
  never produces NaN.
- **Determinism:** seeded wind gives identical results across runs.
- **Faults:** one-rotor degradation increases tracking error monotonically
  with severity.
- **Base-install import guard** for `simweave.flight`.
- **Performance spike first:** a pure-Python RK4 loop at `dt = 2-5 ms` for a
  60 s mission is tens of thousands of small numpy calls. Measure before
  committing to defaults, and keep `derivatives` allocation-light. Monte Carlo
  of hundreds of missions depends on this number, and I have not measured it.
- **EdgeWeave consistency (manual / demo, not CI):** fly the node's default
  figure-8 and compare simulated roll/pitch against the node's flatness
  attitudes.

## 11. Delivery plan (one PR each, in order)

1. **Solver and PID:** `controller=`/`control_dt` and `post_step` in `simulate`
   and `ContinuousProcess`; PID upgrades; tests. Optionally move `ThermalRC`
   onto the new hook (fixes finding 2) or file that fix separately.
2. **Flight core:** `frames`, `params`, `Quadrotor`, `mixer`, `wind`, plant
   physics tests, base-install guard. Includes the performance spike.
3. **Control and missions:** `CascadedController`, trajectories, `Mission`,
   `FlightResult`, closed-loop tests, demo 27 (take off, figure-8, land).
4. **Viz and integrations:** 3D plots, wind Monte Carlo demo 28, motor fault
   demo 29, packaging/extras check.
5. **Docs and release:** `docs/modules/flight.md` and `mkdocs.yml` nav,
   `SIMWEAVE_API.md`, `claude_skill/SKILL.md`, a blog post
   (`blog-writer` skill) with a companion notebook (`companion-notebooks`
   skill), CHANGELOG, release 0.9.0.
6. **Later:** EdgeWeave "Quadrotor Simulation" node in the EdgeWeave repo
   (same output columns as the Drone Flight Path node, run in the worker
   subprocess); then phase 2.

## 12. Decisions (agreed with the user)

1. **Coordinates:** Z-up world; `FlightResult.to_viewer()` adapts to the Y-up
   EdgeWeave viewer.
2. **Solver edit:** `controller=`/`control_dt` and `post_step` go into the
   public `simulate()` and `ContinuousProcess`.
3. **Attitude:** Euler angles with a tilt limit in v1; quaternions arrive with
   phase 2.
4. **Phase 2:** fixed-wing / 6-DOF base after 0.9.0, in a follow-up release.
5. **Realism:** first-order motor lag and an ideal-rotor energy model are in v1.
6. **ThermalRC PID fix:** a separate PR after PR 1, with a changelog entry
   (demo 20 output will change).
7. **Demo numbers:** flight takes 27-29; the copula plan starts at 30.

---

# Addendum: phase 2 (6-DOF base and fixed-wing), target 0.11.0

Status: **plan only.** Written 2026-12-14 against `main` at 0.10.1. Phase 1
(sections 1-12) shipped in 0.9.0. This addendum replaces the bullet list in
section 9. Target release 0.11.0; items marked "0.12" are provisional.

## 13. Goal and non-goals

**Goal.** A second vehicle (a fixed-wing small UAV) flown end to end under a
closed-loop autopilot, on a shared quaternion 6-DOF base that the quadrotor now
also uses. Along the way ship the generic tools phase 2 needs and that other
`continuous` systems benefit from: `trim()`, `linearize()`, an ISA atmosphere
and seeded Dryden turbulence.

**Non-goals for 0.11:** automatic takeoff or landing of the fixed-wing (flare
logic is its own project), nonlinear or tabulated aerodynamics, flexible
structures, rotor flapping or gyroscopics, helicopters, VTOL transition, a
kinematics-only layer (section 20), and the EdgeWeave nodes (separate repo).

**Why now.** Section 9 deferred the abstraction until a second vehicle existed,
because a base class drawn from one vehicle is usually wrong. The fixed-wing is
that second vehicle, so the base is designed from both at once: the quadrotor
(rotor forces, no aero) and the aircraft (aero forces, a propeller) are the two
poles it must cover. If a design choice below only suits one of them, it is
wrong.

## 14. Package layout (additions)

```
src/simweave/flight/
  frames.py        # extend: quaternion multiply/conjugate/rotate/integrate, dcm<->quat
  rigid_body.py    # RigidBody6DOF(DynamicSystem), Environment, ForceModel protocol
  forces.py        # Gravity (in base), RotorForces, LinearAero, Propeller, LinearDrag
  atmosphere.py    # ISA, Atmosphere(delta_T=...) -> T, p, rho, a
  wind.py          # extend: DrydenTurbulence (seeded), still a pure f(t, pos)
  fixedwing.py     # FixedWingParams, FixedWing(RigidBody6DOF)
  autopilot.py     # AutopilotGains, FixedWingAutopilot (Controller)
  waypoints.py     # StraightLine / Orbit path followers, FixedWingMission
src/simweave/continuous/
  analysis.py      # trim(), linearize(), Linearization   (generic, any DynamicSystem)
```

`import simweave.flight` stays numpy-only (base-install guard test extended).
`trim`/`linearize` live in `continuous` because they act on any `DynamicSystem`
(the suspension and thermal models gain eigenvalue analysis for free); `flight`
re-exports them. scipy stays optional and nothing in 0.11 requires it.

## 15. `RigidBody6DOF` and the quaternion state

**State (13 + extras).**

```
x y z   vx vy vz   qw qx qy qz   p q r   [subclass states appended]
```

Position and velocity in the world frame (Z up, as in section 5), attitude as a
unit quaternion `[w, x, y, z]` mapping body to world (the convention already in
`frames.py`), body rates in the body frame. Subclasses append actuator states
(rotor thrusts `f1..f4`, control-surface deflections). Velocity stays in the
world frame, not body axes: the quadrotor's drag and ground logic are simplest
there, and the fixed-wing gets body-axis airspeed, `alpha` and `beta` from one
`R.T @ (v - wind)`. Euler angles are no longer state; `euler(state)` and the
`roll`/`pitch`/`yaw` result columns are derived.

**Equations.**

```
p_dot = v
v_dot = (R @ F_body)/m + g_vec             (gravity added once, in the base)
q_dot = 0.5 * q (x) [0, omega]
I omega_dot = M_body - omega x (I omega)
```

Inertia is a full 3x3 tensor (`Ixz` matters for fixed-wing; a diagonal triple is
accepted and expanded). Mass and inertia are plain instance attributes so
`FaultInjector` and payload perturbations keep working, as in phase 1.

**`ForceModel` protocol.**

```python
class ForceModel(Protocol):
    def force_moment(self, t, state, inputs, env) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame force (N) and moment (N m) about the centre of mass.
        Gravity excluded. Must be a pure function of its arguments."""
```

The base sums every model in `self.force_models`. `Environment(atmosphere,
wind, gravity)` is passed in so aero can read air density and the air-relative
velocity without owning them. `Pure function` is a hard rule: `derivatives` is
called four times per RK4 step (finding 2 in section 3), so a force model may
not carry mutable state. Anything with memory (actuator lag, turbulence filters)
is either a state in the vector or a pre-generated function of time.

**Hooks.** `post_step` renormalises the quaternion (and fixes the sign so
`qw >= 0`), then applies the subclass's ground contact. Renormalisation per
step, not inside `derivatives`, is the reason this hook exists. At the default
`dt` the drift per step is far below the integrator error; a test measures it
over a long run rather than assuming it.

**Manifold hooks for analysis.** The quaternion makes the state non-Euclidean
(4 numbers, 3 degrees of freedom), which would put a spurious zero eigenvalue
into every linearisation. The base therefore also provides optional
`retract(state, dx)` (apply a minimal-coordinate perturbation, attitude via a
small rotation vector) and `local(state, other)` (the inverse). `linearize()`
uses them when present and falls back to `x + dx` otherwise, so ordinary
systems are unaffected. The Jacobian of a 13-state body comes out 12 x 12.

## 16. Porting `Quadrotor` (the regression gate)

`Quadrotor` becomes `RigidBody6DOF` plus `RotorForces` (the existing thrust,
torque and motor-lag code) and `LinearDrag`. State grows from 16 to 17
(`q` replaces three Euler angles). This is the riskiest step, so it goes in
its own PR first and gates the rest:

- **Public surface unchanged:** `Quadrotor(...)` constructor, `hover_state`,
  `motor_eff_1..4`, `power()`, `Mixer`, `CascadedController`, `fly()`,
  `FlightResult.to_dict() / to_viewer() / metrics()` and their column names.
  Euler columns are derived from the quaternion. What changes is the internal
  state layout, which is documented as not public (changelog "Changed").
- **Controller:** the attitude loop already uses an SO(3) error, so it should
  need only index changes to read `q` instead of Euler angles. Verify, do not
  assume.
- **Equivalence test:** for a tilt-limited run, the quaternion model and the
  phase-1 Euler model agree. The phase-1 equations are kept as a private test
  reference (a small Euler integrator inside `tests/`, not shipped). Tolerance
  fixed after the first measured run.
- **Regression:** demos 27-29 reproduce their metrics (RMS error, touchdown
  speed, landing dispersion, rotor-fault threshold) within tolerance. Results
  will not be bit-identical, since attitude integration changes, and the
  changelog says so.
- **New capability test:** a full 360-degree roll and a pitch past 90 degrees
  integrate without singularity and conserve angular momentum for a torque-free
  asymmetric body.
- **Performance gate:** wall time for the 60 s demo 27 mission must stay within
  an agreed factor of phase 1 (measure first; the quaternion form is a few more
  flops, but a generic force-sum loop adds Python overhead). If the base costs
  too much, the `Quadrotor` hot path may inline its forces; the protocol stays.

## 17. Atmosphere, wind and turbulence

- **`Atmosphere`:** International Standard Atmosphere, geometric altitude in,
  `T, p, rho, a` out, with an optional temperature offset `delta_T` for
  non-standard days. Layers to 20 km (gradient to 11 km, isothermal 11-20 km);
  above that raises `ValueError`. Tested against published table values
  (sea level 288.15 K, 101325 Pa, 1.225 kg/m^3; 11 km 216.65 K, about
  22632 Pa, about 0.3639 kg/m^3). Default `Environment` uses ISA, and the
  quadrotor's fixed `air_density` parameter becomes the sea-level default.
- **`DrydenTurbulence`:** MIL-F-8785C shaping filters for `u, v, w`, with light /
  moderate / severe presets or a user `sigma` and altitude. Like the existing
  `TurbulentWind` it draws its whole realisation at construction from a seeded
  generator and is then a pure, interpolated function of `t`, safe inside RK4.
  The documented limitation: the filters are frozen at a nominal airspeed and
  altitude given at construction (Taylor's hypothesis at the trim point), not
  re-evaluated along the flown path. That is the honest cost of the purity rule
  and is fine for handling-quality and Monte Carlo work.
- **Frames:** all wind stays world-frame `(t, position) -> ndarray(3)`, so
  phase 1 wind models work unchanged on the fixed-wing.

## 18. `trim()` and `linearize()`

```python
lin = linearize(system, x0, u0, t=0.0, eps=1e-6)   # central differences
lin.A, lin.B, lin.eigenvalues, lin.is_stable()
lin.modes()          # frequency, damping, time constant per eigenvalue / pair

x, u, info = trim(system, x_guess, u_guess,
                  residual=..., free_x=..., free_u=...)
```

- **`linearize`** returns a `Linearization` dataclass. It uses
  `retract`/`local` when the system provides them (section 15). It evaluates
  `derivatives` only, so it works on any `DynamicSystem`, including ones with
  `control_update` (which it bypasses; the open-loop plant is what is linearised).
  Step size is relative per state and documented. A central difference of a
  smooth model is checked in tests against a hand-derived `A`.
- **`trim`** drives selected derivative components to zero by adjusting a chosen
  subset of states and inputs: damped Gauss-Newton with a finite-difference
  Jacobian and backtracking line search, pure numpy. Position (and heading,
  where irrelevant) are excluded from the residual by default through a
  `trim_mask` the system may declare. It reports convergence, residual norm and
  iterations; non-convergence raises rather than returning a bad trim.
- **Convenience:** `FixedWing.trim_level(airspeed, altitude, gamma=0.0)` and
  `trim_turn(airspeed, altitude, bank)` call `trim` with the right free
  variables (angle of attack, elevator, throttle; plus bank and aileron/rudder
  for the turn). `Quadrotor.trim_hover()` is the one-line case.
- **Tests:** a spring-mass-damper and the quarter-car give known eigenvalues.
  The quadrotor hover linearisation shows the textbook structure (four
  integrator-like poles per translational/attitude chain; thrust-to-acceleration
  gain `1/m`). The fixed-wing trim shows lift equal to weight and the classic
  modes, which are the acceptance test for the aero (below).

## 19. `FixedWing` and its autopilot

**Model.** `FixedWingParams` holds mass, inertia tensor, wing area, span, mean
chord, and linear stability-derivative coefficients (a `LinearAero` model, in
the Beard and McLain "Small Unmanned Aircraft" form): `CL0, CLa, CLq, CLde`,
`CD0` with induced drag `k*CL^2`, `CY_b, CY_p, CY_r, CY_da, CY_dr`,
`Cl_b, Cl_p, Cl_r, Cl_da, Cl_dr`, `Cm0, Cma, Cmq, Cmde`,
`Cn_b, Cn_p, Cn_r, Cn_da, Cn_dr`. Forces and moments use dynamic pressure from
the atmosphere and air-relative velocity, with `alpha`, `beta` and airspeed
from the body-axis relative velocity. A smooth blended stall (sigmoid lift
roll-off, as in the same reference) is included but off by default; the
documented envelope is the linear regime.

- **Inputs (4):** elevator, aileron, rudder (rad) and throttle (0-1).
- **Actuators:** first-order lag states with rate and deflection limits applied
  at the command, same pattern as the rotors, so every vehicle has the same
  "command in, lagged actuator state" shape.
- **`Propeller`:** thrust from throttle and airspeed with a simple linear
  fall-off, `T = delta_t * T_static * max(0, 1 - V / V_zero)`. Deliberately
  crude; it is a seam where a better motor/propeller model drops in later.
- **Default aircraft:** a small UAV with published, citable coefficients
  (an Aerosonde-class vehicle, the usual textbook choice). Record the source
  and units in `params.py` and validate by trim and mode checks, not by tuning
  to look right.
- **Ground:** no ground model beyond a hard floor at `z = 0` that ends the run
  (touching down is a mission failure here, not a phase). Takeoff and landing
  are non-goals.

**Acceptance tests for the aero** (these decide whether the model is right,
and are written before the autopilot):

- level-flight trim exists at the design airspeed with lift = weight and thrust
  = drag;
- open-loop eigenvalues show a short-period pair, a lightly damped phugoid, a
  stable roll subsidence, a Dutch roll pair and a slow spiral, in the textbook
  frequency and damping bands for the chosen aircraft;
- an elevator step produces the right sign and a sensible magnitude of
  pitch-rate and normal-acceleration response; sideslip produces a restoring
  roll and yaw moment;
- energy: with thrust off and no drag the model glides without gaining energy.

**Autopilot** (`FixedWingAutopilot`, a `Controller`, sampled at `control_dt`),
successive loop closure on the textbook structure, reusing `PIDController`:

```
course error      -> roll command   -> aileron   (roll rate damping inside)
airspeed error    -> throttle (PI)
altitude error    -> pitch command  -> elevator  (pitch rate damping inside)
sideslip          -> rudder (yaw damper)
```

Gains come from the linearised model where possible, overridable through
`AutopilotGains`, same pattern as `ControllerGains`.

**Guidance and missions.** `waypoints.py` has a straight-line path follower and
a loiter orbit (vector-field guidance), and `FixedWingMission` chains
`Climb(altitude)`, `Fly(waypoints)`, `Loiter(centre, radius, duration)`. It
sets course, altitude and airspeed targets for the autopilot, with the
cross-track error as a metric. `fly()` is generalised from "a Quadrotor and a
`ref(t)`" to "a vehicle that can build its own controller": the vehicle exposes
`make_controller(mission, gains)`, and the existing quadrotor call signature
keeps working unchanged. `FlightResult` already has the columns a fixed-wing
needs (position, Euler, rates); fixed-wing adds airspeed, `alpha`, `beta`,
control deflections and throttle. `to_viewer()` is unchanged.

## 20. Release plan and 0.12

**0.11.0, one PR each, in order.**

1. **6-DOF base and quadrotor port** (sections 15-16): `frames` extensions,
   `RigidBody6DOF`, `ForceModel`, `Quadrotor` onto the base, equivalence and
   regression tests, performance measurement. Nothing else merges until this
   passes.
2. **`trim()` / `linearize()`** (section 18) with the generic-system tests and
   `Quadrotor.trim_hover()`.
3. **ISA atmosphere and Dryden turbulence** (section 17).
4. **`FixedWing` plant** (section 19, model and acceptance tests, no autopilot).
5. **Autopilot, guidance and missions**, `fly()` generalisation, `FlightResult`
   additions, 3D/summary plot support for airspeed and deflections.
6. **Demos and docs:** demo 32 (fixed-wing waypoint mission in turbulence),
   demo 33 (modes: trim and eigenvalues, with a pole map plot), demo 34
   (turbulence Monte Carlo, altitude and cross-track error). `docs/modules/
   flight.md` split into quadrotor and fixed-wing sections, `SIMWEAVE_API.md`,
   `claude_skill/SKILL.md`, a blog post (`blog-writer`) and companion notebook
   (`companion-notebooks`), CHANGELOG, release 0.11.0.

**Compatibility.** Additive except the documented quadrotor state layout
(16 to 17). Public columns, constructors and `fly()` calls are unchanged.

**Risks, in order.** (1) Quadrotor port performance and equivalence, which
the gate in section 16 is there to catch early. (2) Aero coefficient
provenance: wrong-sign derivatives produce plausible-looking nonsense, hence
acceptance tests before the autopilot. (3) Autopilot tuning on a lightly damped
plant: gains from the linearisation, not trial and error. (4) Scope creep
toward landing and nonlinear aero, which are explicit non-goals.

**0.12 (provisional).**

- Remove `ThermalRC(controller=...)`, deprecated in 0.10.0.
- A small **kinematics layer** (`simweave.kinematics` or `simweave.spatial`
  extension): unicycle and bicycle models, Dubins and clothoid-free waypoint
  paths, coordinated-turn motion, path-following helpers shared by the
  fixed-wing guidance and the `agents`/`roads` vehicles. Designed once
  0.11's guidance code shows what is actually reusable, in line with the same
  "second user first" rule that shaped this release.
- Candidates, not commitments: fixed-wing takeoff/landing, nonlinear
  aerodynamics tables, an LQR helper on top of `linearize()`, a VTOL or
  helicopter vehicle on the base.
- **EdgeWeave** (separate repo, can run in parallel with 0.11): "Quadrotor
  Simulation" and "Fixed-Wing Simulation" nodes emitting the existing
  `time, x, y, z, roll, pitch, yaw` columns plus extras.

## 21. Decisions (confirmed 2026-12-14, as proposed)

1. **Velocity frame:** world frame in the state (proposed), body-axis the
   alternative. World keeps the quadrotor port small; body-axis is textbook for
   aircraft. Either way aero reads body-axis airspeed through `R.T`.
2. **State layout break:** accept 16 to 17 for `Quadrotor` with derived Euler
   columns (proposed), or keep Euler states and use quaternions only inside
   the new base. Proposed is cleaner and is what unlocks aerobatics.
3. **Aero source:** Aerosonde-class coefficients from Beard and McLain
   (proposed), or a different reference airframe.
4. **Dryden frozen-airspeed limitation** (section 17) accepted, rather than
   coupling turbulence state into the vehicle.
5. **Demo numbers:** 32-34 for flight phase 2 (demos 30-31 are copulas).
