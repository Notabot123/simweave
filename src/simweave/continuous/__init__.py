"""Continuous-time dynamics: state-space solver, plug-in systems, hybrid wrapper."""

from simweave.continuous.solver import (
    DynamicSystem,
    SupportsDynamics,
    Controller,
    SimulationResult,
    simulate,
    ContinuousProcess,
)
from simweave.continuous.analysis import (
    Linearization,
    Mode,
    TrimError,
    TrimResult,
    linearize,
    trim,
)
from simweave.continuous.control import (
    PIDController,
    SkyhookDamper,
    GroundhookDamper,
    HybridActiveDamper,
    SemiActiveWrapper,
)
from simweave.continuous.systems import (
    MassSpringDamper,
    SimplePendulum,
    QuarterCarModel,
    HalfCarModel,
    RollCarModel,
    FullCarModel,
    SeriesRLC,
    ThermalRC,
    TwoMassThermal,
)

__all__ = [
    "DynamicSystem",
    "SupportsDynamics",
    "Controller",
    "SimulationResult",
    "simulate",
    "ContinuousProcess",
    "linearize",
    "trim",
    "Linearization",
    "Mode",
    "TrimResult",
    "TrimError",
    "PIDController",
    "SkyhookDamper",
    "GroundhookDamper",
    "HybridActiveDamper",
    "SemiActiveWrapper",
    "MassSpringDamper",
    "SimplePendulum",
    "QuarterCarModel",
    "HalfCarModel",
    "RollCarModel",
    "FullCarModel",
    "SeriesRLC",
    "ThermalRC",
    "TwoMassThermal",
]
