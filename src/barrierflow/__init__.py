"""Auditable numerical fidelity control for classical Hamiltonian trajectories."""
from .engine import DoubleWell, Controller, Result, ResolutionError, simulate, reference

__all__ = ["DoubleWell", "Controller", "Result", "ResolutionError", "simulate", "reference"]
