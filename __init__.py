"""Cosmos Law Predictor: lightweight pure-Python scientific equation discovery."""

from .discovery import (
    CandidateEquation,
    discover_algebraic_law,
    discover_ode_system,
    generate_sample_dataset,
)

__all__ = [
    "CandidateEquation",
    "discover_algebraic_law",
    "discover_ode_system",
    "generate_sample_dataset",
]
