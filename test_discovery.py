"""Unit tests for Cosmos Law Predictor algebraic and ODE discovery."""

from cosmos_law_predictor import (
    discover_algebraic_law,
    discover_ode_system,
    generate_sample_dataset,
)


def test_algebraic_quadratic_recovery():
    df = generate_sample_dataset("Quadratic: y = 2x^2 + 3x + 1", noise_level=0.01, seed=0)
    candidates, selected = discover_algebraic_law(df, target_col="y", feature_cols=["x"])
    assert len(candidates) >= 1
    assert selected.val_rmse < 0.5
    assert "x**2" in selected.expression


def test_algebraic_kinetic_energy_recovery():
    df = generate_sample_dataset("Kinetic Energy: y = 0.5*m*v^2", noise_level=0.01, seed=0)
    _, selected = discover_algebraic_law(df, target_col="y", feature_cols=["m", "v"])
    assert selected.val_rmse < 0.5
    assert "m" in selected.expression and "v**2" in selected.expression


def test_ode_oscillator_recovery():
    df = generate_sample_dataset("Harmonic Oscillator: dx/dt = v, dv/dt = -4x", noise_level=0.01, seed=0)
    eqs, weak_rmse = discover_ode_system(df, time_col="time", state_cols=["x", "v"], threshold=0.2)
    assert weak_rmse < 0.2
    assert "v" in eqs["x"]
    assert "x" in eqs["v"]
