"""Cosmos Law Predictor — Fast Pure-Python Scientific Equation Discovery on Streamlit."""

import time
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp

from cosmos_law_predictor import (
    discover_algebraic_law,
    discover_ode_system,
    generate_sample_dataset,
)

st.set_page_config(
    page_title="Cosmos Law Predictor — Equation Discovery",
    page_icon="🔭",
    layout="wide",
)

st.title("🔭 Cosmos Law Predictor — Scientific Equation Discovery")
st.caption("Fast, pure-Python symbolic & weak-form ODE discovery for Streamlit")

with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Discovery Track", ["Algebraic Law: y = f(X)", "ODE System: dx/dt = F(x)"])
    noise_level = st.slider("Sample Noise Level", 0.0, 0.10, 0.02, 0.01)
    if mode.startswith("Algebraic"):
        operators = st.multiselect(
            "Allowed Basis Operators",
            ["square", "sin", "cos", "exp", "sqrt"],
            default=["square", "sin", "cos", "exp"],
        )
    else:
        ode_threshold = st.slider("ODE Sparsity Threshold", 0.02, 0.50, 0.10, 0.02)

source = st.radio("Data Source", ["Built-in Sample", "Upload CSV"], horizontal=True)

df: pd.DataFrame | None = None
if source == "Built-in Sample":
    if mode.startswith("Algebraic"):
        preset = st.selectbox(
            "Select Sample Law",
            [
                "Quadratic: y = 2x^2 + 3x + 1",
                "Kinetic Energy: y = 0.5*m*v^2",
                "Damped Sine: y = exp(-0.3x)*sin(2x)",
            ],
        )
    else:
        preset = st.selectbox("Select ODE System", ["Harmonic Oscillator: dx/dt = v, dv/dt = -4x"])
    df = generate_sample_dataset(preset, noise_level=noise_level)
else:
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)

if df is not None:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    if mode.startswith("Algebraic"):
        cols = list(df.columns)
        c1, c2 = st.columns(2)
        target_col = c1.selectbox("Target Column (y)", cols, index=len(cols) - 1)
        feature_cols = c2.multiselect(
            "Input Columns (X)",
            [c for c in cols if c != target_col],
            default=[c for c in cols if c != target_col],
        )
        if st.button("Discover Algebraic Law", type="primary") and feature_cols:
            t0 = time.perf_counter()
            candidates, selected = discover_algebraic_law(
                df, target_col=target_col, feature_cols=feature_cols, operators=operators
            )
            elapsed = time.perf_counter() - t0

            st.success(f"Discovered in {elapsed:.3f}s")
            st.latex(f"{target_col} = {selected.latex}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Complexity", selected.complexity)
            m2.metric("Validation RMSE", f"{selected.val_rmse:.5f}")
            m3.metric("Test RMSE", f"{selected.test_rmse:.5f}")

            cand_df = pd.DataFrame([
                {
                    "Expression": f"{target_col} = {c.expression}",
                    "Complexity": c.complexity,
                    "Val RMSE": c.val_rmse,
                    "Test RMSE": c.test_rmse,
                    "Selected": c.expression == selected.expression,
                }
                for c in candidates
            ])
            pareto = (
                alt.Chart(cand_df)
                .mark_circle(size=90)
                .encode(
                    x="Complexity:Q",
                    y="Val RMSE:Q",
                    color=alt.condition(alt.datum.Selected, alt.value("#e11d48"), alt.value("#2563eb")),
                    tooltip=["Expression", "Complexity", "Val RMSE", "Test RMSE"],
                )
                .properties(title="Pareto Frontier", height=280)
            )
            st.altair_chart(pareto, use_container_width=True)
            st.dataframe(cand_df, use_container_width=True)
    else:
        cols = list(df.columns)
        time_col = st.selectbox("Time Column", cols, index=0)
        state_cols = st.multiselect(
            "State Columns",
            [c for c in cols if c not in (time_col, "trajectory_id")],
            default=[c for c in cols if c not in (time_col, "trajectory_id")],
        )
        if st.button("Discover ODE System", type="primary") and state_cols:
            t0 = time.perf_counter()
            eqs, weak_rmse = discover_ode_system(
                df, time_col=time_col, state_cols=state_cols, threshold=ode_threshold
            )
            elapsed = time.perf_counter() - t0

            st.success(f"Discovered in {elapsed:.3f}s (Weak-Form RMSE: {weak_rmse:.5f})")
            for var, rhs in eqs.items():
                st.latex(f"\frac{{d{var}}}{{dt}} = {sp.latex(sp.sympify(rhs))}")

            traj_df = df.melt(id_vars=[time_col], value_vars=state_cols, var_name="State", value_name="Value")
            chart = (
                alt.Chart(traj_df)
                .mark_line()
                .encode(x=f"{time_col}:Q", y="Value:Q", color="State:N")
                .properties(title="Observed State Trajectories", height=280)
            )
            st.altair_chart(chart, use_container_width=True)
