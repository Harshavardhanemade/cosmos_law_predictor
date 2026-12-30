# Cosmos Law Predictor

A lightweight, pure-Python implementation of **Cosmos Law Predictor** for fast scientific equation discovery on **Streamlit** (no Julia/PySR required).

## Features
- **Track A (Algebraic Discovery):** Sparse symbolic basis regression (STLSQ / Ridge) over polynomial, trigonometric, exponential, and rational basis functions with SymPy simplification and Pareto selection.
- **Track B (ODE Discovery):** Weak-form integral sparse regression (`dx/dt = f(x)`) robust to measurement noise.
- **Built-in Presets & CSV Upload:** Test immediately with built-in physics laws (`Quadratic`, `Kinetic Energy`, `Newton Cooling`, `Harmonic Oscillator`) or upload any `.csv` file.
- **Instant Execution:** Runs in `< 1s` locally or on Streamlit Community Cloud.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud
1. Push this repository (`cosmos-law-predictor`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repo, and set **Main file path** to `streamlit_app.py`.
