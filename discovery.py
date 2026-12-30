"""Lightweight symbolic basis regression and weak-form ODE discovery."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
import sympy as sp


@dataclass
class CandidateEquation:
    """Discovered candidate equation with complexity and error metrics."""

    expression: str
    latex: str
    complexity: int
    val_rmse: float
    test_rmse: float


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _build_symbolic_library(
    X: np.ndarray,
    feature_names: List[str],
    operators: List[str],
) -> Tuple[np.ndarray, List[sp.Expr], List[int]]:
    """Build candidate basis matrix and corresponding SymPy expressions."""
    n_samples, n_features = X.shape
    cols: List[np.ndarray] = [np.ones(n_samples)]
    exprs: List[sp.Expr] = [sp.Integer(1)]
    complexities: List[int] = [1]

    syms = [sp.Symbol(name) for name in feature_names]

    # Linear terms
    for j in range(n_features):
        cols.append(X[:, j])
        exprs.append(syms[j])
        complexities.append(1)

    # Quadratic & pairwise interaction terms
    if "square" in operators:
        for j in range(n_features):
            cols.append(X[:, j] ** 2)
            exprs.append(syms[j] ** 2)
            complexities.append(2)
        for i in range(n_features):
            for j in range(i + 1, n_features):
                cols.append(X[:, i] * X[:, j])
                exprs.append(syms[i] * syms[j])
                complexities.append(3)
        # x_i * x_j^2 for laws like 0.5 * m * v^2
        if n_features >= 2:
            for i in range(n_features):
                for j in range(n_features):
                    if i != j:
                        cols.append(X[:, i] * (X[:, j] ** 2))
                        exprs.append(syms[i] * (syms[j] ** 2))
                        complexities.append(4)

    if "sin" in operators:
        for j in range(n_features):
            cols.append(np.sin(X[:, j]))
            exprs.append(sp.sin(syms[j]))
            complexities.append(2)

    if "cos" in operators:
        for j in range(n_features):
            cols.append(np.cos(X[:, j]))
            exprs.append(sp.cos(syms[j]))
            complexities.append(2)

    if "exp" in operators:
        for j in range(n_features):
            clipped = np.clip(X[:, j], -20.0, 20.0)
            cols.append(np.exp(clipped))
            exprs.append(sp.exp(syms[j]))
            complexities.append(2)

    if "sqrt" in operators:
        for j in range(n_features):
            cols.append(np.sqrt(np.abs(X[:, j])))
            exprs.append(sp.sqrt(sp.Abs(syms[j])))
            complexities.append(2)

    return np.column_stack(cols), exprs, complexities


def _stlsq(Theta: np.ndarray, y: np.ndarray, threshold: float, alpha: float = 1e-4) -> np.ndarray:
    """Sequential Thresholded Least Squares for sparse coefficient recovery."""
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(Theta, y)
    w = model.coef_.copy()
    for _ in range(10):
        small = np.abs(w) < threshold
        w[small] = 0.0
        active = ~small
        if not np.any(active):
            break
        model.fit(Theta[:, active], y)
        w_new = np.zeros_like(w)
        w_new[active] = model.coef_
        w = w_new
    return w


def discover_algebraic_law(
    df: pd.DataFrame,
    target_col: str = "y",
    feature_cols: List[str] | None = None,
    operators: List[str] | None = None,
    seed: int = 42,
) -> Tuple[List[CandidateEquation], CandidateEquation]:
    """Discover a Pareto frontier of algebraic equations from tabular data."""
    clean_df = df.replace([np.inf, -np.inf], np.nan).dropna().copy()
    if feature_cols is None:
        feature_cols = [c for c in clean_df.columns if c != target_col]
    if operators is None:
        operators = ["square", "sin", "cos", "exp"]

    X = clean_df[feature_cols].to_numpy(dtype=float)
    y = clean_df[target_col].to_numpy(dtype=float)

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=seed)

    Theta_tr, exprs, base_comp = _build_symbolic_library(X_tr, feature_cols, operators)
    Theta_val, _, _ = _build_symbolic_library(X_val, feature_cols, operators)
    Theta_te, _, _ = _build_symbolic_library(X_te, feature_cols, operators)

    thresholds = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
    seen_exprs = set()
    candidates: List[CandidateEquation] = []

    for thr in thresholds:
        w = _stlsq(Theta_tr, y_tr, threshold=thr)
        active = np.where(np.abs(w) > 1e-6)[0]
        if len(active) == 0:
            mean_val = float(np.mean(y_tr))
            sym_expr = sp.Float(round(mean_val, 4))
            val_rmse = _rmse(y_val, np.full_like(y_val, mean_val))
            test_rmse = _rmse(y_te, np.full_like(y_te, mean_val))
            comp = 1
        else:
            terms = [sp.Float(round(float(w[i]), 4)) * exprs[i] for i in active]
            sym_expr = sp.simplify(sum(terms))
            val_rmse = _rmse(y_val, Theta_val @ w)
            test_rmse = _rmse(y_te, Theta_te @ w)
            comp = int(sum(base_comp[i] for i in active) + max(len(active) - 1, 0))

        expr_str = str(sym_expr)
        if expr_str in seen_exprs:
            continue
        seen_exprs.add(expr_str)
        candidates.append(
            CandidateEquation(
                expression=expr_str,
                latex=sp.latex(sym_expr),
                complexity=comp,
                val_rmse=round(val_rmse, 6),
                test_rmse=round(test_rmse, 6),
            )
        )

    candidates.sort(key=lambda c: (c.val_rmse, c.complexity))
    # Select best trade-off: lowest val_rmse within 5% of min, preferring lower complexity
    min_rmse = candidates[0].val_rmse
    selected = min(
        (c for c in candidates if c.val_rmse <= min_rmse * 1.05 + 1e-6),
        key=lambda c: (c.complexity, c.val_rmse),
    )
    return sorted(candidates, key=lambda c: c.complexity), selected


def discover_ode_system(
    df: pd.DataFrame,
    time_col: str = "time",
    state_cols: List[str] | None = None,
    threshold: float = 0.1,
) -> Tuple[Dict[str, str], float]:
    """Discover a coupled polynomial ODE system using weak-form integral regression."""
    work_df = df.sort_values(time_col).reset_index(drop=True)
    if state_cols is None:
        state_cols = [c for c in work_df.columns if c not in (time_col, "trajectory_id")]

    t = work_df[time_col].to_numpy(dtype=float)
    X = work_df[state_cols].to_numpy(dtype=float)

    # Weak-form integration over overlapping windows using smooth bump test functions
    n_pts = len(t)
    win = max(12, n_pts // 10)
    stride = max(2, win // 3)

    Theta_all, exprs, _ = _build_symbolic_library(X, state_cols, operators=["square"])
    lhs_rows: List[np.ndarray] = []
    rhs_rows: List[np.ndarray] = []

    for start in range(0, n_pts - win, stride):
        end = start + win
        tw = t[start:end]
        tau = (tw - tw[0]) / max(tw[-1] - tw[0], 1e-9)
        phi = (tau ** 2) * ((1.0 - tau) ** 2)
        dphi_dt = (2 * tau * (1.0 - tau) ** 2 - 2 * (tau ** 2) * (1.0 - tau)) / max(tw[-1] - tw[0], 1e-9)

        # Integration by parts: int(phi * dx/dt) = -int(dphi/dt * x)
        lhs_rows.append(-np.trapezoid(X[start:end] * dphi_dt[:, None], tw, axis=0))
        rhs_rows.append(np.trapezoid(Theta_all[start:end] * phi[:, None], tw, axis=0))

    L = np.vstack(lhs_rows)
    R = np.vstack(rhs_rows)

    equations: Dict[str, str] = {}
    rmses: List[float] = []
    for k, name in enumerate(state_cols):
        w = _stlsq(R, L[:, k], threshold=threshold)
        rmses.append(_rmse(L[:, k], R @ w))
        active = np.where(np.abs(w) > 1e-6)[0]
        if len(active) == 0:
            equations[name] = "0"
        else:
            sym_expr = sp.simplify(sum(sp.Float(round(float(w[i]), 4)) * exprs[i] for i in active))
            equations[name] = str(sym_expr)

    return equations, round(float(np.mean(rmses)), 6)


def generate_sample_dataset(preset: str, noise_level: float = 0.02, seed: int = 42) -> pd.DataFrame:
    """Generate clean or noisy synthetic datasets for quick Streamlit testing."""
    rng = np.random.default_rng(seed)

    if preset == "Quadratic: y = 2x^2 + 3x + 1":
        x = rng.uniform(-3.0, 3.0, 200)
        y = 2.0 * x ** 2 + 3.0 * x + 1.0
        y += rng.normal(0.0, noise_level * np.std(y), size=len(x))
        return pd.DataFrame({"x": x, "y": y})

    if preset == "Kinetic Energy: y = 0.5*m*v^2":
        m = rng.uniform(0.5, 5.0, 200)
        v = rng.uniform(0.5, 5.0, 200)
        y = 0.5 * m * (v ** 2)
        y += rng.normal(0.0, noise_level * np.std(y), size=len(m))
        return pd.DataFrame({"m": m, "v": v, "y": y})

    if preset == "Damped Sine: y = exp(-0.3x)*sin(2x)":
        x = rng.uniform(0.0, 5.0, 200)
        y = np.exp(-0.3 * x) * np.sin(2.0 * x)
        y += rng.normal(0.0, noise_level * np.std(y), size=len(x))
        return pd.DataFrame({"x": x, "y": y})

    # Harmonic Oscillator ODE: dx/dt = v, dv/dt = -4x
    t_eval = np.linspace(0.0, 10.0, 250)
    sol = solve_ivp(lambda _t, s: [s[1], -4.0 * s[0]], (0.0, 10.0), [1.5, 0.0], t_eval=t_eval)
    x_obs = sol.y[0] + rng.normal(0.0, noise_level * np.std(sol.y[0]), size=len(t_eval))
    v_obs = sol.y[1] + rng.normal(0.0, noise_level * np.std(sol.y[1]), size=len(t_eval))
    return pd.DataFrame({"time": t_eval, "x": x_obs, "v": v_obs})
