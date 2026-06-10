"""
Pareto frontier experiment — Budget vs Expected Payment.

Extends "Incentivizing Quality Text Generation via Statistical Contracts"
(Saig, Einav, Talgam-Cohen, NeurIPS 2024).

Two methods are used to trace the same frontier:
  1. Scalarization sweep  : min  alpha*B + (1-alpha)*E[t]
  2. Epsilon-constraint   : min  max(t)  s.t.  E[t] <= epsilon

Both cost-aware and cost-robust variants are computed for every dataset.
Statistical test measures (FP, FN, R, rho, r_alpha) are recorded along the
frontier, together with the minimax blended test from the statistical side
and its distance from the contract-normalised test (psi_distance).

Usage:
    python3 pareto_experiment.py

All results land in  results/pareto/<dataset_tag>/
"""

import warnings
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_DIR    = Path(__file__).parent
RESULTS_DIR = REPO_DIR / "results" / "pareto"

# ---------------------------------------------------------------------------
# LP helpers — contract side
# ---------------------------------------------------------------------------

def _normalize(t: np.ndarray) -> np.ndarray:
    """Shift contract so its minimum is 0 (paper convention)."""
    t = np.asarray(t, dtype=float)
    t = t - t.min()
    return np.maximum(t, 0.0)


def _ic(F: np.ndarray, c: np.ndarray, t) -> "cp.Constraint":
    return (F[-1] - F[:-1]) @ t >= c[-1] - c[:-1]


def solve_scalarized(
    F: np.ndarray,
    c: np.ndarray,
    alpha: float,
    monotone: bool = False,
) -> "tuple[np.ndarray | None, float | None, float | None]":
    """
    Scalarized budget-payment LP:
        min_{t >= 0, B >= 0}  alpha*B + (1-alpha)*F_n@t
        s.t.  IC,  t <= B,  [monotone]
    Returns (t_normalized, budget, exp_pay) or (None, None, None).
    """
    _, m = F.shape
    t = cp.Variable(m)
    B = cp.Variable()
    constraints = [_ic(F, c, t), t >= 0, B >= 0, t <= B]
    if monotone:
        constraints.append(t[:-1] <= t[1:])
    prob = cp.Problem(
        cp.Minimize(alpha * B + (1.0 - alpha) * (F[-1] @ t)), constraints
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None:
        return None, None, None
    t_norm = _normalize(t.value)
    return t_norm, float(np.max(t_norm)), float(F[-1] @ t_norm)


def solve_epsilon_constraint(
    F: np.ndarray,
    c: np.ndarray,
    epsilon: float,
    monotone: bool = False,
) -> "tuple[np.ndarray | None, float | None, float | None]":
    """
    Epsilon-constraint: min max(t) s.t. IC, F_n@t <= epsilon, [monotone]
    Returns (t_normalized, budget, exp_pay) or (None, None, None).
    """
    _, m = F.shape
    t = cp.Variable(m)
    constraints = [_ic(F, c, t), t >= 0, F[-1] @ t <= epsilon]
    if monotone:
        constraints.append(t[:-1] <= t[1:])
    prob = cp.Problem(cp.Minimize(cp.max(t)), constraints)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None:
        return None, None, None
    t_norm = _normalize(t.value)
    return t_norm, float(np.max(t_norm)), float(F[-1] @ t_norm)


# ---------------------------------------------------------------------------
# Statistical measures
# ---------------------------------------------------------------------------

def statistical_measures(F: np.ndarray, t: np.ndarray) -> dict:
    """
    Normalize t as test  psi = t / ||t||_inf  then compute:
      FP, FN, TP, R = FP+FN, rho = FP/TP
    """
    t = np.asarray(t, dtype=float)
    max_t = np.max(t)
    if max_t < 1e-12:
        return dict(FP=np.nan, FN=np.nan, TP=np.nan, R=np.nan, rho=np.nan)
    psi = t / max_t
    FP  = float(np.max(F[:-1] @ psi))
    TP  = float(F[-1] @ psi)
    FN  = float(F[-1] @ (1.0 - psi))
    R   = FP + FN
    rho = FP / TP if TP > 1e-12 else np.nan
    return dict(FP=FP, FN=FN, TP=TP, R=R, rho=rho)


def blended_risk(alpha: float, R: float, TP: float) -> float:
    """
    Blended risk  r_alpha(psi) = (alpha + (1-alpha)*TP) / (1 - R).

    Recovers sum risk at alpha=1 and ratio risk (rho-related) at alpha=0.
    1 - R = TP - FP, so the formula equals (alpha + (1-alpha)*TP) / (TP - FP).
    Returns nan if denominator is near zero.
    """
    denom = 1.0 - R
    if abs(denom) < 1e-12:
        return np.nan
    return (alpha + (1.0 - alpha) * TP) / denom


# ---------------------------------------------------------------------------
# Minimax blended test — statistical side
# ---------------------------------------------------------------------------

def solve_minimax_blended_test(F: np.ndarray, alpha: float) -> dict:
    """
    Find the test psi* in [0,1]^m that minimises the blended risk r_alpha(psi).

    Uses the Charnes-Cooper substitution  x = psi * t_cc,  t_cc = 1/gap:

        min_{x >= 0, t_cc >= 0}  alpha * t_cc  +  (1-alpha) * F_n @ x
        s.t.  (F_n - F_k) @ x >= 1   for all k < n   [gap normalised to 1]
              x_j <= t_cc             for all j        [psi_j <= 1]

    Derivation: r_alpha = (alpha + (1-alpha)*TP) / (TP - FP).
    Setting x = psi * t_cc, t_cc = 1/(TP-FP):
      objective = alpha/gap + (1-alpha)*TP/gap = [alpha + (1-alpha)*TP] / gap = r_alpha.
    The constraint (F_n-F_k)@x >= 1 encodes gap*t_cc >= 1, i.e. gap >= 1/t_cc.

    At alpha=1 this reduces to the paper's sum-optimal test LP (maximise gap).
    At alpha=0 this minimises TP/gap = r_0.

    Returns dict with 'psi_test', 'r_alpha_minimax', and 'test_*' stat measures,
    or empty dict on failure/infeasibility.
    """
    n, m = F.shape
    x    = cp.Variable(m)
    t_cc = cp.Variable()

    constraints = [
        x >= 0,
        t_cc >= 0,
        x <= t_cc,
        *[(F[-1] - F[k]) @ x >= 1 for k in range(n - 1)],
    ]
    prob = cp.Problem(
        cp.Minimize(alpha * t_cc + (1.0 - alpha) * (F[-1] @ x)),
        constraints,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=cp.CLARABEL)

    if prob.status not in ("optimal", "optimal_inaccurate") or x.value is None:
        return {}

    t_val   = max(float(t_cc.value), 1e-12)
    psi_val = np.clip(x.value / t_val, 0.0, 1.0)
    r_val   = float(prob.value)

    sm = statistical_measures(F, psi_val)
    return {
        "psi_test":        psi_val,
        "r_alpha_minimax": r_val,
        **{f"test_{k}": v for k, v in sm.items()},
    }


def compute_minimax_cache(F: np.ndarray, alphas) -> dict:
    """Pre-compute minimax blended tests for all alpha values (F only, no costs)."""
    cache = {}
    for a in alphas:
        cache[float(a)] = solve_minimax_blended_test(F, float(a))
    return cache


# ---------------------------------------------------------------------------
# Sweep functions
# ---------------------------------------------------------------------------

ALPHAS = np.round(np.linspace(0.0, 1.0, 21), 10)   # 21 values: 0, 0.05, …, 1

# Fine-grained near alpha=0 for unconstrained case (reveals transition ~0.023)
ALPHAS_FINE_NEAR_ZERO = np.round(np.logspace(-3, np.log10(0.05), 50), 12)


def scalarization_sweep(
    F: np.ndarray,
    c: np.ndarray,
    monotone: bool = False,
    extra_alphas: np.ndarray = None,
    minimax_cache: dict = None,
) -> pd.DataFrame:
    """
    Scalarization sweep over alpha values.
    extra_alphas: additional alpha values to include (e.g. fine grid near 0).
    minimax_cache: pre-computed minimax blended tests keyed by float(alpha).
    """
    if extra_alphas is not None:
        all_alphas = np.unique(np.concatenate([ALPHAS, extra_alphas]))
    else:
        all_alphas = ALPHAS

    rows = []
    for alpha in all_alphas:
        t_val, budget, exp_pay = solve_scalarized(F, c, float(alpha), monotone=monotone)
        if t_val is None:
            print(f"    [scalarization] alpha={alpha:.4f}: infeasible — skipped")
            continue

        sm  = statistical_measures(F, t_val)
        r_a = blended_risk(float(alpha), sm["R"], sm["TP"])

        # psi from contract side
        max_t = np.max(t_val)
        psi_contract = t_val / max_t if max_t > 1e-12 else np.zeros_like(t_val)

        # minimax test from statistical side
        mmx       = (minimax_cache or {}).get(float(alpha), {})
        r_minimax = mmx.get("r_alpha_minimax", np.nan)
        psi_test  = mmx.get("psi_test", None)
        if psi_test is not None:
            psi_dist = float(np.linalg.norm(psi_contract - psi_test))
        else:
            psi_dist = np.nan

        is_deg = bool(sm["FN"] > 0.5)

        rows.append({
            "alpha":           float(alpha),
            "budget":          budget,
            "exp_pay":         exp_pay,
            **sm,
            "r_alpha":         r_a,
            "r_alpha_minimax": r_minimax,
            "psi_distance":    psi_dist,
            "is_degenerate":   is_deg,
        })
    return pd.DataFrame(rows)


def epsilon_sweep(
    F: np.ndarray, c: np.ndarray, monotone: bool = False, n_pts: int = 50
) -> pd.DataFrame:
    """Trace the frontier via the epsilon-constraint method."""
    t_mp, _, ep_min_pay = solve_scalarized(F, c, alpha=0.0, monotone=monotone)
    t_mb, _, _          = solve_scalarized(F, c, alpha=1.0, monotone=monotone)

    if t_mp is None or t_mb is None:
        print("    [epsilon] could not compute endpoints — skipped")
        return pd.DataFrame()

    ep_at_min_budget = float(F[-1] @ t_mb)

    if abs(ep_at_min_budget - ep_min_pay) < 1e-8:
        eps_grid = np.array([ep_min_pay])
    else:
        lo = ep_min_pay        * (1.0 - 1e-5)
        hi = ep_at_min_budget  * (1.0 + 1e-5)
        eps_grid = np.linspace(lo, hi, n_pts)

    rows = []
    for eps in eps_grid:
        t_val, budget, exp_pay = solve_epsilon_constraint(F, c, eps, monotone=monotone)
        if t_val is None:
            continue
        sm = statistical_measures(F, t_val)
        rows.append({"epsilon": eps, "budget": budget, "exp_pay": exp_pay, **sm})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

C_AWARE      = "#1f77b4"
C_ROB        = "#d62728"
C_AWARE_PALE = "#aec7e8"
C_ROB_PALE   = "#f4a0a0"


def _pareto_plot(
    aware_df: pd.DataFrame,
    rob_df:   pd.DataFrame,
    aware_eps_df: pd.DataFrame,
    rob_eps_df:   pd.DataFrame,
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    pairs = [
        (aware_df, aware_eps_df, C_AWARE, C_AWARE_PALE, "Cost-aware"),
        (rob_df,   rob_eps_df,   C_ROB,   C_ROB_PALE,   "Cost-robust"),
    ]
    for df, eps_df, col, pale_col, lbl in pairs:
        if not df.empty:
            ax.plot(df["exp_pay"], df["budget"],
                    "-o", color=col, markersize=3.5, linewidth=1.8,
                    label=f"{lbl} (scalarization)")
            r0 = df.iloc[0]
            ax.scatter(r0["exp_pay"], r0["budget"],
                       marker="D", s=70, color=col, zorder=6,
                       label=f"{lbl} min-pay")
            r1 = df.iloc[-1]
            ax.scatter(r1["exp_pay"], r1["budget"],
                       marker="*", s=130, color=col, zorder=6,
                       label=f"{lbl} min-budget")
        if not eps_df.empty:
            ax.plot(eps_df["exp_pay"], eps_df["budget"],
                    "--", color=pale_col, linewidth=1.4, alpha=0.85,
                    label=f"{lbl} (epsilon-constraint)")
    ax.set_xlabel("Expected payment  E[t]")
    ax.set_ylabel("Budget  max t(j)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved: {save_path.name}")


def _risk_plot(
    aware_df: pd.DataFrame,
    rob_df:   pd.DataFrame,
    title: str,
    save_path: Path,
) -> None:
    """Three subplots: R, rho, and r_alpha vs alpha."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))

    for df, col, lbl in [
        (aware_df, C_AWARE, "Cost-aware"),
        (rob_df,   C_ROB,   "Cost-robust"),
    ]:
        if df.empty:
            continue
        # For cleaner plots, drop degenerate rows (huge R / rho) from display
        v_all = df.dropna(subset=["R", "rho"])
        v_nd  = v_all[~v_all["is_degenerate"]] if "is_degenerate" in v_all else v_all

        axes[0].plot(v_all["alpha"], v_all["R"],
                     "-o", color=col, markersize=3.5, linewidth=1.5, label=lbl)
        axes[1].plot(v_all["alpha"], v_all["rho"],
                     "-o", color=col, markersize=3.5, linewidth=1.5, label=lbl)

        if "r_alpha" in df.columns:
            v_r = df.dropna(subset=["r_alpha"])
            axes[2].plot(v_r["alpha"], v_r["r_alpha"],
                         "-o", color=col, markersize=3.5, linewidth=1.5,
                         label=f"{lbl} (contract)")
        if "r_alpha_minimax" in df.columns:
            v_mm = df.dropna(subset=["r_alpha_minimax"])
            axes[2].plot(v_mm["alpha"], v_mm["r_alpha_minimax"],
                         "--s", color=col, markersize=3, linewidth=1.2,
                         alpha=0.75, label=f"{lbl} (minimax test)")

    axes[0].set(xlabel="alpha", ylabel="R = FP + FN",
                title="Total risk  R(psi_alpha)")
    axes[1].set(xlabel="alpha", ylabel="rho = FP / TP",
                title="Ratio risk  rho(psi_alpha)")
    axes[2].set(xlabel="alpha", ylabel="r_alpha",
                title="Blended risk  r_alpha(psi_alpha)")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved: {save_path.name}")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

KEY_ALPHAS  = [0.0, 0.25, 0.5, 0.75, 1.0]
FLOAT_COLS  = ["B_t", "E[t]", "R", "rho", "r_alpha", "r_alpha_minimax",
               "psi_distance"]


def summary_table(aware_df: pd.DataFrame, rob_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for df, ctype in [(aware_df, "cost-aware"), (rob_df, "cost-robust")]:
        for a in KEY_ALPHAS:
            match = df[np.isclose(df["alpha"], a, atol=0.011)]
            if match.empty:
                continue
            r = match.iloc[0]

            def _get(col, default=np.nan):
                val = r.get(col, default) if hasattr(r, "get") else getattr(r, col, default)
                try:
                    return round(float(val), 4) if not np.isnan(float(val)) else np.nan
                except Exception:
                    return np.nan

            rows.append({
                "alpha":           a,
                "cost_type":       ctype,
                "B_t":             _get("budget"),
                "E[t]":            _get("exp_pay"),
                "R":               _get("R"),
                "rho":             _get("rho"),
                "r_alpha":         _get("r_alpha"),
                "r_alpha_minimax": _get("r_alpha_minimax"),
                "psi_distance":    _get("psi_distance"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_mtbench():
    F = pd.read_csv(REPO_DIR / "results" / "mtbench_F.csv").to_numpy()
    doll  = 0.105
    c     = np.array([1.73, 2.3, 6.1]) * doll
    c_rob = np.array([0.0, 0.0, c[-1] - c[0]])
    return F, c, c_rob


def load_humaneval():
    raw   = pd.read_csv(REPO_DIR / "results" / "binary_F.csv")
    doll  = 0.105
    c     = np.array([1.73, 2.3, 6.1]) * doll
    c_rob = np.array([0.0, 0.0, c[-1] - c[0]])
    datasets = {}
    for col in raw.columns:
        rates = raw[col].to_numpy()
        F = np.column_stack([100.0 - rates, rates])
        F = F / F.sum(axis=1, keepdims=True)
        datasets[col] = F
    return datasets, c, c_rob


# ---------------------------------------------------------------------------
# Per-dataset experiment runner
# ---------------------------------------------------------------------------

def run_one(tag: str, F: np.ndarray, c: np.ndarray, c_rob: np.ndarray,
            monotone: bool = False) -> None:
    label   = tag + ("_monotone" if monotone else "")
    out_dir = RESULTS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*64}")
    print(f"  Dataset: {label}")
    print(f"  F shape: {F.shape}   monotone={monotone}")
    print(f"{'='*64}")

    # For unconstrained MTBench, add a fine alpha grid near 0 to reveal the
    # transition point (~0.023) where the LP switches from the degenerate
    # min-pay to the meaningful min-budget contract.
    if tag == "MTBench" and not monotone:
        extra_alphas = ALPHAS_FINE_NEAR_ZERO
        print(f"  (Adding {len(extra_alphas)} log-spaced alphas in "
              f"[{extra_alphas[0]:.4f}, {extra_alphas[-1]:.4f}] near 0)")
    else:
        extra_alphas = None

    # Compute alpha union (used for minimax cache)
    if extra_alphas is not None:
        all_alphas = np.unique(np.concatenate([ALPHAS, extra_alphas]))
    else:
        all_alphas = ALPHAS

    # Minimax blended tests — F only, shared between aware and robust sweeps
    print("  [0/4] Minimax blended test sweep …")
    mmx_cache = compute_minimax_cache(F, all_alphas)

    # Scalarization sweeps
    print("  [1/4] Scalarization sweep — cost-aware …")
    aware_df = scalarization_sweep(F, c, monotone=monotone,
                                   extra_alphas=extra_alphas,
                                   minimax_cache=mmx_cache)

    print("  [2/4] Scalarization sweep — cost-robust …")
    rob_df   = scalarization_sweep(F, c_rob, monotone=monotone,
                                   extra_alphas=extra_alphas,
                                   minimax_cache=mmx_cache)

    # Epsilon-constraint sweeps
    print("  [3/4] Epsilon-constraint sweep — cost-aware …")
    aware_eps_df = epsilon_sweep(F, c, monotone=monotone)

    print("  [4/4] Epsilon-constraint sweep — cost-robust …")
    rob_eps_df   = epsilon_sweep(F, c_rob, monotone=monotone)

    # Save CSVs
    aware_df.to_csv(    out_dir / "scalarization_aware.csv",   index=False)
    rob_df.to_csv(      out_dir / "scalarization_robust.csv",  index=False)
    aware_eps_df.to_csv(out_dir / "epsilon_aware.csv",         index=False)
    rob_eps_df.to_csv(  out_dir / "epsilon_robust.csv",        index=False)

    # Plots
    _pareto_plot(aware_df, rob_df, aware_eps_df, rob_eps_df,
                 title=f"Pareto Frontier — {label}",
                 save_path=out_dir / "pareto_frontier.pdf")

    _risk_plot(aware_df, rob_df,
               title=f"Statistical Risk vs Alpha — {label}",
               save_path=out_dir / "risk_measures.pdf")

    # Summary table
    tbl = summary_table(aware_df, rob_df)
    tbl.to_csv(out_dir / "summary_table.csv", index=False)
    print(f"\n  Summary table:\n")
    print(tbl.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("  Pareto Frontier Experiment")
    print("  Extending: Incentivizing Quality Text Generation via")
    print("             Statistical Contracts (NeurIPS 2024)")
    print("=" * 64)

    F_mt, c_mt, c_mt_rob = load_mtbench()
    run_one("MTBench", F_mt, c_mt, c_mt_rob, monotone=False)
    run_one("MTBench", F_mt, c_mt, c_mt_rob, monotone=True)

    binary, c_bin, c_bin_rob = load_humaneval()
    for bname, F_bin in binary.items():
        run_one(f"HumanEval_{bname}", F_bin, c_bin, c_bin_rob, monotone=False)

    print(f"\nAll results written to:  {RESULTS_DIR}\n")


if __name__ == "__main__":
    main()
