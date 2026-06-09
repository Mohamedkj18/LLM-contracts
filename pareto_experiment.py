"""
Pareto frontier experiment — Budget vs Expected Payment.

Extends "Incentivizing Quality Text Generation via Statistical Contracts"
(Saig, Einav, Talgam-Cohen, NeurIPS 2024).

Two methods are used to trace the same frontier:
  1. Scalarization sweep  : min  alpha*B + (1-alpha)*E[t]
  2. Epsilon-constraint   : min  max(t)  s.t.  E[t] <= epsilon

Both cost-aware and cost-robust variants are computed for every dataset.
Statistical test measures (FP, FN, R, rho) are recorded along the frontier.

Usage:
    python3 pareto_experiment.py

All results land in  results/pareto/<dataset_tag>/
"""

import sys
import warnings
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_DIR    = Path(__file__).parent
RESULTS_DIR = REPO_DIR / "results" / "pareto"

# ---------------------------------------------------------------------------
# LP / QP solvers
# ---------------------------------------------------------------------------

def _normalize(t: np.ndarray) -> np.ndarray:
    """Shift contract so its minimum is 0 (paper convention)."""
    t = np.asarray(t, dtype=float)
    t = t - t.min()
    return np.maximum(t, 0.0)      # clip numerical noise


def _ic(F: np.ndarray, c: np.ndarray, t) -> "cp.Constraint":
    """IC constraint block (single cvxpy Constraint covering all i < n)."""
    return (F[-1] - F[:-1]) @ t >= c[-1] - c[:-1]


def solve_scalarized(
    F: np.ndarray,
    c: np.ndarray,
    alpha: float,
    monotone: bool = False,
) -> "tuple[np.ndarray | None, float | None, float | None]":
    """
    Scalarized budget-payment LP:

        min_{t >= 0, B >= 0}  alpha * B  +  (1 - alpha) * F_n @ t
        s.t.  IC constraints
              t_j <= B   for all j
              [t monotone if requested]

    Returns (t_normalized, budget, exp_pay) or (None, None, None) on failure.
    """
    _, m = F.shape
    t = cp.Variable(m)
    B = cp.Variable()

    constraints = [
        _ic(F, c, t),
        t >= 0,
        B >= 0,
        t <= B,
    ]
    if monotone:
        constraints.append(t[:-1] <= t[1:])

    prob = cp.Problem(
        cp.Minimize(alpha * B + (1.0 - alpha) * (F[-1] @ t)),
        constraints,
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
    Epsilon-constraint method:

        min_{t >= 0}  max_j t(j)
        s.t.  IC constraints
              F_n @ t <= epsilon
              [monotone if requested]

    Returns (t_normalized, budget, exp_pay) or (None, None, None) on failure.
    """
    _, m = F.shape
    t = cp.Variable(m)

    constraints = [
        _ic(F, c, t),
        t >= 0,
        F[-1] @ t <= epsilon,
    ]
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
# Statistical test measures
# ---------------------------------------------------------------------------

def statistical_measures(F: np.ndarray, t: np.ndarray) -> dict:
    """
    Normalize t as test  psi = t / ||t||_inf  then compute:
      FP   = max_{k<n}  F_k @ psi           (false-positive rate)
      FN   = F_n @ (1 - psi)                (false-negative rate)
      TP   = F_n @ psi                      (true-positive rate)
      R    = FP + FN                        (total / Bayes risk)
      rho  = FP / TP                        (ratio / FDR risk)
    """
    t = np.asarray(t, dtype=float)
    max_t = np.max(t)
    if max_t < 1e-12:
        return dict(FP=np.nan, FN=np.nan, TP=np.nan, R=np.nan, rho=np.nan)

    psi = t / max_t
    FP  = float(np.max(F[:-1] @ psi))   # worst non-target acceptance prob
    TP  = float(F[-1] @ psi)
    FN  = float(F[-1] @ (1.0 - psi))
    R   = FP + FN
    rho = FP / TP if TP > 1e-12 else np.nan
    return dict(FP=FP, FN=FN, TP=TP, R=R, rho=rho)


# ---------------------------------------------------------------------------
# Sweep functions
# ---------------------------------------------------------------------------

ALPHAS = np.round(np.linspace(0.0, 1.0, 21), 10)   # 21 values: 0, 0.05, …, 1


def scalarization_sweep(
    F: np.ndarray, c: np.ndarray, monotone: bool = False
) -> pd.DataFrame:
    rows = []
    for alpha in ALPHAS:
        t_val, budget, exp_pay = solve_scalarized(F, c, alpha, monotone=monotone)
        if t_val is None:
            print(f"    [scalarization] alpha={alpha:.2f}: infeasible — skipped")
            continue
        sm = statistical_measures(F, t_val)
        rows.append({"alpha": alpha, "budget": budget, "exp_pay": exp_pay, **sm})
    return pd.DataFrame(rows)


def epsilon_sweep(
    F: np.ndarray, c: np.ndarray, monotone: bool = False, n_pts: int = 50
) -> pd.DataFrame:
    """Trace the same frontier via the epsilon-constraint method."""
    # Endpoints: min-pay (alpha=0) and min-budget (alpha=1)
    t_mp, _, ep_min_pay   = solve_scalarized(F, c, alpha=0.0, monotone=monotone)
    t_mb, _, _            = solve_scalarized(F, c, alpha=1.0, monotone=monotone)

    if t_mp is None or t_mb is None:
        print("    [epsilon] could not compute endpoints — skipped")
        return pd.DataFrame()

    ep_at_min_budget = float(F[-1] @ t_mb)

    # Sweep from E[t*_min-pay] to E[t*_min-budget]
    # Guard: if both endpoints coincide the frontier is a single point
    if abs(ep_at_min_budget - ep_min_pay) < 1e-8:
        eps_grid = np.array([ep_min_pay])
    else:
        lo = ep_min_pay    * (1.0 - 1e-5)   # tiny slack for feasibility
        hi = ep_at_min_budget * (1.0 + 1e-5)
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
# Plots  (Figure-2 style from the paper)
# ---------------------------------------------------------------------------

C_AWARE      = "#1f77b4"    # blue
C_ROB        = "#d62728"    # red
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
            # Main scalarization curve
            ax.plot(df["exp_pay"], df["budget"],
                    "-o", color=col, markersize=3.5, linewidth=1.8,
                    label=f"{lbl} (scalarization)")
            # Mark pure min-pay endpoint  (alpha=0, leftmost)
            r0 = df.iloc[0]
            ax.scatter(r0["exp_pay"], r0["budget"],
                       marker="D", s=70, color=col, zorder=6,
                       label=f"{lbl} min-pay")
            # Mark pure min-budget endpoint  (alpha=1, rightmost)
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
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

    for df, col, lbl in [
        (aware_df, C_AWARE, "Cost-aware"),
        (rob_df,   C_ROB,   "Cost-robust"),
    ]:
        if df.empty:
            continue
        v = df.dropna(subset=["R", "rho"])
        axes[0].plot(v["alpha"], v["R"],
                     "-o", color=col, markersize=3.5, linewidth=1.5, label=lbl)
        axes[1].plot(v["alpha"], v["rho"],
                     "-o", color=col, markersize=3.5, linewidth=1.5, label=lbl)

    axes[0].set(xlabel="alpha", ylabel="R = FP + FN",
                title="Total risk  R(psi_alpha)")
    axes[1].set(xlabel="alpha", ylabel="rho = FP / TP",
                title="Ratio risk  rho(psi_alpha)")
    for ax in axes:
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved: {save_path.name}")


# ---------------------------------------------------------------------------
# Summary table (analogue of Table 2 in the paper)
# ---------------------------------------------------------------------------

KEY_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def summary_table(aware_df: pd.DataFrame, rob_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for df, ctype in [(aware_df, "cost-aware"), (rob_df, "cost-robust")]:
        for a in KEY_ALPHAS:
            match = df[np.isclose(df["alpha"], a, atol=0.011)]
            if match.empty:
                continue
            r = match.iloc[0]
            rows.append({
                "alpha":     a,
                "cost_type": ctype,
                "B_t":       round(r["budget"],  6),
                "E[t]":      round(r["exp_pay"], 6),
                "R":         round(r["R"],        6) if not np.isnan(r["R"])   else np.nan,
                "rho":       round(r["rho"],      6) if not np.isnan(r["rho"]) else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dataset loading (use pre-computed F matrices in results/)
# ---------------------------------------------------------------------------

def load_mtbench():
    """
    Loads the 3x10 outcome-distribution matrix for Llama-2 7B/13B/70B-chat
    from the pre-saved CSV (rows ordered by increasing cost).
    Costs taken from the paper's notebook (energy, $/1M tokens).
    """
    F = pd.read_csv(REPO_DIR / "results" / "mtbench_F.csv").to_numpy()
    doll = 0.105                                     # $/token normalizer
    c     = np.array([1.73, 2.3, 6.1]) * doll       # cost-aware
    c_rob = np.array([0.0, 0.0, c[-1] - c[0]])      # cost-robust
    return F, c, c_rob


def load_humaneval():
    """
    Builds binary (fail/pass) F matrices for HumanEval and MBPP from the
    pre-saved pass-rate CSV (CodeLlama 7B/13B/70B, rows = increasing cost).
    """
    raw = pd.read_csv(REPO_DIR / "results" / "binary_F.csv")
    doll  = 0.105
    c     = np.array([1.73, 2.3, 6.1]) * doll
    c_rob = np.array([0.0, 0.0, c[-1] - c[0]])
    datasets = {}
    for col in raw.columns:
        rates = raw[col].to_numpy()                  # pass rates in [0,100]
        F = np.column_stack([100.0 - rates, rates])  # [fail, pass]
        F = F / F.sum(axis=1, keepdims=True)         # normalise to probabilities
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

    # ── Step 1 & 2: scalarization sweep ────────────────────────────────────
    print("  [1/4] Scalarization sweep — cost-aware …")
    aware_df = scalarization_sweep(F, c, monotone=monotone)

    print("  [2/4] Scalarization sweep — cost-robust …")
    rob_df   = scalarization_sweep(F, c_rob, monotone=monotone)

    # ── Step 3: epsilon-constraint sweep ───────────────────────────────────
    print("  [3/4] Epsilon-constraint sweep — cost-aware …")
    aware_eps_df = epsilon_sweep(F, c, monotone=monotone)

    print("  [4/4] Epsilon-constraint sweep — cost-robust …")
    rob_eps_df   = epsilon_sweep(F, c_rob, monotone=monotone)

    # ── Save CSVs ──────────────────────────────────────────────────────────
    aware_df.to_csv(    out_dir / "scalarization_aware.csv",   index=False)
    rob_df.to_csv(      out_dir / "scalarization_robust.csv",  index=False)
    aware_eps_df.to_csv(out_dir / "epsilon_aware.csv",         index=False)
    rob_eps_df.to_csv(  out_dir / "epsilon_robust.csv",        index=False)

    # ── Plots ──────────────────────────────────────────────────────────────
    _pareto_plot(aware_df, rob_df, aware_eps_df, rob_eps_df,
                 title=f"Pareto Frontier — {label}",
                 save_path=out_dir / "pareto_frontier.pdf")

    _risk_plot(aware_df, rob_df,
               title=f"Statistical Risk vs Alpha — {label}",
               save_path=out_dir / "risk_measures.pdf")

    # ── Summary table ──────────────────────────────────────────────────────
    tbl = summary_table(aware_df, rob_df)
    tbl.to_csv(out_dir / "summary_table.csv", index=False)
    print(f"\n  Summary table (key alpha values):\n")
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

    # ── MT-Bench (Llama-2 7B / 13B / 70B-chat, m=10 outcomes) ─────────────
    F_mt, c_mt, c_mt_rob = load_mtbench()
    run_one("MTBench", F_mt, c_mt, c_mt_rob, monotone=False)
    run_one("MTBench", F_mt, c_mt, c_mt_rob, monotone=True)

    # ── HumanEval / MBPP (CodeLlama 7B / 13B / 70B, binary) ───────────────
    binary, c_bin, c_bin_rob = load_humaneval()
    for bname, F_bin in binary.items():
        run_one(f"HumanEval_{bname}", F_bin, c_bin, c_bin_rob, monotone=False)

    print(f"\nAll results written to:  {RESULTS_DIR}\n")


if __name__ == "__main__":
    main()
