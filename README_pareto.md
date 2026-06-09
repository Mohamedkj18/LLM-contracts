# Pareto Frontier Extension

Extension of **"Incentivizing Quality Text Generation via Statistical Contracts"**  
(Saig, Einav, Talgam-Cohen, NeurIPS 2024)

---

## What was added

A single end-to-end script (`pareto_experiment.py`) that computes the full **Pareto frontier** between two contract objectives:

- **Budget** — `B_t = max_j t(j)`: worst-case payment the principal must be prepared to make.
- **Expected payment** — `E_{j ~ F_n}[t(j)]`: expected cost to the principal under the target model.

These are the two objectives studied separately as `min-budget` and `min-pay` in the original paper. Here we trace the entire frontier between them.

---

## Methods

### 1. Scalarization sweep  (Steps 1–2 in the spec)

For α ∈ {0, 0.05, 0.10, …, 1.0} (21 values), solves:

```
min_{t ≥ 0, B ≥ 0}   α · B  +  (1 − α) · F_n @ t

s.t.  (F_n − F_i) @ t ≥ c_n − c_i   for all i < n   [IC]
      t_j ≤ B                         for all j       [budget link]
      [t_j ≤ t_{j+1} for all j        if monotone=True]
```

- `α = 0` recovers pure **min expected payment** (`min-pay`).
- `α = 1` recovers pure **min budget** (`min-budget`).
- Intermediate α traces the Pareto frontier.

Both **cost-aware** (actual energy costs) and **cost-robust** (set c_i = 0, c_n = c_n − c_1) variants are computed, following Appendix E.3 of the paper.

### 2. Epsilon-constraint sweep  (Step 3 in the spec)

As an independent verification, for ε ∈ [E[t*_min-pay], E[t*_min-budget]]:

```
min_{t ≥ 0}  max_j t(j)
s.t.  IC constraints
      F_n @ t ≤ ε
```

This traces the same frontier from the budget-minimization side and is more informative than scalarization when the LP polytope has few vertices (see Results below).

### 3. Statistical correspondence  (Step 5 in the spec)

For each α, the normalized contract `ψ_α = t*_α / ||t*_α||_∞` is interpreted as a statistical test (probability of accepting outcome j). The following measures are recorded:

| Symbol | Formula | Interpretation |
|--------|---------|----------------|
| FP | `max_{k<n} Σ_j F_{k,j} ψ_j` | Worst-case acceptance prob of a cheaper model |
| FN | `Σ_j F_{n,j} (1 − ψ_j)` | Miss prob for the target model |
| TP | `Σ_j F_{n,j} ψ_j` | Detection prob for the target model |
| R  | `FP + FN` | Total / Bayes risk |
| ρ  | `FP / TP` | Ratio / false-discovery risk |

---

## Datasets

| Dataset | Models | Outcomes | Source file |
|---------|--------|----------|-------------|
| MT-Bench (unconstrained) | Llama-2 7B / 13B / 70B-chat | 10 (rating 1–10) | `results/mtbench_F.csv` |
| MT-Bench (monotone)      | same | 10 | same |
| HumanEval binary         | CodeLlama 7B / 13B / 70B | 2 (fail / pass) | `results/binary_F.csv` |
| MBPP binary              | same | 2 | same |

Costs are taken from the paper's notebook (energy efficiency from the HuggingFace LLM-perf leaderboard, converted to $/1M tokens with `doll_per_token = 0.105`):

| Model | Cost ($/1M tok) |
|-------|----------------|
| 7B    | 0.182 |
| 13B   | 0.241 |
| 70B   | 0.640 |

---

## Key results and observations

### MT-Bench monotone (most informative case)

The frontier has two LP vertices:
- **min-pay endpoint** (α = 0): `B ≈ 10.64`, `E[t] ≈ 4.19` — matches the paper's monotone min-pay contract.
- **min-budget endpoint** (α ≥ 0.15): `B ≈ 6.16`, `E[t] ≈ 4.72` — matches the paper's min-budget value.

The epsilon-constraint sweep traces a smooth arc between these endpoints (50 points), showing a continuous budget–payment tradeoff. The cost-robust frontier is shifted right (higher expected payment) and up (higher budget), reflecting the more conservative constraints.

**Risk measures**: Total risk R drops from ~0.96 (min-pay, α = 0) to ~0.94 (min-budget, α = 1) — the min-budget contract slightly improves the statistical test. ρ rises slightly, meaning the ratio of false to true detections grows.

### MT-Bench unconstrained

Without monotone constraints the LP finds a **degenerate min-pay contract** (α = 0) that concentrates large payments at outcomes 4–5 (very low target probability: 0.6% each), achieving `E[t] ≈ 0.86` at the cost of `B ≈ 73.4`. This contract has near-zero statistical power (FN ≈ 0.99). The transition alpha (where the scalarization switches from the degenerate to the min-budget vertex) is ≈ 0.023 — below the step size of the sweep. The epsilon-constraint method reveals the full continuous arc between these extremes.

**Takeaway**: without a monotone or structural constraint, the LP can exploit low-probability outcomes to reduce expected payment at the cost of a statistically useless contract with a huge budget. The monotone constraint eliminates this pathology.

### HumanEval / MBPP binary

With only two outcomes (fail, pass), the optimal structure is always `t = [0, t_pass]` regardless of α. The Pareto frontier degenerates to a single point (each value of `t_pass` fully determines both objectives via `B_t = t_pass` and `E[t] = F_{n,pass} · t_pass`). The statistical risk measures are constant along the frontier.

---

## Output files

All outputs are written under `results/pareto/<dataset_tag>/`:

| File | Contents |
|------|----------|
| `scalarization_aware.csv` | Per-α results for the cost-aware scalarization sweep |
| `scalarization_robust.csv` | Same for cost-robust |
| `epsilon_aware.csv` | Per-ε results for the cost-aware epsilon-constraint sweep |
| `epsilon_robust.csv` | Same for cost-robust |
| `pareto_frontier.pdf` | Plot: expected payment vs budget; both methods, both cost types |
| `risk_measures.pdf` | Plot: R(ψ_α) and ρ(ψ_α) vs α |
| `summary_table.csv` | (B_t, E[t], R, ρ) for α ∈ {0, 0.25, 0.5, 0.75, 1} — both cost types |

---

## Reproducing results

```bash
# 1. Install dependencies (if not already present)
pip3 install cvxpy clarabel matplotlib pandas numpy

# 2. Run everything end-to-end
python3 pareto_experiment.py
```

Runtime: ≈ 30–60 seconds on a modern laptop (≈ 420 LP solves total).  
All randomness is seeded (`np.random.seed(42)`).

---

## Connection to the paper

The paper solves three **separate** LPs (min-pay, min-budget, min-variance). This extension adds:

1. A **continuous interpolation** between min-pay and min-budget, revealing the full tradeoff surface.
2. Two **complementary methods** (scalarization + epsilon-constraint) that cross-validate each other.
3. **Statistical test measures** (FP, FN, R, ρ) evaluated along the frontier, connecting the economic contract objectives to the hypothesis-testing interpretation from Section 4 of the paper.

The main new finding is that the **monotone constraint is crucial**: without it, the LP can find contracts that minimize expected payment by exploiting low-probability outcomes, producing statistically degenerate tests with large budgets. The monotone Pareto frontier is smooth and economically meaningful.
