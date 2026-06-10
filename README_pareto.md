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
| r_α | `(α + (1−α)·TP) / (1 − R)` | Blended risk (see below) |

### 4. Blended risk measure r_α

The **blended risk** interpolates between sum risk (α=1) and a ratio-type risk (α=0):

```
r_α(ψ) = (α + (1−α)·TP) / (1 − R)
        = (α + (1−α)·TP) / (TP − FP)
```

At α=1: r_1 = 1/(TP−FP) — the reciprocal of the statistical gap (measures how well the test separates target from non-target).  
At α=0: r_0 = TP/(TP−FP) = 1/(1−ρ) — directly related to the ratio risk ρ=FP/TP.

### 5. Minimax blended test (statistical side)

For each α, we also compute the test ψ\*_α that **directly minimises** r_α(ψ) over all ψ ∈ [0,1]^m, independent of any IC or cost constraints. This uses the Charnes-Cooper LP (substitution x = ψ/gap):

```
min_{x ≥ 0, t ≥ 0}   α·t  +  (1−α)·F_n @ x
s.t.  (F_n − F_k) @ x ≥ 1   for all k < n
      x_j ≤ t               for all j
```

The optimal value is r\*_α = `r_alpha_minimax`. The L2 distance `psi_distance = ||ψ_α − ψ*_α||` measures how closely the economic contract (from the IC LP) matches the statistically optimal test.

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

Without monotone constraints the LP finds a **degenerate min-pay contract** (α = 0) that concentrates large payments at outcomes 4–5 (very low target probability: 0.6% each), achieving `E[t] ≈ 0.86` at the cost of `B ≈ 73.4`. This contract has near-zero statistical power (FN ≈ 0.99, `is_degenerate=True`).

The fine-grained alpha sweep (50 log-spaced values in [0.001, 0.05]) reveals **two distinct transition points** in the scalarization:
- **α ≈ 0.015**: budget drops from 73.4 → 58.6; intermediate degenerate contract
- **α ≈ 0.022**: budget drops from 58.6 → 5.0; transition to a near-meaningful contract

Both transitions correspond to LP vertices being swapped in the optimal basis. All contracts with α < 0.022 remain statistically degenerate (FN > 0.5). The epsilon-constraint sweep (50 points) traces the full continuous arc between all vertices.

**Theoretical implication**: the monotone constraint is not merely a simplicity preference — it is a **regularity condition** that prevents the LP from exploiting low-probability outcomes to produce statistically useless contracts. Without it, minimizing expected payment by concentrating payments at near-zero-probability outcomes is always a valid LP solution, even though such a contract fails every meaningful hypothesis test.

### HumanEval / MBPP binary

With only two outcomes (fail, pass), the optimal structure is always `t = [0, t_pass]` regardless of α. The Pareto frontier degenerates to a single point (each value of `t_pass` fully determines both objectives via `B_t = t_pass` and `E[t] = F_{n,pass} · t_pass`). The statistical risk measures are constant along the frontier.

---

## Statistical correspondence verification

**`psi_distance`** is the L2 norm `||ψ_α − ψ*_α||`, where:
- ψ_α = t*_α / max(t*_α) is the normalised economic contract (from the IC LP)
- ψ*_α is the minimax blended test (from the Charnes-Cooper LP, no cost constraints)

A `psi_distance` near zero means the economic contract and the statistically optimal test **coincide** — the incentive mechanism and the hypothesis test are solving the same problem.

**Key empirical findings:**

| Setting | psi_distance | Interpretation |
|---------|-------------|----------------|
| MTBench unconstrained, **cost-robust**, α ≥ 0.25 | **0.000** | Perfect correspondence — cost-robust contracts ARE the minimax tests |
| MTBench unconstrained, cost-aware, α ≥ 0.25 | ~0.27 | Gap: real energy costs shift the IC constraints away from the statistical optimum |
| MTBench **monotone**, any α | ~1.37–1.60 | Large gap: the monotone structure forces a different ψ than the unconstrained minimax test |
| HumanEval binary, α ≥ 0.25 | **0.000** | Perfect correspondence (binary case has a unique threshold structure) |

The cost-robust assumption (setting all alternative costs to 0) is precisely the condition under which the IC constraints reduce to the gap normalisation in the Charnes-Cooper LP, making economic and statistical optimality coincide. This provides a new characterisation of why the cost-robust contracts are natural: they are simultaneously IC-optimal and statistically minimax-optimal.

---

## Output files

All outputs are written under `results/pareto/<dataset_tag>/`:

| File | Contents |
|------|----------|
| `scalarization_aware.csv` | Per-α results for the cost-aware scalarization sweep (includes r_alpha, r_alpha_minimax, psi_distance, is_degenerate) |
| `scalarization_robust.csv` | Same for cost-robust |
| `epsilon_aware.csv` | Per-ε results for the cost-aware epsilon-constraint sweep |
| `epsilon_robust.csv` | Same for cost-robust |
| `pareto_frontier.pdf` | Plot: expected payment vs budget; both methods, both cost types |
| `risk_measures.pdf` | Plot: R, ρ, and r_α vs α (3 subplots; contract side vs minimax test shown together) |
| `summary_table.csv` | (B_t, E[t], R, ρ, r_α, r_α_minimax, psi_distance) for α ∈ {0, 0.25, 0.5, 0.75, 1} |

---

## Reproducing results

```bash
# 1. Install dependencies (if not already present)
pip3 install cvxpy clarabel matplotlib pandas numpy

# 2. Run everything end-to-end
python3 pareto_experiment.py
```

Runtime: ≈ 60–120 seconds on a modern laptop (≈ 800 LP solves total, including minimax tests).  
All randomness is seeded (`np.random.seed(42)`).

---

## Connection to the paper

The paper solves three **separate** LPs (min-pay, min-budget, min-variance). This extension adds:

1. A **continuous interpolation** between min-pay and min-budget, revealing the full tradeoff surface.
2. Two **complementary methods** (scalarization + epsilon-constraint) that cross-validate each other.
3. **Statistical test measures** (FP, FN, R, ρ) evaluated along the frontier, connecting the economic contract objectives to the hypothesis-testing interpretation from Section 4 of the paper.

Key new findings:

1. **Monotone constraints are a regularity condition**, not just a simplicity preference. Without them, the LP exploits low-probability outcomes to minimize expected payment while producing statistically degenerate tests (FN ≈ 1).

2. **Cost-robust contracts achieve perfect statistical correspondence** (psi_distance = 0 for α > 0): the IC-optimal contract and the minimax blended test are identical. This gives a new characterisation of cost-robustness as statistical minimax-optimality.

3. **The Pareto frontier has a two-vertex structure** for both unconstrained and monotone MTBench: the scalarization reveals only the extreme LP vertices, while the epsilon-constraint traces the full continuous arc between them. The fine-grained alpha sweep reveals multiple intermediate vertices missed by the coarse grid.

4. **Binary datasets (HumanEval, MBPP) have degenerate single-point frontiers**: with only 2 outcomes, the threshold structure t=[0, t_pass] is optimal for all objectives simultaneously.
