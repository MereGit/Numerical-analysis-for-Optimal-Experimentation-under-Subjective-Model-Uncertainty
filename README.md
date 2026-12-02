# Experimentation under Subjective Causal Model Uncertainty

**Optimal experimental allocations and optimal strategies as functions of the prior over the initially considered causal models, under different experimentation budgets.**

Exact numerical comparative statics for a decision-maker who is uncertain about the causal model and only considers models whose posterior exceeds a threshold.

| What varies | What is computed |
|---|---|
| **Prior** over the three initially considered models θ₁ = (T1, h5), θ₂ = (T3, h3), θ₃ = (T6, h67): 1,326 points covering the prior simplex, plus the uniform prior (the other 35 models keep a small fixed prior) | **Optimal allocation** of experiments (observational draws and interventional tests) |
| **Experimentation budget**: 0.10 and 0.20 (million euros) | **Optimal strategy** (invest or not, and which intervention) before experimenting and after each experimental result |

A firm decides whether to invest (and whether to intervene on *employee training* X1 and/or *process quality* X2) when the success of the investment depends on which of 38 causal models (8 DAGs × admissible observational distributions) is true. Before deciding, it can buy experiments: observational draws of (X1, X2, XD) and interventional tests of four causal relationships. Beliefs are updated over **all 38 models**; only models with posterior > *d* = 1/50 are then *considered* when choosing a strategy.

Everything is computed by exact enumeration of allocations and signals (no Monte Carlo), with exact rational arithmetic for boundary cases.

> 🤖 **AI-assisted numerical analysis.** The code, numerical results, figures and this README were produced with the assistance of an AI system (Claude, by Anthropic), working from the researchers' written specifications of the model, calibration and outputs. The theoretical model and all modelling choices are the researchers'. Correctness was checked by automated validation (see [`results/validation_report.txt`](results/validation_report.txt)), including an independent brute-force re-implementation in exact rational arithmetic. Researchers using these materials should treat them as they would any research code: inspect, verify and cite accordingly.

---

## 🧭 Start here

| If you want to… | Open |
|---|---|
| See the headline results in one picture | [`figures/optimal_allocation.png`](figures/optimal_allocation.png) and [`figures/contingent_strategy.png`](figures/contingent_strategy.png) |
| Check that the computation is trustworthy | [`results/validation_report.txt`](results/validation_report.txt) |
| Know every parameter and convention used | [`results/calibration.json`](results/calibration.json) |
| Get the optimal experiment for each prior | [`results/optimal_allocations.csv`](results/optimal_allocations.csv) |
| Understand which excluded theories come back, and why | [`results/theory_reconsideration.xlsx`](results/theory_reconsideration.xlsx) |
| Reproduce or change the analysis | [How to run](#️-how-to-run) below |

> **Key facts at a glance** (benchmark calibration, 1,326 priors, budgets 0.10 and 0.20)
> - Only **3 distinct optimal allocations** occur: no experiment (72.3 % of priors), one X2→XD test (16.1 %), one X1→X2 test (11.5 %). They are **identical under both budgets**.
> - Observational experiments are never optimal: informative signals push many low-prior models over the consideration threshold, and information frequently *lowers* value before cost.
> - After an optimal test, the decision is a go/no-go on intervening on X2: positive result → invest with intervention on X2; negative → do not invest.
> - With a **uniform prior over all 38 models**, no experiment is worth its cost and the firm does not invest.

---

## 🗺️ How the pieces fit together

```mermaid
flowchart LR
    A["calibration.py<br/>parameters"] --> B["models.py<br/>DAGs, distributions,<br/>policy payoffs"]
    A --> C["observational.py<br/>fixed L_O, ordered draws"]
    B --> D["experiments.py<br/>127 allocations,<br/>45,449 signals"]
    C --> D
    D --> E["solver.py<br/>Bayesian updating,<br/>consideration, optimum"]
    F["priors.py<br/>1,326-prior grid"] --> E
    E --> G["results/<br/>CSV, XLSX, JSON"]
    E --> H["learning.py<br/>reconsideration.py"]
    H --> G
    G --> I["figures/<br/>PNG + PDF"]
```

Read the folder in the same order: **code → results → figures**. Every figure is drawn only from files in `results/`.

---

## 📁 Folder tree

```text
Experimenting under model uncertainty/
├── README.md                         ← you are here
├── run_comparative_statics.py        ← main analysis (grid of priors, both budgets)
├── run_uniform_all_models.py         ← side example: uniform prior over all 38 models
├── causal_experimentation/           ← the Python package (solver and helpers)
├── results/                          ← every numerical output
│   ├── likelihoods/                  ← every likelihood matrix used by the solver
│   │   ├── observational_scales/     ← ordered-draw likelihoods, n_o = 0…5
│   │   ├── interventional/           ← one matrix per relationship × scale
│   │   └── joint/                    ← one matrix per experimental allocation (127)
│   └── uniform_all_models/           ← outputs of run_uniform_all_models.py
│       ├── budget_010/
│       └── budget_020/
└── figures/                          ← publication figures (PNG 300 dpi + PDF)
```

---

## 📄 What every file contains

**Legend:** 🐍 code · 📊 table (CSV) · 📗 workbook · ⚙️ settings · ✅ validation · 🖼️ figure

### Root

| File | Contents |
|---|---|
| 🐍 `run_comparative_statics.py` | Runs the full analysis: builds models and likelihoods, solves every prior and budget, exports all tables and figures, validates everything. |
| 🐍 `run_uniform_all_models.py` | Solves one budget (`BUDGET` at the top) for a uniform prior over all 38 models; prints the result and writes two CSVs. |
| 📘 `README.md` | This guide. |

### `causal_experimentation/` — the package

| File | Contents |
|---|---|
| 🐍 `calibration.py` | All parameters as exact strings (ρ, costs, budgets, threshold *d*, error rates, prior grid, `L_O`, tie-breaking order). Edit here or override via JSON. |
| 🐍 `models.py` | The 8 causal DAGs, the 6 analytical joint distributions, the 38 models, intervention success probabilities and strategy payoffs. |
| 🐍 `observational.py` | The fixed 8×6 observational likelihood `L_O`, its exact check against the analytical joints, and likelihoods of ordered draw sequences. |
| 🐍 `experiments.py` | Enumerates feasible allocations and builds the stacked joint likelihood matrix (ordered draws × interventional test outcomes). |
| 🐍 `priors.py` | Generates the 1,326-point prior simplex grid, the uniform benchmark, and the exact no-experiment strategy. |
| 🐍 `solver.py` | Vectorised Bayesian updating over all models, strict consideration threshold, optimal strategy per signal, value of every allocation, budget-constrained optimum. |
| 🐍 `exact.py` | Exact rational re-evaluation of signals where a posterior equals *d* or two strategies tie; applies the strategy tie-breaking rule. |
| 🐍 `learning.py` | Objective diagnostics of how fast observational draws reveal the true distribution (h67), using the decision-maker's subjective posterior. |
| 🐍 `reconsideration.py` | Theory-level reconsideration analysis, signal-level audit, exact linear prior conditions; writes the Excel workbook. |
| 🐍 `validation.py` | All validation checks and an independent brute-force re-implementation of the solver used as a cross-check. |
| 🐍 `export.py` | Builds every exported CSV table, including the likelihood matrices. |
| 🐍 `figures.py` | Draws all figures; text size is set by `FONT_SCALE`. |
| 🐍 `ternary.py` | Reusable ternary-plot helpers (barycentric grid, ticks, nearest-neighbour cells). |
| 🐍 `xlsx.py` | Small dependency-free writer for `.xlsx` workbooks. |
| 🐍 `__init__.py` | Package description and module overview. |

### `results/` — main tables

| File | Contents |
|---|---|
| ⚙️ `calibration.json` | Every parameter, the prior-grid settings, numerical tolerances and all ordering and tie-breaking conventions used in the run. |
| ✅ `validation_report.txt` | All validation checks with pass/fail, runtime, peak memory, numerical accuracy and every boundary case resolved exactly. |
| 📊 `optimal_allocations.csv` | One row per prior × budget (2,652): optimal allocation, values, expenditure and all diagnostics at the optimum. |
| 📊 `allocation_values.csv` | Net and gross value of every allocation at every prior (168,402 rows), with feasibility and optimality flags. |
| 📊 `allocations.csv` | Lookup table: allocation id → (n_o, n_12, n_21, n_1D, n_2D), cost, experiment type, number of signals. |
| 📊 `allocation_summary.csv` | For each budget and distinct optimal allocation: share of priors and average diagnostics. |
| 📊 `allocation_type_summary.csv` | Share of priors choosing no / observational / interventional / mixed experimentation, by budget. |
| 📊 `contingent_strategies.csv` | Optimal strategy before experimenting and after each test result, with signal probabilities, per prior and budget. |
| 📊 `uniform_benchmark.csv` | Same columns as `optimal_allocations.csv` for the uniform prior (1/3, 1/3, 1/3) on the three initial models. |
| 📊 `prior_grid.csv` | The 1,326 priors: weights, full 38-model prior vector, ancestry probabilities and no-experiment strategy values. |
| 📊 `model_policy_probabilities.csv` | For each of the 38 models: success probability under each intervention, payoffs, and graphical ancestry indicators. |
| 📊 `model_consideration.csv` | Probability that each model is considered after experimenting at the optimum, per prior × budget × model. |
| 📊 `observational_learning.csv` | Per prior and number of draws (0–5): expected posterior on the true distribution h67, entropy, identification probabilities. |
| 📗 `theory_reconsideration.xlsx` | Readable workbook: theory summary, mechanisms, prior-level probabilities, signal audit, within-theory entries, exact prior conditions. |
| 📊 `theory_reconsideration_prior_level.csv` | Probability that each initially excluded theory (and new parameterisation) is reconsidered, per prior × budget. |
| 📊 `theory_reconsideration_signal_audit.csv` | Every signal of every optimal allocation: posterior of all 38 models, consideration set, entering theories, chosen strategy. |
| 📊 `numerical_boundary_cases.csv` | Every signal where floating point was not enough (posterior = *d* or exact strategy tie) and how it was resolved. |

### `results/likelihoods/` — every likelihood matrix

| File | Contents |
|---|---|
| 📊 `observational_base.csv` | The fundamental 8×6 matrix `L_O`: probability of each (X1, X2, XD) outcome under each distribution. |
| ⚙️ `observational_base_metadata.json` | Orderings, the true distribution (h67) and how to read the likelihood files. |
| 📊 `observational_models.csv` | `L_O` expanded to the 38 models (models sharing a distribution share a column). |
| 📊 `likelihood_index.csv` | One row per allocation: scales, cost, number of signals, budget feasibility and the file name of its joint matrix. |

### `results/likelihoods/observational_scales/`

| File | Contents |
|---|---|
| 📊 `n_o_0.csv` … `n_o_5.csv` | Likelihood of every **ordered** sequence of *n_o* observational draws under each model (8^n_o rows; up to 32,768). |

### `results/likelihoods/interventional/`

| File pattern | Contents |
|---|---|
| 📊 `rel_{12,21,1D,2D}_scale_{1–4}.csv` | 16 files: probability of a positive / negative test result under each model, with Type I and II error rates. `12` = X1→X2, `21` = X2→X1, `1D` = X1→XD, `2D` = X2→XD. |

### `results/likelihoods/joint/`

| File pattern | Contents |
|---|---|
| 📊 `L_o{n_o}_12_{n}_21_{n}_1D_{n}_2D_{n}.csv` | 127 files, one per allocation: likelihood of every joint signal (ordered draws + test outcomes; `NA` = test not run) under each model. Find a file through `likelihood_index.csv`. |

### `results/uniform_all_models/` — side example

| File | Contents |
|---|---|
| 📊 `budget_010/allocations.csv` | Uniform prior over all 38 models, budget 0.10: value and diagnostics of each of the 21 allocations. |
| 📊 `budget_010/signal_strategies.csv` | Same case: optimal strategy after each of the 177 signals of every allocation. |
| 📊 `budget_020/allocations.csv` | Budget 0.20: the 127 allocations. |
| 📊 `budget_020/signal_strategies.csv` | Budget 0.20: optimal strategy after each of the 45,449 signals. |

### `figures/` — each figure is saved as `.png` (300 dpi) and `.pdf`

| Figure | What it shows |
|---|---|
| 🖼️ `optimal_allocation` | Optimal experimental allocation at every prior, both budgets. |
| 🖼️ `contingent_strategy` | Optimal strategy before experimenting and after a positive / negative test result. |
| 🖼️ `baseline_strategy` | Optimal strategy without any experimentation. |
| 🖼️ `optimal_experimental_scales` | Optimal scale of each of the five experiments (2 budgets × 5 panels). |
| 🖼️ `experimentation_expenditure` | Total, observational and interventional spending at the optimum. |
| 🖼️ `experimentation_value` | Net value of optimal experimentation over deciding immediately. |
| 🖼️ `strategic_response` | Probability of investing, of changing strategy, and value of experimentation. |
| 🖼️ `model_reconsideration` | Probability that excluded models return, expected consideration-set size, probability an initial model drops out. |
| 🖼️ `theory_reconsideration` | Probability that each initially excluded causal theory is reconsidered. |
| 🖼️ `budget_comparative_statics` | Differences between the 0.20 and 0.10 budgets (identically zero here). |
| 🖼️ `observational_likelihood_heatmap` | The 8×6 observational likelihood matrix, with the true distribution outlined. |
| 🖼️ `observational_learning` | Expected posterior on the true distribution as observational draws accumulate. |
| 🖼️ `observational_posterior_entropy` | Remaining uncertainty about the observational distribution as draws accumulate. |
| 🖼️ `true_parameterization_identification` | Probability that the true distribution becomes the posterior mode, exceeds ½, or stays considered. |

> **How to read the ternary figures.** Each triangle is the set of prior weights on the three initially considered models: the top vertex is θ₁ = (T1, h5), bottom-left θ₂ = (T3, h3), bottom-right θ₃ = (T6, h67). Each hexagonal cell is one computed prior — nothing is interpolated. The blank band near the edges contains priors outside the studied range (a weight below 0.05). The open circle marks the uniform prior.

---

## ▶️ How to run

Requires Python ≥ 3.10 with NumPy, pandas and Matplotlib (developed with Python 3.15, NumPy 2.5, pandas 3.1, Matplotlib 3.11). No other packages are needed.

| Command | What happens | Time |
|---|---|---|
| `python run_comparative_statics.py` | Full analysis: recomputes everything in `results/` and `figures/`. | ≈ 2.5 min |
| `python run_comparative_statics.py --figures-only` | Redraws all figures from the existing `results/` tables, no recomputation. | ≈ 15 s |
| `python run_comparative_statics.py --G 20 --no-figures` | Coarser prior grid, tables only (quick test). | < 1 min |
| `python run_comparative_statics.py --calibration my.json` | Same analysis with parameters overridden from a JSON file. | ≈ 2.5 min |
| `python run_uniform_all_models.py` | Uniform prior over all 38 models for the budget set in the script. | ≈ 2 s |

The full run ends with `Validation: N/N validation checks passed`; it exits with an error code if any check fails.

> ⚠️ **Before you change things**
> - Changing **ρ** requires supplying the matching `observational_likelihood` matrix: the code verifies it exactly against the analytical distributions and stops on any mismatch.
> - `expected_counts` in the calibration holds benchmark-specific checks (21 / 127 allocations, 177 / 45,449 signals). Set it to `{}` when changing budgets, costs or the model space.
> - `--figures-only` plots whatever is in `results/`; after changing the calibration or the solver, run the full analysis first.

---

## 🔍 Conventions worth knowing

| Topic | Rule |
|---|---|
| Consideration | A model is considered after a signal if and only if its posterior is **strictly** above *d* = 1/50. Updating always uses all 38 models; the threshold is applied afterwards. |
| Boundary cases | Posteriors numerically equal to *d* and near-tied strategies are re-solved in exact rational arithmetic. |
| Strategy ties | Investing is preferred to not investing; among interventions: none > X1 (training) > X2 (process) > both. |
| Allocation ties | The cheaper allocation is preferred, then lexicographic order (never needed in the benchmark). |
| Observational signals | Ordered sequences of draws; permutations are distinct signals; no multinomial aggregation. |
| True distribution | h67 is used **only** for the objective learning diagnostics, never in the decision-maker's optimisation. |
| Identifiers | Model, allocation and prior ids are permanent; see `results/calibration.json` and `results/allocations.csv`. |
