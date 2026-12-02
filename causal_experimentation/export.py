"""Construction of the exported CSV tables."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .experiments import ExperimentCache
from .models import ASSIGNMENTS, ModelSpace, Primitives
from .solver import BudgetSolution, Evaluation

POLICY_SUFFIX = {"p0": "no_policy", "p1": "policy1", "p2": "policy2", "p12": "both_policies"}


def policy_suffix(name: str) -> str:
    return POLICY_SUFFIX.get(name, name)


def strategy_columns(space: ModelSpace) -> list[str]:
    return ["probability_no_investment"] + [
        f"probability_invest_{policy_suffix(name)}" for name, _ in space.policies]


def alloc_columns(space: ModelSpace) -> list[str]:
    return ["n_o"] + [f"n_{r}" for r in space.relationship_names]


def binary_entropy(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    for x in (p, 1 - p):
        mask = x > 0
        out[mask] -= x[mask] * np.log(x[mask])
    return out


# --------------------------------------------------------------------------
def allocations_table(cache: ExperimentCache, space: ModelSpace, cal) -> pd.DataFrame:
    df = pd.DataFrame(cache.alloc_array, columns=alloc_columns(space))
    df.insert(0, "allocation_id", np.arange(cache.n_alloc))
    df["total_experimental_scale"] = cache.alloc_array.sum(axis=1)
    df["experimentation_cost"] = cache.cost
    df["cost_units"] = cache.cost_units
    df["experiment_type"] = [cache.experiment_type(a) for a in range(cache.n_alloc)]
    df["number_of_signal_realizations"] = cache.n_rows
    df["tie_break_rank"] = cache.tie_rank
    for label, mask in cache.feasible.items():
        df[f"feasible_budget_{label}"] = mask
    return df


def model_policy_table(space: ModelSpace, prims: Primitives) -> pd.DataFrame:
    PI, U = prims.array("PI"), prims.array("U")
    rows = []
    for m in space.models:
        row = {"model_id": m.model_id, "theory_id": m.theory, "parameterization_id": m.h,
               "initially_considered": bool(space.initial_mask[m.model_id])}
        for k, (name, _) in enumerate(space.policies):
            row[f"pi_{policy_suffix(name)}"] = PI[m.model_id, k]
        for r, name in enumerate(space.relationship_names):
            row[f"H_{name}"] = int(space.H[m.model_id, r])
        row["U_no_investment"] = U[m.model_id, 0]
        for k, (name, _) in enumerate(space.policies):
            row[f"U_invest_{policy_suffix(name)}"] = U[m.model_id, k + 1]
        rows.append(row)
    return pd.DataFrame(rows)


def prior_columns(ev: Evaluation) -> pd.DataFrame:
    P = len(ev.priors)
    j = np.array([p.j if p.j is not None else (np.nan,) * 3 for p in ev.priors], dtype=float)
    w = np.stack([p.w for p in ev.priors])
    df = pd.DataFrame({"prior_id": [p.prior_id for p in ev.priors]})
    for k in range(3):
        df[f"j{k + 1}"] = j[:, k]
    for k in range(3):
        df[f"w{k + 1}"] = w[:, k]
    return df


def prior_table(ev: Evaluation, space: ModelSpace, cal) -> pd.DataFrame:
    df = prior_columns(ev)
    if df["j1"].notna().all():
        for k in range(3):
            df[f"j{k + 1}"] = df[f"j{k + 1}"].astype(int)
    df["entropy"] = [p.entropy for p in ev.priors]
    df["normalized_entropy"] = [p.normalized_entropy for p in ev.priors]
    mu = np.stack([p.mu for p in ev.priors])
    for m in space.models:
        df[f"mu_{m.column}"] = mu[:, m.model_id]
    d = cal.fl("d")
    mu_d = np.where(mu > d, mu, 0.0)
    mu_d /= mu_d.sum(axis=1, keepdims=True)
    for r, name in enumerate(space.relationship_names):
        df[f"ancestry_prob_full_{name}"] = mu @ space.H[:, r]
        df[f"ancestry_prob_considered_{name}"] = mu_d @ space.H[:, r]
    for r, name in enumerate(space.relationship_names):
        df[f"ancestry_entropy_full_{name}"] = binary_entropy(df[f"ancestry_prob_full_{name}"])
        df[f"ancestry_entropy_considered_{name}"] = binary_entropy(df[f"ancestry_prob_considered_{name}"])
    labels = ["no_investment"] + [f"invest_{policy_suffix(n)}" for n, _ in space.policies]
    for s, lab in enumerate(labels):
        df[f"baseline_value_{lab}"] = ev.baseline_values[:, s]
    df["baseline_optimal_strategy"] = ev.baseline_strategy
    return df


def _baseline_gap(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def optimal_table(ev: Evaluation, solutions: dict, cache: ExperimentCache,
                  space: ModelSpace, cal) -> pd.DataFrame:
    base = prior_columns(ev)
    mu = np.stack([p.mu for p in ev.priors])
    for k, idx in enumerate(space.initial):
        base[f"mu_theta{k + 1}"] = mu[:, idx]
    base["entropy"] = [p.entropy for p in ev.priors]
    base["normalized_entropy"] = [p.normalized_entropy for p in ev.priors]
    kappa_o, kappa_i = cal.num("kappa_o"), cal.num("kappa_I")
    frames = []
    P = len(ev.priors)
    rows = np.arange(P)
    for label, sol in solutions.items():
        sel = sol.selected
        n = cache.alloc_array[sel]
        df = base.copy()
        df["experiment_budget"] = sol.budget
        df["allocation_id"] = sel
        for k, col in enumerate(alloc_columns(space)):
            df[col] = n[:, k]
        df["total_experimental_scale"] = n.sum(axis=1)
        obs = np.array([float(kappa_o * int(x)) for x in n[:, 0]])
        intv = np.array([float(kappa_i * int(x)) for x in n[:, 1:].sum(axis=1)])
        total = np.array([float(cache.cost_exact[a]) for a in sel])
        df["total_expenditure"] = total
        df["observational_expenditure"] = obs
        df["interventional_expenditure"] = intv
        with np.errstate(invalid="ignore", divide="ignore"):
            df["interventional_expenditure_share"] = np.where(total > 0, intv / np.where(total > 0, total, 1), np.nan)
        df["budget_utilization"] = total / sol.budget
        df["optimal_value"] = sol.optimal_value
        df["baseline_value"] = sol.baseline_value
        df["gross_value"] = ev.gross[rows, sel]
        df["net_value_of_experimentation"] = sol.optimal_value - sol.baseline_value
        df["number_of_cooptimal_allocations"] = sol.n_cooptimal
        df["cooptimal_allocation_ids"] = [";".join(map(str, np.flatnonzero(c))) for c in sol.cooptimal]
        df["optimality_gap"] = sol.gap
        df["baseline_optimal_strategy"] = ev.baseline_strategy
        df["baseline_payoff_gap"] = _baseline_gap(ev.baseline_values)
        df["expected_consideration_set_size"] = ev.exp_size[rows, sel]
        df["probability_reconsideration"] = ev.p_recon[rows, sel]
        df["expected_number_reconsidered"] = ev.exp_n_recon[rows, sel]
        df["probability_model_exclusion"] = ev.p_excl[rows, sel]
        df["probability_strategy_change"] = ev.p_change[rows, sel]
        df["probability_investment"] = ev.p_invest[rows, sel]
        for s, col in enumerate(strategy_columns(space)):
            df[col] = ev.p_strategy[rows, sel, s]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    order = np.lexsort((out["experiment_budget"].to_numpy(),
                        np.arange(len(out)) % P))
    return out.iloc[order].reset_index(drop=True)


def allocation_values_table(ev: Evaluation, solutions: dict, cache: ExperimentCache,
                            space: ModelSpace) -> pd.DataFrame:
    P, A = ev.net.shape
    w = np.stack([p.w for p in ev.priors])
    df = pd.DataFrame({
        "prior_id": np.repeat([p.prior_id for p in ev.priors], A),
        "w1": np.repeat(w[:, 0], A), "w2": np.repeat(w[:, 1], A), "w3": np.repeat(w[:, 2], A),
        "allocation_id": np.tile(np.arange(A), P)})
    for k, col in enumerate(alloc_columns(space)):
        df[col] = np.tile(cache.alloc_array[:, k], P)
    df["experimentation_cost"] = np.tile(cache.cost, P)
    df["gross_expected_value"] = ev.gross.ravel()
    df["net_expected_value"] = ev.net.ravel()
    df["gain_relative_to_no_experimentation"] = (ev.net - ev.net[:, [cache.zero_index]]).ravel()
    for label, mask in cache.feasible.items():
        df[f"feasible_budget_{label}"] = np.tile(mask, P)
    for label, sol in solutions.items():
        df[f"optimal_budget_{label}"] = sol.cooptimal.ravel()
    for label, sol in solutions.items():
        selected = np.zeros((P, A), dtype=bool)
        selected[np.arange(P), sol.selected] = True
        df[f"selected_budget_{label}"] = selected.ravel()
    return df


def model_consideration_table(ev: Evaluation, solutions: dict, space: ModelSpace) -> pd.DataFrame:
    P, M = len(ev.priors), space.n_models
    mu = np.stack([p.mu for p in ev.priors])
    frames = []
    for label, sol in solutions.items():
        frames.append(pd.DataFrame({
            "prior_id": np.repeat([p.prior_id for p in ev.priors], M),
            "experiment_budget": sol.budget,
            "model_id": np.tile(np.arange(M), P),
            "theory_id": np.tile([m.theory for m in space.models], P),
            "parameterization_id": np.tile([m.h for m in space.models], P),
            "initially_considered": np.tile(space.initial_mask, P),
            "prior_probability": mu.ravel(),
            "probability_considered_after_experimentation":
                ev.p_model[np.arange(P), sol.selected, :].ravel()}))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["prior_id", "experiment_budget", "model_id"], kind="stable").reset_index(drop=True)


def allocation_summary(opt: pd.DataFrame, cache: ExperimentCache, space: ModelSpace):
    cols = alloc_columns(space)
    rows, type_rows = [], []
    for budget, group in opt.groupby("experiment_budget", sort=True):
        n_grid = len(group)
        for alloc_id, g in group.groupby("allocation_id", sort=True):
            row = {"experiment_budget": budget, "allocation_id": alloc_id}
            row.update({c: int(cache.alloc_array[alloc_id, k]) for k, c in enumerate(cols)})
            row["experiment_type"] = cache.experiment_type(alloc_id)
            row["number_of_grid_points"] = len(g)
            row["share_of_grid_points"] = len(g) / n_grid
            row["mean_total_expenditure"] = g["total_expenditure"].mean()
            row["mean_net_value_of_experimentation"] = g["net_value_of_experimentation"].mean()
            row["mean_probability_reconsideration"] = g["probability_reconsideration"].mean()
            row["mean_probability_strategy_change"] = g["probability_strategy_change"].mean()
            rows.append(row)
        types = group["allocation_id"].map(cache.experiment_type)
        for t in ("No experimentation", "Observational only", "Interventional only", "Mixed experimentation"):
            k = int((types == t).sum())
            type_rows.append({"experiment_budget": budget, "experiment_type": t,
                              "number_of_grid_points": k, "share_of_grid_points": k / n_grid})
    return pd.DataFrame(rows), pd.DataFrame(type_rows)


def boundary_cases_table(validator) -> pd.DataFrame:
    rows = []
    for c in validator.boundary_cases + validator.strategy_ties:
        row = {k: (str(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in c.items()}
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Likelihood matrices
# --------------------------------------------------------------------------
def export_likelihoods(cache: ExperimentCache, obs, space: ModelSpace, cal, root) -> list:
    """Write every likelihood matrix used by the solver; returns the written paths."""
    import json
    from pathlib import Path

    root = Path(root)
    for sub in ("observational_scales", "interventional", "joint"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    model_cols = [m.column for m in space.models]
    written = []

    def save(df, path):
        df.to_csv(path, index=False, na_rep="NA")
        written.append(path)

    xs = np.array([list(z) for z in ASSIGNMENTS])
    base = pd.DataFrame({"signal_id": np.arange(len(xs)), "X1": xs[:, 0], "X2": xs[:, 1], "XD": xs[:, 2]})
    save(pd.concat([base, pd.DataFrame(obs.base, columns=obs.parameterizations)], axis=1),
         root / "observational_base.csv")
    save(pd.concat([base, pd.DataFrame(obs.models, columns=model_cols)], axis=1), root / "observational_models.csv")
    meta = {
        "true_observational_parameterization": obs.true_parameterization,
        "note_true_distribution": f"Column {obs.true_parameterization} of observational_base.csv is the true "
                                  "observational distribution. It is used only for objective learning "
                                  "diagnostics; the DM's experimentation problem uses her subjective prior.",
        "observational_signal_order": "signal_id z = 4*X1 + 2*X2 + XD: 000,001,010,011,100,101,110,111",
        "parameterization_order": obs.parameterizations,
        "observational_scales": "observation_t is the signal_id of draw t; ordered sequences in "
                                "lexicographic order; no count aggregation, no multinomial coefficient",
        "joint_files": "rows = ordered observational sequence (outer) x interventional outcomes (inner); "
                       "y_ij = NA when the experiment is inactive",
        "model_columns": model_cols,
        "precision": "floats written with full double precision (shortest round-trip representation)",
    }
    with open(root / "observational_base_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    written.append(root / "observational_base_metadata.json")

    for n_o in range(cache.max_n_o + 1):
        seqs = cache.obs_signals[n_o]
        df = pd.DataFrame({"signal_id": np.arange(len(seqs))})
        for t in range(n_o):
            df[f"observation_{t + 1}"] = seqs[:, t]
        save(pd.concat([df, pd.DataFrame(cache.obs_lik[n_o], columns=model_cols)], axis=1),
             root / "observational_scales" / f"n_o_{n_o}.csv")

    feasible_scales = {(r, int(n)) for a in cache.alloc_array for r, n in enumerate(a[1:]) if n > 0}
    for (r, n) in sorted(feasible_scales):
        i, j = space.relationships[r]
        mat = cache.int_lik[(r, n)]
        df = pd.DataFrame({"relationship": f"{i}->{j}", "relationship_id": space.relationship_names[r],
                           "scale": n, "type_I_error_alpha": cache.rates.alpha(n),
                           "type_II_error_beta": cache.rates.beta(n), "y": [0, 1]})
        save(pd.concat([df, pd.DataFrame(mat, columns=model_cols)], axis=1),
             root / "interventional" / f"rel_{space.relationship_names[r]}_scale_{n}.csv")

    index_rows = []
    for a in range(cache.n_alloc):
        blk = cache.block(a)
        n = cache.alloc_array[a]
        df = pd.DataFrame({"allocation_id": a, "joint_signal_id": np.arange(cache.n_rows[a])})
        for t in range(n[0]):
            df[f"observation_{t + 1}"] = cache.signal_obs[blk, t]
        for r, nm in enumerate(space.relationship_names):
            df[f"y_{nm}"] = pd.array(np.where(cache.signal_y[blk, r] >= 0, cache.signal_y[blk, r], 0),
                                     dtype="Int64")
            df.loc[cache.signal_y[blk, r] < 0, f"y_{nm}"] = pd.NA
        fname = cache.allocation_filename(a)
        save(pd.concat([df, pd.DataFrame(cache.L[blk], columns=model_cols)], axis=1), root / "joint" / fname)
        row = {"allocation_id": a}
        row.update({c: int(n[k]) for k, c in enumerate(alloc_columns(space))})
        row.update({"experimentation_cost": cache.cost[a], "number_of_signals": int(cache.n_rows[a]),
                    "number_of_models": space.n_models})
        for label, mask in cache.feasible.items():
            row[f"feasible_budget_{label}"] = bool(mask[a])
        row["likelihood_filename"] = f"joint/{fname}"
        index_rows.append(row)
    save(pd.DataFrame(index_rows), root / "likelihood_index.csv")
    return written



def contingent_strategy_table(audit: pd.DataFrame, opt: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    """Post-experiment optimal strategy after each signal of the selected allocation.

    One row per prior and budget.  For allocations with a single active
    interventional test and no observational draws (the only kind that is optimal
    under the benchmark), the strategy after y = 1 and y = 0 and the subjective
    signal probabilities are reported; other allocations are flagged.
    """
    rows = []
    base = pd.concat([opt, uni], ignore_index=True)
    base["prior_key"] = base["prior_id"].astype(str)
    a = audit.copy()
    a["prior_key"] = a["prior_id"].astype(str)
    groups = {k: g for k, g in a.groupby(["prior_key", "experiment_budget"])}
    for _, r in base.iterrows():
        g = groups[(r["prior_key"], r["experiment_budget"])]
        rec = {"prior_id": r["prior_id"], "w1": r["w1"], "w2": r["w2"], "w3": r["w3"],
               "experiment_budget": r["experiment_budget"], "allocation_id": r["allocation_id"],
               "allocation": g["allocation"].iloc[0],
               "baseline_strategy": int(r["baseline_optimal_strategy"])}
        tests = g["interventional_outcomes"].str.split("=").str[0].unique()
        if len(g) == 1:
            rec.update(design="no experiment", test="", strategy_after_y1=np.nan, probability_y1=np.nan,
                       strategy_after_y0=np.nan, probability_y0=np.nan)
        elif len(g) == 2 and len(tests) == 1 and (g["ordered_observations"].fillna("") == "").all():
            y1 = g[g["interventional_outcomes"].str.endswith("=1")].iloc[0]
            y0 = g[g["interventional_outcomes"].str.endswith("=0")].iloc[0]
            rec.update(design="single interventional test", test=tests[0],
                       strategy_after_y1=int(y1["posterior_optimal_strategy"]),
                       probability_y1=y1["predictive_probability"],
                       strategy_after_y0=int(y0["posterior_optimal_strategy"]),
                       probability_y0=y0["predictive_probability"])
        else:
            rec.update(design="other (see signal audit)", test="", strategy_after_y1=np.nan, probability_y1=np.nan,
                       strategy_after_y0=np.nan, probability_y0=np.nan)
        rows.append(rec)
    out = pd.DataFrame(rows)
    for col in ("strategy_after_y1", "strategy_after_y0"):
        out[col] = out[col].astype("Int64")
    return out
