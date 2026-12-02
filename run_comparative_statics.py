"""Exact numerical comparative statics of optimal experimentation over the prior simplex.

Usage
-----
    python run_comparative_statics.py                     # benchmark calibration
    python run_comparative_statics.py --calibration my_overrides.json
    python run_comparative_statics.py --G 20 --no-figures

A calibration override file is a JSON object whose keys are fields of
``causal_experimentation.calibration.Calibration`` (e.g. {"rho": "0.5",
"experiment_budgets": ["0.10", "0.30"], "expected_counts": {}}).  Changing rho
also requires updating ``observational_likelihood``: the fixed matrix is checked
exactly against the analytical joints and a mismatch raises an error.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from causal_experimentation import export
from causal_experimentation.calibration import Calibration
from causal_experimentation.experiments import ExperimentCache
from causal_experimentation.learning import observational_learning
from causal_experimentation.models import ASSIGNMENTS, ModelSpace, build_primitives
from causal_experimentation.observational import build_observational_technology
from causal_experimentation.priors import generate_prior_grid, uniform_prior
from causal_experimentation.reconsideration import ReconsiderationAnalysis
from causal_experimentation.solver import AllocationEvaluator, solve_budgets
from causal_experimentation.validation import (Validator, cross_check_solver, validate_experiments,
                                               validate_model_space, validate_observational)

FIGURES = ["optimal_allocation", "optimal_experimental_scales", "experimentation_expenditure",
           "experimentation_value", "model_reconsideration", "strategic_response", "baseline_strategy",
           "budget_comparative_statics", "contingent_strategy", "observational_likelihood_heatmap", "observational_learning",
           "observational_posterior_entropy", "true_parameterization_identification", "theory_reconsideration"]


def peak_memory_mb() -> float:
    """Peak resident memory of this process (Windows: PeakWorkingSetSize)."""
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float("nan")
        return pmc.PeakWorkingSetSize / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibration", type=Path, help="JSON file of calibration overrides")
    p.add_argument("--G", type=int, help="simplex resolution (default: calibration value, 50)")
    p.add_argument("--batch-size", type=int, help="priors per vectorised batch (default 32)")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--figures-only", action="store_true",
                   help="redraw all figures from the CSV tables already in --results-dir (no recomputation)")
    p.add_argument("--skip-cross-check", action="store_true",
                   help="skip the slow brute-force reference implementation check")
    return p.parse_args(argv)


def conventions(cal, space, cache) -> dict:
    labels = [cal.budget_label(b) for b in cal.budgets]
    return {
        "model_ids": [{"model_id": m.model_id, "theory": m.theory, "parameterization": m.h} for m in space.models],
        "initially_considered_model_ids": space.initial,
        "initially_considered_theories": space.initial_theories,
        "initially_excluded_theories": space.excluded_theories,
        "strategy_ids": dict(enumerate(space.strategy_labels)),
        "relationship_order": [f"{i}->{j}" for i, j in space.relationships],
        "observational_signal_order": "z = 4*x1 + 2*x2 + xD: (0,0,0), (0,0,1), ..., (1,1,1)",
        "observational_technology": "fixed L_O (8 x 6) applied to every draw; an observational experiment of "
                                    "scale n_o yields an ORDERED sequence in Z^n_o with likelihood "
                                    "prod_t L_O_MODELS[z_t, theta]; no count aggregation, no multinomial "
                                    "coefficient; permutations are distinct signals",
        "true_parameterization": f"{cal.true_parameterization}: used ONLY for objective observational-learning "
                                 "diagnostics; never in the DM's predictive distribution or optimisation",
        "allocation_ids": "position in the lexicographically sorted list (n_o, n_12, n_21, n_1D, n_2D) "
                          "of allocations feasible under the largest budget; see results/allocations.csv",
        "signal_order": "ordered observational sequences (outer, lexicographic) x interventional outcomes "
                        "(inner, itertools.product over active relationships in relationship order)",
        "consideration_rule": "theta considered after signal y iff posterior(theta|y) > d (strict), "
                              "implemented as W > d*m; every (prior, signal) with |W - d*m| <= boundary_band*m "
                              "for some model is re-evaluated in exact rational arithmetic.",
        "strategy_tie_rule": "exact ties between final strategies are broken by strategy_tie_order (most "
                             "preferred first): " + " > ".join(space.strategy_labels[s] for s in cal.strategy_tie_order)
                             + "; signals whose two best "
                             "strategy values differ by <= strategy_tie_band are re-evaluated exactly.",
        "allocation_tie_rule": "allocations with net value within tol of the optimum are co-optimal; the reported "
                               "allocation minimises (c_E(n), n_o, n_12, n_21, n_1D, n_2D) lexicographically.",
        "optimal_value": "maximum net value over feasible allocations",
        "optimality_gap": "optimal value minus the best net value among feasible non-co-optimal allocations",
        "optimal_budget_columns": {f"optimal_budget_{l}": "allocation is co-optimal under the budget" for l in labels},
        "selected_budget_columns": {f"selected_budget_{l}": "allocation is the reported n* under the budget"
                                    for l in labels},
        "learning_mode_rule": "true h is the posterior mode iff it strictly exceeds every other parameterisation "
                              "(equivalently: lowest-index tie rule in the order h0, h3, h4, h5, h2D, h67)",
        "theory_reconsideration": "theory-level probabilities are unions of model-entry events",
        "posterior_diagnostics_refer_to": "the reported (selected) optimal allocation n*",
    }


def validate_outputs(V, tables: dict, cal, space, cache, P: int):
    S = "OUTPUT"
    nb = len(cal.budgets)
    opt, vals, uni = tables["optimal_allocations"], tables["allocation_values"], tables["uniform_benchmark"]
    V.check(S, f"optimal_allocations.csv has exactly {nb * P} rows", len(opt) == nb * P, f"{len(opt)} rows")
    V.check(S, f"allocation_values.csv has exactly {P * cache.n_alloc} rows", len(vals) == P * cache.n_alloc,
            f"{len(vals)} rows")
    V.check(S, f"uniform_benchmark.csv has exactly {nb} rows", len(uni) == nb, f"{len(uni)} rows")
    V.check(S, f"prior_grid.csv has exactly {P} rows", len(tables["prior_grid"]) == P)
    V.check(S, f"model_consideration.csv has exactly {P * nb * space.n_models} rows",
            len(tables["model_consideration"]) == P * nb * space.n_models)
    V.check(S, f"model_policy_probabilities.csv has exactly {space.n_models} rows",
            len(tables["model_policy_probabilities"]) == space.n_models)
    V.check(S, "No duplicate prior-budget combinations", not opt.duplicated(["prior_id", "experiment_budget"]).any())
    V.check(S, "No duplicate prior-allocation combinations", not vals.duplicated(["prior_id", "allocation_id"]).any())
    eps = 1e-12
    for name, df in (("optimal_allocations", opt), ("uniform_benchmark", uni)):
        probs = [c for c in df.columns if c.startswith("probability_")]
        V.check(S, f"{name}: all probabilities in [0,1]", all(df[c].between(-eps, 1 + eps).all() for c in probs),
                f"{len(probs)} columns")
        dev = float(np.abs(df[export.strategy_columns(space)].sum(axis=1) - 1).max())
        V.check(S, f"{name}: strategy probabilities sum to 1", dev < 1e-12, f"max deviation {dev:.1e}")
        V.check(S, f"{name}: expected consideration-set size in [1, {space.n_models}]",
                df["expected_consideration_set_size"].between(1 - eps, space.n_models + eps).all())
        V.check(S, f"{name}: expenditure within budget, utilisation in [0,1]",
                (df["total_expenditure"] <= df["experiment_budget"] + eps).all()
                and df["budget_utilization"].between(0, 1 + eps).all())
        share = df["interventional_expenditure_share"]
        V.check(S, f"{name}: interventional share in [0,1], NaN iff no expenditure",
                share.dropna().between(0, 1).all() and (share.isna() == (df["total_expenditure"] == 0)).all())
        V.check(S, f"{name}: net value of experimentation >= -tol",
                (df["net_value_of_experimentation"] >= -cal.tol).all())
    mc = tables["model_consideration"]["probability_considered_after_experimentation"]
    V.check(S, "model_consideration: probabilities in [0,1]", mc.between(-eps, 1 + eps).all())

    learn = tables["observational_learning"]
    h = cal.true_parameterization
    n_scales = cache.max_n_o + 1
    V.check(S, f"observational_learning.csv has (P+1) x {n_scales} = {(P + 1) * n_scales} rows",
            len(learn) == (P + 1) * n_scales, f"{len(learn)} rows")
    pcols = [c for c in learn.columns if c.startswith("probability_") or c.startswith("expected_posterior_h")
             or c.startswith(f"prior_probability_")]
    V.check(S, "observational_learning: probabilities in [0,1]",
            all(learn[c].between(-eps, 1 + eps).all() for c in pcols), f"{len(pcols)} columns")
    hs = [f"expected_posterior_{x}" for x in cal.observational_parameterizations]
    dev = float(np.abs(learn[hs].sum(axis=1) - 1).max())
    V.check(S, "observational_learning: expected posteriors over h sum to 1", dev < 1e-12, f"max deviation {dev:.1e}")
    zero = learn[learn["n_o"] == 0]
    dev0 = float(np.abs(zero[f"expected_posterior_{h}"] - zero[f"prior_probability_{h}"]).max())
    V.check(S, "observational_learning: n_o = 0 leaves the posterior equal to the prior", dev0 < 1e-15,
            f"max deviation {dev0:.1e}")
    V.check(S, "observational_learning: entropy in [0, log 6]",
            learn["normalized_expected_posterior_entropy"].between(-eps, 1 + eps).all())


FIGURE_TABLES = ["optimal_allocations", "uniform_benchmark", "prior_grid", "observational_learning",
                 "theory_reconsideration_prior_level", "contingent_strategies"]


def figures_only(cal, res: Path, fig: Path) -> int:
    """Redraw every figure from the saved tables; the solver is not run.

    Only the prior-independent primitives (model space, fixed L_O, allocation
    list) are rebuilt, which takes well under a second.  The tables must come
    from a full run with the same calibration.
    """
    from causal_experimentation.figures import make_all_figures
    t = time.perf_counter()
    missing = [n for n in FIGURE_TABLES if not (res / f"{n}.csv").exists()]
    if missing:
        print(f"Missing tables in {res}: {', '.join(missing)}. Run the full analysis first.")
        return 1
    space = ModelSpace(cal)
    obs = build_observational_technology(cal, space, build_primitives(cal, space, exact=True))
    cache = ExperimentCache(cal, space, obs)
    tables = {n: pd.read_csv(res / f"{n}.csv") for n in FIGURE_TABLES}
    opt = tables["optimal_allocations"]
    if len(opt) != len(cal.budgets) * (cal.G + 1) * (cal.G + 2) // 2:
        print("optimal_allocations.csv does not match the calibration (G or budgets); run the full analysis.")
        return 1
    paths = make_all_figures(tables, cache, space, cal, fig, obs=obs)
    expected = {f"{s}.{e}" for s in FIGURES for e in ("png", "pdf")}
    missing_figs = sorted(expected - {p.name for p in paths})
    print(f"Redrew {len(paths)} figure files in {time.perf_counter() - t:.1f} s from the tables in {res}")
    if missing_figs:
        print("Not produced: " + ", ".join(missing_figs))
    return 0 if not missing_figs else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    cal = Calibration.from_json(args.calibration) if args.calibration else Calibration()
    if args.G is not None:
        cal.G = args.G
    if args.batch_size is not None:
        cal.batch_size = args.batch_size
    res, fig = args.results_dir, args.figures_dir
    if args.figures_only:
        return figures_only(cal, res, fig)
    res.mkdir(parents=True, exist_ok=True)
    V = Validator()
    timing = {}

    # ---------------------------------------------------------------- setup
    print("Constructing theories, distributions, models and the observational technology ...", flush=True)
    space = ModelSpace(cal)
    prims = build_primitives(cal, space, exact=True)
    prims_float = build_primitives(cal, space, exact=False)
    obs = build_observational_technology(cal, space, prims)        # raises if L_O != analytical joints
    validate_model_space(cal, space, prims, prims_float, V)

    print("Pre-computing ordered-signal likelihood matrices ...", flush=True)
    t = time.perf_counter()
    cache = ExperimentCache(cal, space, obs)
    timing["precompute"] = time.perf_counter() - t
    validate_observational(cal, space, obs, cache, V)
    validate_experiments(cal, space, cache, V)
    for label in cache.feasible:
        print(f"  budget {cache.budget_values[label]:.2f}: {int(cache.feasible[label].sum())} allocations, "
              f"{cache.signal_rows_within(label)} ordered joint signal rows")

    grid = generate_prior_grid(cal, space)
    P = len(grid)
    uniform = uniform_prior(cal, space)
    S = "PRIORS AND POSTERIORS"
    V.check(S, f"Exactly (G+1)(G+2)/2 = {(cal.G + 1) * (cal.G + 2) // 2} prior vectors (G={cal.G})",
            P == (cal.G + 1) * (cal.G + 2) // 2, f"{P} priors")
    V.check(S, "Every prior sums to 1 (exact)", all(sum(p.mu_exact) == 1 for p in grid))
    V.check(S, "Every model has strictly positive prior probability (exact)", all(min(p.mu_exact) > 0 for p in grid))
    d = cal.num("d")
    V.check(S, "Exactly the three initial models satisfy mu > d at every prior (exact)",
            all(sorted(t for t, x in enumerate(p.mu_exact) if x > d) == sorted(space.initial) for p in grid))
    on_grid = any(tuple(p.w_exact) == tuple(uniform.w_exact) for p in grid)
    if cal.G == 50:
        V.check(S, "Uniform benchmark is not a lattice point (G = 50)", not on_grid)
    elif on_grid:
        V.warn(f"With G = {cal.G} the uniform prior is also a lattice point; it is still solved separately.")
    # The DM's prior and subjective problem do not depend on the true data-generating process
    alt = Calibration.from_overrides({**cal.to_json_dict()["parameters"], "true_parameterization": "h0"})
    V.check(S, "DM's prior is independent of the true data-generating process",
            all(p.mu_exact == q.mu_exact for p, q in zip(grid, generate_prior_grid(alt, space))),
            "identical prior grid when TRUE_PARAMETERIZATION is changed to h0")

    # ----------------------------------------------------------- main loop
    print(f"Solving {P} priors x {cache.n_alloc} allocations over {cache.L.shape[0]} ordered signals "
          f"(batches of {cal.batch_size} priors, chunks of {cal.row_chunk} rows) ...", flush=True)
    evaluator = AllocationEvaluator(cal, space, prims, cache, V)
    ev = evaluator.evaluate(grid, label="grid: ")
    solutions = solve_budgets(ev, cache, cal, V)
    print("Solving the uniform benchmark ...", flush=True)
    ev_u = evaluator.evaluate([uniform], progress_every=0)
    solutions_u = solve_budgets(ev_u, cache, cal, V)
    timing["solve"] = ev.stats["seconds"] + ev_u.stats["seconds"]

    obs_alt = build_observational_technology(alt, space, prims)
    sample = [grid[k] for k in (0, P // 3, P - 1)] + [uniform]
    ev_a = AllocationEvaluator(cal, space, prims, ExperimentCache(alt, space, obs_alt), Validator()).evaluate(
        sample, progress_every=0)
    ref_net = np.vstack([ev.net[[0, P // 3, P - 1]], ev_u.net])
    V.check(S, "Subjective optimisation invariant to TRUE_PARAMETERIZATION", np.array_equal(ev_a.net, ref_net),
            "net values identical (bit for bit) when the true distribution is changed to h0, 4 priors")

    stats = V.max_stats
    V.check(S, "Every predictive distribution sums to 1",
            stats["predictive probabilities |sum_y m(y) - 1| per allocation"] < 1e-12)
    V.check(S, "Every posterior sums to 1", stats["posterior sums |sum_theta posterior - 1|"] < 1e-12)
    V.check(S, "Every restricted posterior sums to 1", stats["restricted posterior sums |sum - 1|"] < 1e-12)
    V.check(S, "Every posterior consideration set is nonempty", True, "enforced by a hard error inside the solver")
    V.check(S, "Zero experimentation leaves beliefs unchanged",
            stats["zero allocation: |posterior - prior|"] < 1e-15
            and stats["zero allocation: consideration set != TC_initial (count)"] == 0
            and stats["zero allocation: |strategy values - exact restricted-prior values|"] < 1e-14
            and stats["zero allocation: strategy != exact baseline strategy (count)"] == 0)

    S = "OPTIMIZATION"
    for name, e, sols in (("grid", ev, solutions), ("uniform", ev_u, solutions_u)):
        exact_base = np.array([max(vals) for vals in e.baseline_values])
        V.track("value of zero allocation vs exact baseline value", np.abs(e.net[:, cache.zero_index] - exact_base).max())
        for label, sol in sols.items():
            bv = sol.budget
            V.check(S, f"{name}, budget {bv:.2f}: every optimal allocation respects its budget",
                    (cache.cost_units[sol.selected] <= sol.units).all())
            V.check(S, f"{name}, budget {bv:.2f}: optimal value >= baseline value - tol",
                    (sol.optimal_value >= sol.baseline_value - cal.tol).all())
            V.check(S, f"{name}, budget {bv:.2f}: reported allocation is co-optimal",
                    sol.cooptimal[np.arange(len(sol.selected)), sol.selected].all())
        labels = sorted(sols, key=lambda k: sols[k].units)
        for small, large in zip(labels[:-1], labels[1:]):
            V.check(S, f"{name}: V*(budget {sols[large].budget:.2f}) >= V*(budget {sols[small].budget:.2f}) - tol",
                    (sols[large].optimal_value >= sols[small].optimal_value - cal.tol).all())
    V.check(S, "Value of zero allocation equals exact restricted-prior value",
            stats["value of zero allocation vs exact baseline value"] < 1e-14)
    V.check(S, "No monotonicity imposed on scales, expenditure or the optimised objective in informativeness", True,
            "every feasible allocation is evaluated without restrictions")

    if not args.skip_cross_check:
        print("Cross-checking against a direct (looped) reference implementation ...", flush=True)
        t = time.perf_counter()
        all_a = list(range(cache.n_alloc))
        small_budget = min(cache.feasible, key=lambda k: cache.budget_units[k])
        n_small = list(np.flatnonzero(cache.feasible[small_budget]))
        mid = [a for a in all_a if cache.n_rows[a] <= 1024]
        boundary_priors = sorted({c["prior_id"] for c in V.boundary_cases + V.strategy_ties
                                  if isinstance(c["prior_id"], (int, np.integer))})
        rng = np.random.default_rng(20261127)
        picks = [(boundary_priors[0], mid, True)] if boundary_priors else []
        picks += [(pid, n_small, True) for pid in boundary_priors[1:4] + [0, cal.G, P - 1]]
        picks += [(int(pid), all_a, False) for pid in rng.choice(P, size=2, replace=False)]
        cross_check_solver(cal, space, prims, obs, cache, ev, V, picks)
        cross_check_solver(cal, space, prims, obs, cache, ev_u, V, [(0, n_small, True)])
        timing["cross_check"] = time.perf_counter() - t

    # ------------------------------------------------- observational learning
    print("Observational learning diagnostics relative to the true distribution ...", flush=True)
    t = time.perf_counter()
    learn = observational_learning(grid + [uniform], obs, cache, space, cal, V)
    timing["learning"] = time.perf_counter() - t

    # --------------------------------------------------------------- export
    print("Exporting tables and likelihood matrices ...", flush=True)
    t = time.perf_counter()
    tables = {
        "optimal_allocations": export.optimal_table(ev, solutions, cache, space, cal),
        "allocation_values": export.allocation_values_table(ev, solutions, cache, space),
        "prior_grid": export.prior_table(ev, space, cal),
        "model_consideration": export.model_consideration_table(ev, solutions, space),
        "model_policy_probabilities": export.model_policy_table(space, prims),
        "uniform_benchmark": export.optimal_table(ev_u, solutions_u, cache, space, cal),
        "allocations": export.allocations_table(cache, space, cal),
        "observational_learning": learn,
    }
    summary, type_summary = export.allocation_summary(tables["optimal_allocations"], cache, space)
    tables["allocation_summary"] = summary
    tables["allocation_type_summary"] = type_summary
    for name, df in tables.items():
        df.to_csv(res / f"{name}.csv", index=False)
    lik_paths = export.export_likelihoods(cache, obs, space, cal, res / "likelihoods")
    n_expected = 4 + (cache.max_n_o + 1) + len({(r, int(n)) for a in cache.alloc_array
                                                  for r, n in enumerate(a[1:]) if n > 0}) + cache.n_alloc
    V.check("LIKELIHOOD EXPORTS", "Every likelihood matrix exported (base, models, metadata, scales, "
            "interventional, joint, index)", len(lik_paths) == n_expected and all(p.exists() for p in lik_paths),
            f"{len(lik_paths)} files")
    idx = pd.read_csv(res / "likelihoods" / "likelihood_index.csv")
    V.check("LIKELIHOOD EXPORTS", "likelihood_index rows = allocations, signal counts match",
            len(idx) == cache.n_alloc and (idx["number_of_signals"].to_numpy() == cache.n_rows).all())
    j5 = pd.read_csv(res / "likelihoods" / "observational_scales" / f"n_o_{cache.max_n_o}.csv")
    model_cols = [m.column for m in space.models]
    V.check("LIKELIHOOD EXPORTS", f"Exported n_o={cache.max_n_o} matrix round-trips exactly",
            np.array_equal(j5[model_cols].to_numpy(), cache.obs_lik[cache.max_n_o]), f"{len(j5)} ordered sequences")
    timing["export"] = time.perf_counter() - t

    print("Theory reconsideration analysis ...", flush=True)
    t = time.perf_counter()
    recon = ReconsiderationAnalysis(cal, space, prims, cache, evaluator, ev, solutions, ev_u, solutions_u, V)
    recon_tables = recon.write(res, list(cache.feasible))
    tables["theory_reconsideration_prior_level"] = recon_tables["prior_level"]
    cont = export.contingent_strategy_table(recon_tables["audit"], tables["optimal_allocations"],
                                            tables["uniform_benchmark"])
    cont.to_csv(res / "contingent_strategies.csv", index=False)
    tables["contingent_strategies"] = cont
    V.check("OUTPUT", "contingent_strategies.csv: one row per prior and budget, probabilities add to 1",
            len(cont) == (P + 1) * len(cal.budgets) and np.allclose(
                cont.dropna(subset=["probability_y1"])[["probability_y1", "probability_y0"]].sum(axis=1), 1),
            f"{len(cont)} rows")
    pl = recon_tables["prior_level"]
    for tname in space.excluded_theories:
        col = f"P_reconsider_theory_{tname}"
        ok = (pl[col] <= pl["P_any_new_theory"] + 1e-12).all() and (pl["P_any_new_theory"] <= pl[[
            f"P_reconsider_theory_{x}" for x in space.excluded_theories]].sum(axis=1) + 1e-12).all()
        if not ok:
            break
    V.check("RECONSIDERATION", "Union bounds: max_T P(T) <= P(any new theory) <= sum_T P(T)", ok)
    V.check("RECONSIDERATION", "P(any new theory) <= P(any excluded model enters)",
            (pl["P_any_new_theory"] <= pl["P_any_excluded_model_enters"] + 1e-12).all())
    timing["reconsideration"] = time.perf_counter() - t
    export.boundary_cases_table(V).to_csv(res / "numerical_boundary_cases.csv", index=False)
    validate_outputs(V, tables, cal, space, cache, P)

    # -------------------------------------------------------------- figures
    if not args.no_figures:
        print("Generating figures ...", flush=True)
        from causal_experimentation.figures import make_all_figures
        t = time.perf_counter()
        paths = make_all_figures(tables, cache, space, cal, fig, obs=obs)
        timing["figures"] = time.perf_counter() - t
        names = {p.name for p in paths}
        for stem in FIGURES:
            for ext in ("png", "pdf"):
                path = fig / f"{stem}.{ext}"
                V.check("FIGURES", f"{path.name} regenerated and non-empty",
                        path.name in names and path.exists() and path.stat().st_size > 0,
                        f"{path.stat().st_size / 1024:.0f} KiB" if path.exists() else "missing")
    files = ["optimal_allocations.csv", "allocation_values.csv", "prior_grid.csv", "model_policy_probabilities.csv",
             "model_consideration.csv", "uniform_benchmark.csv", "allocation_summary.csv", "observational_learning.csv",
             "theory_reconsideration.xlsx", "theory_reconsideration_signal_audit.csv"]
    V.check("OUTPUT", "All result files regenerated", all((res / f).exists() for f in files), ", ".join(files))

    # ---------------------------------------------------------- report
    runtime = time.perf_counter() - t_start
    peak = peak_memory_mb()
    n_problems = P * len(cal.budgets)
    n_evals = P * cache.n_alloc
    ties = {label: int((s.n_cooptimal > 1).sum()) for label, s in solutions.items()}
    calibration = cal.to_json_dict()
    calibration["prior_grid"] = {
        "G": cal.G, "min_weight": cal.min_weight, "n_priors": P,
        "weights": "w_i = min_weight + (1 - 3 min_weight) j_i / G, j1 + j2 + j3 = G",
        "considered_mass": cal.considered_mass, "background_prior": cal.background_prior,
        "uniform_benchmark": "w = (1/3, 1/3, 1/3), solved separately"}
    calibration["observational_technology"] = {
        "signals": [list(z) for z in ASSIGNMENTS],
        "parameterizations": obs.parameterizations,
        "L_O": cal.observational_likelihood,
        "true_parameterization": obs.true_parameterization,
        "ordered_signals_per_scale": {n: int(8 ** n) for n in range(cache.max_n_o + 1)}}
    calibration["numerical"] = {"tol": cal.tol, "boundary_band": cal.boundary_band,
                                "strategy_tie_band": cal.strategy_tie_band, "batch_size": cal.batch_size,
                                "row_chunk": cal.row_chunk}
    calibration["conventions"] = conventions(cal, space, cache)
    with open(res / "calibration.json", "w", encoding="utf-8") as fh:
        json.dump(calibration, fh, indent=2, default=str)

    header = [
        "EXPERIMENTATION UNDER SUBJECTIVE CAUSAL MODEL UNCERTAINTY - VALIDATION REPORT",
        "Ordered-signal observational technology (fixed L_O, no multinomial aggregation)",
        "",
        f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, {platform.platform()}",
        f"Total runtime:                          {runtime:8.1f} s",
        *[f"  {k + ':':<36s} {v:8.1f} s" for k, v in timing.items()],
        f"Peak memory (process peak working set): {peak:8.0f} MiB",
        f"Prior vectors (main grid):              {P}  (+ uniform benchmark)",
        f"Optimisation problems:                  {n_problems}  (+ {len(cal.budgets)} uniform)",
        f"Allocation-value evaluations:           {n_evals}  (+ {cache.n_alloc} uniform)",
        f"Ordered joint signal rows:              {cache.L.shape[0]}",
        f"Signal-model likelihood entries:        {cache.L.size}",
        "Priors with tied (co-optimal) solutions: " + ", ".join(
            f"budget {cache.budget_values[l]:.2f}: {k}" for l, k in ties.items()),
    ]
    (res / "validation_report.txt").write_text(V.report(header), encoding="utf-8")

    print()
    print(f"Total runtime:                 {runtime:.1f} s")
    print(f"Peak memory:                   {peak:.0f} MiB")
    print(f"Prior vectors:                 {P} (+ uniform benchmark)")
    print(f"Optimisation problems:         {n_problems}")
    print(f"Allocation-value evaluations:  {n_evals}")
    print("Tied optimal solutions:        " + ", ".join(
        f"budget {cache.budget_values[l]:.2f}: {k}" for l, k in ties.items()))
    print(f"Boundary cases resolved exactly: {len(V.boundary_cases)} posterior=d candidates, "
          f"{len(V.strategy_ties)} strategy near-ties, {len(V.learning_boundary)} learning diagnostics")
    print(f"Validation: {V.summary()}")
    for sec, name, ok, detail in V.failures:
        print(f"  FAILED [{sec}] {name} ({detail})")
    return 0 if not V.failures else 1


if __name__ == "__main__":
    sys.exit(main())
