"""Optimal experimentation under a uniform prior over all 38 models (budget 0.10).

Same calibration, likelihoods, consideration threshold, tie rules and solver as
the main analysis; only the prior changes: mu(theta) = 1/38 for every model.
Since 1/38 > d = 1/50, every model is initially considered (TC_initial = all 38),
so "reconsideration" is impossible by construction; models can still drop out
of consideration after a signal (posterior <= d).  No comparative statics: a
single experimentation budget (BUDGET) is solved.

Console: optimal strategy before experimentation, optimal allocation and the
best alternatives, strategy after each signal of the optimal allocation.

Files (results/uniform_all_models/budget_XXX/, one folder per budget):
  allocations.csv      every feasible allocation: cost, gross and net value,
                       gain over immediate decision, strategy diagnostics
  signal_strategies.csv  every ordered signal of every feasible allocation:
                       predictive probability, consideration set, strategy
                       values and the optimal strategy after the signal

    python run_uniform_all_models.py
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from causal_experimentation.calibration import Calibration
from causal_experimentation.exact import evaluate_signal_exact
from causal_experimentation.experiments import ExperimentCache
from causal_experimentation.models import ModelSpace, build_primitives
from causal_experimentation.observational import build_observational_technology
from causal_experimentation.priors import Prior
from causal_experimentation.solver import AllocationEvaluator, solve_budgets
from causal_experimentation.validation import Validator

BUDGET = "0.20"
# One folder per budget, e.g. results/uniform_all_models/budget_010, so runs never overwrite each other.
OUT_DIR = Path("results") / "uniform_all_models" / f"budget_{Calibration.budget_label(BUDGET)}"
MAX_SIGNALS_LISTED = 32
TOP_ALTERNATIVES = 5


def fmt_alloc(cache, a) -> str:
    n = cache.alloc_array[a]
    vec = "(" + ", ".join(str(int(x)) for x in n) + ")"
    parts = [f"{n[0]} observational draw(s)"] if n[0] else []
    parts += [f"{i}->{j} at scale {k}" for (i, j), k in zip(cache.space.relationships, n[1:]) if k]
    return f"{vec}  " + (", ".join(parts) if parts else "no experimentation")


def signal_label(cache, space, row) -> str:
    seq = cache.row_sequence(row)
    obs = ("draws " + ",".join(f"z{z}" for z in seq)) if seq else ""
    ys = [f"y_{nm}={int(y)}" for nm, y in zip(space.relationship_names, cache.signal_y[row]) if y >= 0]
    return "; ".join([x for x in [obs] + ys if x]) or "no signal (prior)"


def signal_strategies(cache, space, evaluator, prims, cal, prior, a):
    """Predictive probability, consideration set and optimal strategy for every signal of allocation a."""
    blk = cache.block(a)
    rows = np.arange(blk.start, blk.stop)
    W = cache.L[blk][None] * prior.mu[None, None, :]
    m = W.sum(axis=2)
    cons = evaluator.consideration([prior], W, m, m > 0, blk.start, {}, record=False, rows=rows)[0]
    restricted = np.where(cons, W[0], 0.0)
    sv = (restricted @ evaluator.U) / restricted.sum(axis=1)[:, None]
    best = sv.argmax(axis=1)
    srt = np.sort(sv, axis=1)
    for r in np.flatnonzero(srt[:, -1] - srt[:, -2] <= cal.strategy_tie_band):
        best[r] = evaluate_signal_exact(cache, prior, int(rows[r]), prims.U, cal.num("d"),
                                        cal.strategy_tie_order).best_strategy
    return rows, m[0], cons, sv, best


def main() -> int:
    t0 = time.perf_counter()
    space0 = ModelSpace(Calibration())
    cal = Calibration.from_overrides({"initial_considered": [[m.theory, m.h] for m in space0.models],
                                      "experiment_budgets": (BUDGET,)})
    space = ModelSpace(cal)
    prims = build_primitives(cal, space, exact=True)
    obs = build_observational_technology(cal, space, prims)
    cache = ExperimentCache(cal, space, obs)

    M = space.n_models
    mu = tuple(Fraction(1, M) for _ in range(M))
    d = cal.num("d")
    assert sum(mu) == 1 and all(x > d for x in mu), "uniform prior must exceed d for every model"
    prior = Prior("uniform_all_38", None, (Fraction(1, 3),) * 3, mu)   # w is unused here

    V = Validator()
    evaluator = AllocationEvaluator(cal, space, prims, cache, V)
    ev = evaluator.evaluate([prior], progress_every=0)
    label, sol = next(iter(solve_budgets(ev, cache, cal, V).items()))
    feas = np.flatnonzero(cache.feasible[label])
    opt = int(sol.selected[0])
    labels = space.strategy_labels

    print("=" * 78)
    print(f"Uniform prior over all {M} models: mu(theta) = 1/{M} = {1 / M:.6f} > d = {float(d):g}")
    print(f"Initial consideration set: all {M} models.  Budget omega_E = {sol.budget:.2f} "
          f"({len(feas)} feasible allocations)")
    print("=" * 78)
    bv, bs = ev.baseline_values[0], int(ev.baseline_strategy[0])
    print("\nOptimal strategy WITHOUT experimentation (restricted prior = uniform over 38):")
    for s, v in enumerate(bv):
        print(f"  {'*' if s == bs else ' '} {s}: {labels[s]:<36s} {v:+.6f}")
    print(f"\nOptimal allocation (n_o, n_12, n_21, n_1D, n_2D): {fmt_alloc(cache, opt)}")
    print(f"  cost {cache.cost[opt]:.2f}   gross value {ev.gross[0, opt]:+.6f}   net value {sol.optimal_value[0]:+.6f}")
    print(f"  net value of experimentation V* - V(mu,0) = {sol.optimal_value[0] - sol.baseline_value[0]:+.6f}")
    print(f"  co-optimal allocations: {int(sol.n_cooptimal[0])}   margin over next best: {sol.gap[0]:.6f}")
    order = feas[np.argsort(-ev.net[0, feas], kind="stable")]
    print(f"  Top {TOP_ALTERNATIVES} allocations by net value:")
    for k in order[:TOP_ALTERNATIVES]:
        print(f"    {ev.net[0, k]:+.6f}  {fmt_alloc(cache, int(k))}")

    # ---------------------------------------------------------------- CSV exports
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rel = space.relationship_names
    alloc_rows, sig_rows = [], []
    for a in feas:
        a = int(a)
        n = cache.alloc_array[a]
        rec = {"allocation_id": a, "n_o": int(n[0])}
        rec.update({f"n_{nm}": int(k) for nm, k in zip(rel, n[1:])})
        rec.update({"description": fmt_alloc(cache, a).split("  ", 1)[1],
                    "experimentation_cost": cache.cost[a], "gross_value": ev.gross[0, a],
                    "net_value": ev.net[0, a],
                    "gain_relative_to_no_experimentation": ev.net[0, a] - ev.net[0, cache.zero_index],
                    "gross_value_of_information": ev.gross[0, a] - ev.gross[0, cache.zero_index],
                    "is_optimal": a == opt, "is_cooptimal": bool(sol.cooptimal[0, a]),
                    "number_of_signals": int(cache.n_rows[a]),
                    "probability_investment": ev.p_invest[0, a],
                    "probability_strategy_change": ev.p_change[0, a],
                    "expected_consideration_set_size": ev.exp_size[0, a],
                    "probability_some_model_excluded": ev.p_excl[0, a]})
        for s in range(space.n_strategies):
            rec[f"probability_strategy_{s}"] = ev.p_strategy[0, a, s]
        alloc_rows.append(rec)

        rows, m, cons, sv, best = signal_strategies(cache, space, evaluator, prims, cal, prior, a)
        for r, row in enumerate(rows):
            srec = {"allocation_id": a, "allocation": fmt_alloc(cache, a).split("  ", 1)[0],
                    "is_optimal_allocation": a == opt, "joint_signal_id": int(row - rows[0]),
                    "ordered_observations": ",".join(str(z) for z in cache.row_sequence(int(row)))}
            for nm, y in zip(rel, cache.signal_y[row]):
                srec[f"y_{nm}"] = int(y) if y >= 0 else pd.NA
            srec.update({"signal": signal_label(cache, space, int(row)),
                         "predictive_probability": m[r],
                         "consideration_set_size": int(cons[r].sum()),
                         "models_excluded": "; ".join(space.models[t].label for t in np.flatnonzero(~cons[r])),
                         "optimal_strategy": int(best[r]), "optimal_strategy_label": labels[best[r]],
                         "baseline_strategy": bs, "strategy_changed": int(best[r]) != bs})
            for s in range(space.n_strategies):
                srec[f"value_strategy_{s}"] = sv[r, s]
            sig_rows.append(srec)
    adf = pd.DataFrame(alloc_rows)
    sdf = pd.DataFrame(sig_rows)
    for nm in rel:
        sdf[f"y_{nm}"] = sdf[f"y_{nm}"].astype("Int64")
    adf.to_csv(OUT_DIR / "allocations.csv", index=False)
    sdf.to_csv(OUT_DIR / "signal_strategies.csv", index=False, na_rep="NA")

    print("\nOptimal strategy after each signal of the optimal allocation:")
    so = sdf[sdf["is_optimal_allocation"]]
    for _, r in so.head(MAX_SIGNALS_LISTED).iterrows():
        print(f"    {r['signal']:<28s} P = {r['predictive_probability']:.4f}   "
              f"|TC| = {r['consideration_set_size']:2d}   -> {r['optimal_strategy']}: {r['optimal_strategy_label']}")
    print(f"\nWrote {OUT_DIR / 'allocations.csv'} ({len(adf)} allocations) and "
          f"{OUT_DIR / 'signal_strategies.csv'} ({len(sdf)} signals)")
    print(f"Boundary cases resolved exactly: {len(V.boundary_cases)} posterior=d, "
          f"{len(V.strategy_ties)} strategy ties.  Runtime {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
