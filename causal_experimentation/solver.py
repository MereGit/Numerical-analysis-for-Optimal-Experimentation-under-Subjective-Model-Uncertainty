"""Vectorised evaluation of every allocation and constrained optimisation.

For a batch of priors mu (B x M) and a chunk of ordered joint signal rows of
the stacked likelihood matrix L (rows x M):

    W  = L * mu                       joint probability of signal and model
    m  = sum_theta W                  subjective predictive probability (all M models)
    TC = {theta : W > d m}            posterior consideration set (strict)
    restricted posterior  = W 1[TC] / sum(W 1[TC])
    V(y) = max_s restricted posterior @ U[:, s]
    gross(n) = sum_{y in Y(n)} m(y) V(y),   net(n) = gross(n) - c_E(n)

Rows are processed in chunks of ``row_chunk`` and accumulated into allocation
segments, so no tensor ever holds all priors x signals x models.  Signals with a
posterior within ``boundary_band`` of d, or whose two best strategies are within
``strategy_tie_band``, are re-evaluated in exact rational arithmetic.  The
objective values of all allocations are computed once per prior and reused for
every budget.  The true observational distribution plays no role here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration
from .exact import evaluate_signal_exact
from .experiments import ExperimentCache
from .models import ModelSpace, Primitives
from .priors import Prior, baseline_strategy_exact
from .validation import Validator

PER_ALLOCATION = ("gross", "exp_size", "p_recon", "exp_n_recon", "p_excl", "p_change", "p_invest",
                  "p_any_new_theory", "p_any_within_theory")


@dataclass
class Evaluation:
    priors: list
    gross: np.ndarray               # (P, A)
    net: np.ndarray                 # (P, A)
    exp_size: np.ndarray            # (P, A) expected |TC_posterior|
    p_recon: np.ndarray             # (P, A) P(some initially excluded MODEL enters)
    exp_n_recon: np.ndarray         # (P, A) E|TC_posterior \ TC_initial|
    p_excl: np.ndarray              # (P, A) P(some initial model leaves)
    p_change: np.ndarray            # (P, A) P(final strategy != baseline strategy)
    p_invest: np.ndarray            # (P, A)
    p_any_new_theory: np.ndarray    # (P, A) P(some model of an initially excluded THEORY enters)
    p_any_within_theory: np.ndarray  # (P, A) P(new parameterisation of an initially considered theory enters)
    p_strategy: np.ndarray          # (P, A, S)
    p_model: np.ndarray             # (P, A, M) P(theta in TC_posterior)
    p_theory_new: np.ndarray        # (P, A, T) P(a previously excluded model of theory T enters) - union
    p_theory_present: np.ndarray    # (P, A, T) P(theory T has a model in TC_posterior) - union
    baseline_strategy: np.ndarray   # (P,)
    baseline_values: np.ndarray     # (P, S) restricted-prior strategy values
    stats: dict = field(default_factory=dict)


@dataclass
class BudgetSolution:
    label: str
    budget: float
    units: int
    selected: np.ndarray            # (P,) allocation index n*
    optimal_value: np.ndarray       # (P,)
    baseline_value: np.ndarray      # (P,)
    cooptimal: np.ndarray           # (P, A) bool
    n_cooptimal: np.ndarray         # (P,)
    gap: np.ndarray                 # (P,) V* - best non-co-optimal feasible value


class AllocationEvaluator:
    def __init__(self, cal: Calibration, space: ModelSpace, prims_exact: Primitives,
                 cache: ExperimentCache, validator: Validator):
        self.cal, self.space, self.cache, self.V = cal, space, cache, validator
        self.U = prims_exact.array("U")
        self.U_exact = prims_exact.U
        self.d, self.d_exact = cal.fl("d"), cal.num("d")
        self.band, self.tie_band = cal.boundary_band, cal.strategy_tie_band
        self.tie_order = list(cal.strategy_tie_order)
        self.chunk = max(1, int(cal.row_chunk))
        self.zero_row = int(cache.offsets[cache.zero_index])
        th = space.theory_names
        self.excluded_theory_idx = np.array([th.index(t) for t in space.excluded_theories], dtype=np.int64)
        self.initial_theory_idx = np.array([th.index(t) for t in space.initial_theories], dtype=np.int64)

    # ------------------------------------------------------------------
    def _exact(self, prior: Prior, row: int, memo: dict):
        key = (prior.prior_id, row)
        if key not in memo:
            memo[key] = evaluate_signal_exact(self.cache, prior, row, self.U_exact, self.d_exact,
                                              self.tie_order)
        return memo[key]

    def _row_info(self, row: int) -> dict:
        a = int(self.cache.alloc_of_row[row])
        return {"allocation_id": a, "allocation": self.cache.allocations[a], "row": row,
                "observations": self.cache.row_sequence(row),
                "y_I": tuple(int(y) for y in self.cache.signal_y[row])}

    def consideration(self, priors, W, m, positive, r0, memo, record=True, rows=None):
        """Strict consideration sets with exact resolution of boundary cases.

        ``rows`` maps local row positions to global row ids (default r0 + r)."""
        diff = W - self.d * m[:, :, None]
        considered = diff > 0
        near = (np.abs(diff) <= self.band * m[:, :, None]).any(axis=2) & positive
        for b, r in np.argwhere(near):
            row = int(rows[r]) if rows is not None else int(r) + r0
            ex = self._exact(priors[b], row, memo)
            float_mask = considered[b, r].copy()
            considered[b, r] = ex.considered
            if not record:
                continue
            close = np.flatnonzero(np.abs(diff[b, r]) <= self.band * m[b, r])
            self.V.boundary_cases.append({
                "kind": "posterior_near_d", "prior_id": priors[b].prior_id, **self._row_info(row),
                "models": [self.space.models[t].label for t in close],
                "exact_posterior_minus_d": [float(ex.posterior[t] - self.d_exact) for t in close],
                "float_decision_changed": bool((float_mask != considered[b, r]).any())})
        return considered

    def evaluate_chunk(self, priors, Mu, r0, r1, base_idx, base_vals, acc, memo):
        cache, V = self.cache, self.V
        L = cache.L[r0:r1]
        W = L[None, :, :] * Mu[:, None, :]                            # (B, R, M)
        m = W.sum(axis=2)                                             # (B, R)
        positive = m > 0
        safe_m = np.where(positive, m, 1.0)
        V.track("posterior sums |sum_theta posterior - 1|",
                np.abs((W / safe_m[:, :, None]).sum(axis=2) - 1)[positive].max())
        considered = self.consideration(priors, W, m, positive, r0, memo)
        size = considered.sum(axis=2)
        if (size[positive] == 0).any():
            raise RuntimeError("empty posterior consideration set encountered")
        restricted = np.where(considered, W, 0.0)
        rs = restricted.sum(axis=2)
        safe_rs = np.where(positive, rs, 1.0)
        V.track("restricted posterior sums |sum - 1|",
                np.abs((restricted / safe_rs[:, :, None]).sum(axis=2) - 1)[positive].max())
        sv = (restricted @ self.U) / safe_rs[:, :, None]              # (B, R, S)

        ordered = np.sort(sv, axis=2)
        best_val = ordered[:, :, -1]
        gap = best_val - ordered[:, :, -2]
        best_idx = sv.argmax(axis=2)
        for b, r in np.argwhere((gap <= self.tie_band) & positive):
            row = int(r) + r0
            ex = self._exact(priors[b], row, memo)
            float_choice = int(best_idx[b, r])
            best_idx[b, r] = ex.best_strategy
            V.strategy_ties.append({
                "kind": "strategy_near_tie", "prior_id": priors[b].prior_id, **self._row_info(row),
                "float_gap": float(gap[b, r]), "exact_tie": len(ex.tied_strategies) > 1,
                "tied_strategies": ex.tied_strategies, "chosen": ex.best_strategy,
                "float_choice": float_choice})

        if r0 <= self.zero_row < r1:                                  # zero experimentation
            z = self.zero_row - r0
            V.track("zero allocation: |posterior - prior|", np.abs(W[:, z, :] / m[:, z, None] - Mu).max())
            V.track("zero allocation: consideration set != TC_initial (count)",
                    (considered[:, z, :] != self.space.initial_mask[None, :]).sum())
            V.track("zero allocation: |strategy values - exact restricted-prior values|",
                    np.abs(sv[:, z, :] - base_vals).max())
            V.track("zero allocation: strategy != exact baseline strategy (count)",
                    (best_idx[:, z] != base_idx).sum())

        # ---- accumulate into allocation segments ---------------------------
        alloc = cache.alloc_of_row[r0:r1]
        starts = np.flatnonzero(np.r_[True, alloc[1:] != alloc[:-1]])
        ids = alloc[starts]
        wm = np.where(positive, m, 0.0)
        acc["mass"][:, ids] += np.add.reduceat(wm, starts, axis=1)

        def add(key, x):
            acc[key][:, ids] += np.add.reduceat(wm * x, starts, axis=1)

        init = self.space.initial_mask
        new = considered & ~init[None, None, :]
        n_new = new.sum(axis=2)
        theory_new = (new @ self.space.theory_member) > 0             # (B, R, T) union events
        theory_present = (considered @ self.space.theory_member) > 0
        add("gross", best_val)
        add("exp_size", size)
        add("p_recon", n_new > 0)
        add("exp_n_recon", n_new)
        add("p_excl", (~considered[:, :, self.space.initial]).any(axis=2))
        add("p_change", best_idx != base_idx[:, None])
        add("p_invest", best_idx != 0)
        add("p_any_new_theory", theory_new[:, :, self.excluded_theory_idx].any(axis=2))
        add("p_any_within_theory", theory_new[:, :, self.initial_theory_idx].any(axis=2))
        for s in range(self.space.n_strategies):
            acc["p_strategy"][:, ids, s] += np.add.reduceat(wm * (best_idx == s), starts, axis=1)
        acc["p_model"][:, ids, :] += np.add.reduceat(considered * wm[:, :, None], starts, axis=1)
        acc["p_theory_new"][:, ids, :] += np.add.reduceat(theory_new * wm[:, :, None], starts, axis=1)
        acc["p_theory_present"][:, ids, :] += np.add.reduceat(theory_present * wm[:, :, None], starts, axis=1)

    def evaluate_batch(self, priors: list[Prior], baselines: list) -> dict:
        B, A = len(priors), self.cache.n_alloc
        M, S, T = self.space.n_models, self.space.n_strategies, len(self.space.theory_names)
        Mu = np.stack([p.mu for p in priors])
        base_vals = np.array([[float(v) for v in vals] for vals, _ in baselines])
        base_idx = np.array([s for _, s in baselines])
        acc = {k: np.zeros((B, A)) for k in PER_ALLOCATION + ("mass",)}
        acc["p_strategy"] = np.zeros((B, A, S))
        acc["p_model"] = np.zeros((B, A, M))
        acc["p_theory_new"] = np.zeros((B, A, T))
        acc["p_theory_present"] = np.zeros((B, A, T))
        memo: dict = {}
        R = self.cache.L.shape[0]
        for r0 in range(0, R, self.chunk):
            self.evaluate_chunk(priors, Mu, r0, min(R, r0 + self.chunk), base_idx, base_vals, acc, memo)
        self.V.track("predictive probabilities |sum_y m(y) - 1| per allocation", np.abs(acc.pop("mass") - 1).max())
        acc["net"] = acc["gross"] - self.cache.cost[None, :]
        acc["baseline_strategy"], acc["baseline_values"] = base_idx, base_vals
        return acc

    # ------------------------------------------------------------------
    def evaluate(self, priors: list[Prior], label: str = "", progress_every: int = 4) -> Evaluation:
        start = time.perf_counter()
        bs = max(1, int(self.cal.batch_size))
        parts = []
        n_batches = (len(priors) + bs - 1) // bs
        for k in range(n_batches):
            batch = priors[k * bs:(k + 1) * bs]
            baselines = [baseline_strategy_exact(p, self.space, self.U_exact, self.d_exact, self.tie_order)
                         for p in batch]
            parts.append(self.evaluate_batch(batch, baselines))
            if progress_every and ((k + 1) % progress_every == 0 or k + 1 == n_batches):
                done = min((k + 1) * bs, len(priors))
                print(f"  {label}{done:5d}/{len(priors)} priors evaluated "
                      f"({time.perf_counter() - start:6.1f} s elapsed)", flush=True)
        cat = {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}
        return Evaluation(priors=priors, stats={"seconds": time.perf_counter() - start}, **cat)


def solve_budgets(ev: Evaluation, cache: ExperimentCache, cal: Calibration, V: Validator) -> dict:
    """Constrained optimum for every budget, reusing the allocation values."""
    out = {}
    net = ev.net
    baseline = net[:, cache.zero_index]
    big = np.iinfo(np.int64).max
    for label, feasible in cache.feasible.items():
        values = np.where(feasible[None, :], net, -np.inf)
        vstar = values.max(axis=1)
        coopt = feasible[None, :] & (net >= vstar[:, None] - cal.tol)
        selected = np.where(coopt, cache.tie_rank[None, :], big).argmin(axis=1)
        others = np.where(feasible[None, :] & ~coopt, net, -np.inf).max(axis=1)
        out[label] = BudgetSolution(
            label=label, budget=cache.budget_values[label], units=cache.budget_units[label],
            selected=selected, optimal_value=vstar, baseline_value=baseline,
            cooptimal=coopt, n_cooptimal=coopt.sum(axis=1), gap=vstar - others)
    return out
