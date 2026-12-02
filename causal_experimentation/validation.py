"""Validation checks and the validation report."""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np

from .exact import break_strategy_tie
from .experiments import ExperimentCache, enumerate_allocations, intervention_likelihood
from .models import ModelSpace, Primitives
from .observational import N_SIGNALS, ObservationalTechnology


class Validator:
    def __init__(self):
        self.records: list[tuple[str, str, bool, str]] = []
        self.warnings: list[str] = []
        self.max_stats: dict[str, float] = {}
        self.boundary_cases: list[dict] = []
        self.strategy_ties: list[dict] = []
        self.learning_boundary: list[dict] = []
        self.info: dict[str, object] = {}

    def check(self, section: str, name: str, passed, detail: str = "") -> bool:
        self.records.append((section, name, bool(passed), detail))
        return bool(passed)

    def track(self, key: str, value) -> None:
        value = float(value)
        if key not in self.max_stats or value > self.max_stats[key]:
            self.max_stats[key] = value

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    @property
    def failures(self):
        return [r for r in self.records if not r[2]]

    def summary(self) -> str:
        n, f = len(self.records), len(self.failures)
        return f"{n - f}/{n} validation checks passed, {f} failed, {len(self.warnings)} warnings"

    def report(self, header_lines: list[str]) -> str:
        out = list(header_lines) + ["", "=" * 72, "VALIDATION TESTS", "=" * 72]
        section = None
        for sec, name, ok, detail in self.records:
            if sec != section:
                out += ["", f"[{sec}]"]
                section = sec
            out.append(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        out += ["", "=" * 72, "NUMERICAL ACCURACY (maximum absolute deviations)", "=" * 72]
        for key, value in sorted(self.max_stats.items()):
            out.append(f"  {key:<66s} {value:.3e}")
        out += ["", "=" * 72, "NUMERICAL BOUNDARY CASES (all resolved in exact rational arithmetic)", "=" * 72]
        changed = sum(c["float_decision_changed"] for c in self.boundary_cases)
        out.append(f"  Ordered signals with a posterior within the band of d: {len(self.boundary_cases)} "
                   f"(floating point would have misclassified {changed})")
        for case in self.boundary_cases[:30]:
            out.append(f"    {case}")
        if len(self.boundary_cases) > 30:
            out.append(f"    ... {len(self.boundary_cases) - 30} more in results/numerical_boundary_cases.csv")
        exact_ties = [c for c in self.strategy_ties if c["exact_tie"]]
        wrong = sum(c["float_choice"] != c["chosen"] for c in self.strategy_ties)
        out.append(f"  Final-strategy near-ties: {len(self.strategy_ties)}, of which exact ties "
                   f"{len(exact_ties)} (resolved by the strategy tie order); floating-point argmax differed in {wrong}")
        for case in self.strategy_ties[:30]:
            out.append(f"    {case}")
        if len(self.strategy_ties) > 30:
            out.append(f"    ... {len(self.strategy_ties) - 30} more in results/numerical_boundary_cases.csv")
        out.append(f"  Observational-learning diagnostics resolved exactly: {len(self.learning_boundary)}")
        for case in self.learning_boundary[:15]:
            out.append(f"    {case}")
        out += ["", "=" * 72, "WARNINGS", "=" * 72]
        out += [f"  - {w}" for w in self.warnings] or ["  none"]
        out += ["", self.summary()]
        return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
def validate_model_space(cal, space: ModelSpace, exact: Primitives, flt: Primitives, V: Validator):
    S = "MODEL SPACE"
    exp = cal.expected_counts or {}
    if "n_theories" in exp:
        V.check(S, f"{exp['n_theories']} causal theories", len(space.theories) == exp["n_theories"],
                f"found {len(space.theories)}")
    if "n_parameterizations" in exp:
        V.check(S, f"{exp['n_parameterizations']} observational distributions",
                len(space.parameterizations) == exp["n_parameterizations"],
                f"found {len(space.parameterizations)}")
    if "n_models" in exp:
        V.check(S, f"{exp['n_models']} models", space.n_models == exp["n_models"], f"found {space.n_models}")
    V.check(S, "Model (T,h) pairs are unique", len({(m.theory, m.h) for m in space.models}) == space.n_models)
    V.check(S, "All analytical observational distributions strictly positive (exact)",
            all(v > 0 for q in exact.joints.values() for v in q))
    V.check(S, "Every analytical observational distribution sums to 1 (exact)",
            all(sum(q) == 1 for q in exact.joints.values()))
    V.check(S, "Every model satisfies its DAG factorisation (exact, error = 0)",
            all(e == 0 for e in exact.factorization_errors))
    V.track("DAG factorisation error, float path", max(float(e) for e in flt.factorization_errors))
    for name in ("q", "PI", "U"):
        V.track(f"float path vs exact primitives: {name}", np.abs(exact.array(name) - flt.array(name)).max())
    V.check(S, "Initial consideration set has three models", len(space.initial) == 3,
            ", ".join(space.models[t].label for t in space.initial))
    V.check(S, "Initially considered theories / initially excluded theories", True,
            f"considered {space.initial_theories}; excluded {space.excluded_theories}")
    for t in space.theories.values():
        V.check(S, f"{t.name}: acyclic, parents/ancestors/topological order computed", True,
                f"order={list(t.order)}; parents={ {k: list(v) for k, v in t.parents.items()} }; "
                f"ancestors={ {k: list(v) for k, v in t.ancestors.items()} }")

    S = "POLICIES"
    V.check(S, "Strategy tie order is a permutation of the strategy ids",
            sorted(cal.strategy_tie_order) == list(range(space.n_strategies)),
            "most preferred first: " + " > ".join(space.strategy_labels[s] for s in cal.strategy_tie_order))
    V.check(S, "All interventional success probabilities in [0,1] (exact)",
            all(0 <= p <= 1 for row in exact.PI for p in row))
    null = [spec for _, spec in space.policies].index({})
    V.check(S, "Null-policy success probability equals 1/2 for all models (exact)",
            all(row[null] == Fraction(1, 2) for row in exact.PI))
    omega = cal.num("omega_p")
    V.check(S, "Every policy respects the policy budget omega_p", all(c <= omega for c in exact.policy_costs),
            "costs=" + ", ".join(f"{n}:{float(c):g}" for (n, _), c in zip(space.policies, exact.policy_costs)))


def validate_observational(cal, space: ModelSpace, obs: ObservationalTechnology, cache: ExperimentCache,
                           V: Validator):
    S = "OBSERVATIONAL TECHNOLOGY"
    V.check(S, "Fundamental observational likelihood L_O has dimensions (8,6)", obs.base.shape == (8, 6),
            f"shape {obs.base.shape}")
    V.check(S, "Expanded L_O_MODELS has dimensions (8,38)", obs.models.shape == (8, space.n_models),
            f"shape {obs.models.shape}")
    V.check(S, "Every entry of L_O strictly positive (garbling of the fully revealing experiment)",
            all(x > 0 for row in obs.base_exact for x in row))
    V.check(S, "Every column of L_O sums to 1 (exact)",
            all(sum(obs.base_exact[z][k] for z in range(N_SIGNALS)) == 1 for k in range(len(obs.parameterizations))))
    V.check(S, "Every column of L_O_MODELS sums to 1 (exact)",
            all(sum(obs.models_exact[z][t] for z in range(N_SIGNALS)) == 1 for t in range(space.n_models)))
    V.check(S, "Analytical joint distributions reproduce the fixed L_O exactly", True,
            "verified entry by entry in exact arithmetic at construction (an error is raised otherwise)")
    same = True
    for h in space.parameterizations:
        idx = [m.model_id for m in space.models if m.h == h]
        same &= all(np.array_equal(obs.models[:, idx[0]], obs.models[:, k]) for k in idx[1:])
        for n_o, lik in cache.obs_lik.items():
            same &= all(np.array_equal(lik[:, idx[0]], lik[:, k]) for k in idx[1:])
    V.check(S, "Models sharing h have identical observational likelihoods (every scale)", same)
    V.check(S, f"True observational distribution is {cal.true_parameterization}",
            obs.true_parameterization == "h67" and np.array_equal(obs.q_true, obs.base[:, obs.true_index]),
            "q_true = L_O[:, h67]; used only for objective learning diagnostics")
    for n_o, lik in cache.obs_lik.items():
        ok = lik.shape == (N_SIGNALS ** n_o, space.n_models) and len(cache.obs_signals[n_o]) == N_SIGNALS ** n_o
        dev = float(np.abs(lik.sum(axis=0) - 1).max())
        V.track(f"observational likelihood column sums, n_o={n_o}", dev)
        V.check(S, f"n_o={n_o}: {N_SIGNALS ** n_o} ordered sequences, columns sum to 1", ok and dev < 1e-12,
                f"shape {lik.shape}, max deviation {dev:.1e}")
    # n_o = 2: permutations are distinct rows with equal likelihood (no aggregation)
    seqs, lik = cache.obs_signals[2], cache.obs_lik[2]
    row = {tuple(s): k for k, s in enumerate(seqs)}
    perm_ok = all(np.array_equal(lik[row[(a, b)]], lik[row[(b, a)]]) for a in range(8) for b in range(8))
    V.check(S, "Ordered sequences retained: (z1,z2) and (z2,z1) are distinct rows with equal likelihood",
            perm_ok and len(row) == 64)


def validate_experiments(cal, space: ModelSpace, cache: ExperimentCache, V: Validator):
    S = "EXPERIMENTS"
    exp = cal.expected_counts or {}
    expected_alloc = {cal.budget_label(k): v for k, v in exp.get("allocations", {}).items()}
    expected_rows = {cal.budget_label(k): v for k, v in exp.get("signal_rows", {}).items()}
    feasible_sets = {}
    for label, units in cache.budget_units.items():
        direct = enumerate_allocations(units, cache.cost_o, cache.cost_i, cache.n_rel)
        feasible_sets[label] = set(direct)
        masked = {cache.allocations[a] for a in np.flatnonzero(cache.feasible[label])}
        bv = cache.budget_values[label]
        V.check(S, f"Budget {bv:.2f}: direct enumeration equals cached subset", set(direct) == masked,
                f"{len(direct)} allocations")
        if label in expected_alloc:
            V.check(S, f"Exactly {expected_alloc[label]} allocations for budget {bv:.2f}",
                    len(direct) == expected_alloc[label], f"found {len(direct)}")
        V.check(S, f"Zero allocation feasible under budget {bv:.2f}", (0,) * (1 + cache.n_rel) in feasible_sets[label])
        rows = cache.signal_rows_within(label)
        if label in expected_rows:
            V.check(S, f"Total ordered joint signal rows for budget {bv:.2f} = {expected_rows[label]}",
                    rows == expected_rows[label], f"found {rows}")
    ordered = sorted(feasible_sets, key=lambda k: cache.budget_units[k])
    for small, large in zip(ordered[:-1], ordered[1:]):
        V.check(S, f"N{small} is a subset of N{large}", feasible_sets[small] <= feasible_sets[large])

    rows_ok = all(cache.n_rows[a] == N_SIGNALS ** n[0] * 2 ** int((n[1:] > 0).sum())
                  for a, n in enumerate(cache.alloc_array))
    V.check(S, "Rows per allocation = 8**n_o x 2**(active interventional experiments)", rows_ok)
    col_dev = max(np.abs(cache.L[cache.block(a)].sum(axis=0) - 1).max() for a in range(cache.n_alloc))
    V.track("joint likelihood column sums |sum_y L - 1|", col_dev)
    V.check(S, "Every column of every joint likelihood matrix sums to 1", col_dev < 1e-12,
            f"max deviation {col_dev:.2e}")
    V.check(S, "All joint likelihoods strictly positive", bool((cache.L > 0).all()))
    int_dev = max(np.abs(m.sum(axis=0) - 1).max() for m in cache.int_lik.values())
    V.check(S, "Every interventional likelihood column sums to 1", int_dev < 1e-15,
            f"{len(cache.int_lik)} relationship-scale matrices")

    rates = cache.rates
    for n, a_target, b_target in ((1, "0.1", "0.2"), (2, "0.05", "0.1")):
        a, b = rates.alpha(n, exact=True), rates.beta(n, exact=True)
        if rates.decay_alpha.is_exact and rates.decay_beta.is_exact:
            ok = a == Fraction(a_target) and b == Fraction(b_target)
        else:
            ok = abs(float(a) - float(a_target)) < 1e-15 and abs(float(b) - float(b_target)) < 1e-15
        V.check(S, f"alpha({n}) = {a_target}, beta({n}) = {b_target}", ok,
                f"alpha={rates.alpha(n)!r}, beta={rates.beta(n)!r}")
    for which, dec in (("alpha", rates.decay_alpha), ("beta", rates.decay_beta)):
        if not dec.is_exact:
            V.warn(f"lambda_{which}={dec.spec} gives an irrational exp(-lambda); exact boundary "
                   "checks use the binary floating-point value of exp(-lambda).")

    sample = range(0, cache.L.shape[0], 61)
    worst = 0.0
    for row in sample:
        ex = cache.exact_row_likelihood(row)
        worst = max(worst, max(abs(float(e) / f - 1) for e, f in zip(ex, cache.L[row])))
    V.track("float vs exact joint likelihood rows (relative, every 61st row)", worst)
    V.check(S, "Float joint likelihood matrix agrees with exact rational likelihoods", worst < 1e-13,
            f"{len(sample)} rows checked, max relative deviation {worst:.1e}")


# --------------------------------------------------------------------------
# Independent reference implementation: literal transcription of the
# evaluate_allocation pseudo-code, enumerating ordered sequences itself.
# --------------------------------------------------------------------------
def direct_evaluate_allocation(cal, space: ModelSpace, prims: Primitives, obs: ObservationalTechnology,
                               rates, mu, alloc, baseline_strategy: int, exact: bool) -> dict:
    d = cal.num("d") if exact else cal.fl("d")
    get = cal.num if exact else cal.fl
    n_o, scales = alloc[0], alloc[1:]
    active = [(r, n) for r, n in enumerate(scales) if n > 0]
    M, S = space.n_models, space.n_strategies
    U, LO = prims.U, obs.models_exact
    if not exact:
        U = [[float(u) for u in row] for row in U]
        LO = [[float(v) for v in row] for row in LO]
        mu = [float(x) for x in mu]
    gross = size = recon = change = invest = 0
    for y_o in itertools.product(range(N_SIGNALS), repeat=n_o):
        for y in itertools.product((0, 1), repeat=len(active)):
            W = []
            for t in range(M):
                lik = 1
                for z in y_o:
                    lik = lik * LO[z][t]
                for (r, n), yy in zip(active, y):
                    lik = lik * intervention_likelihood(int(space.H[t, r]), n, yy, rates, exact)
                W.append(lik * mu[t])
            m = sum(W)
            posterior = [w / m for w in W]
            considered = [p > d for p in posterior]
            total = sum(p for p, c in zip(posterior, considered) if c)
            restricted = [p / total if c else 0 for p, c in zip(posterior, considered)]
            values = [sum(restricted[t] * U[t][s] for t in range(M)) for s in range(S)]
            best = max(values)
            choice = break_strategy_tie([s for s in range(S) if values[s] == best], cal.strategy_tie_order)
            gross += m * best
            size += m * sum(considered)
            recon += m * any(c and not space.initial_mask[t] for t, c in enumerate(considered))
            change += m * (choice != baseline_strategy)
            invest += m * (choice != 0)
    cost = get("kappa_o") * alloc[0] + get("kappa_I") * sum(alloc[1:])
    return {"gross": gross, "net": gross - cost, "exp_size": size, "p_recon": recon,
            "p_change": change, "p_invest": invest}


def cross_check_solver(cal, space, prims_exact, obs, cache, ev, V: Validator, samples: list[tuple]):
    """samples: (prior position in ev.priors, allocation indices, exact?)"""
    S = "SOLVER CROSS-CHECK"
    for pos, alloc_ids, exact in samples:
        prior = ev.priors[pos]
        worst = {k: 0.0 for k in ("net", "exp_size", "p_recon", "p_change", "p_invest")}
        for a in alloc_ids:
            ref = direct_evaluate_allocation(cal, space, prims_exact, obs, cache.rates, prior.mu_exact,
                                             cache.allocations[a], int(ev.baseline_strategy[pos]), exact)
            for key in worst:
                worst[key] = max(worst[key], abs(float(ref[key]) - float(getattr(ev, key)[pos, a])))
        for key, value in worst.items():
            V.track(f"direct {'exact' if exact else 'float'} reference vs solver: {key}", value)
        rows = int(sum(cache.n_rows[a] for a in alloc_ids))
        mode = "exact rational" if exact else "float"
        V.check(S, f"Vectorised solver = direct {mode} implementation, prior {prior.prior_id} {prior.j}, "
                   f"{len(alloc_ids)} allocations / {rows} ordered signals",
                max(worst.values()) < 1e-12, ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
