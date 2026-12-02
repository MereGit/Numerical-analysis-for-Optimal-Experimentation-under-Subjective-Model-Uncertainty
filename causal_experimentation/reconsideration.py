"""Theory reconsideration analysis under the subjectively optimal allocations.

Definitions (all events are evaluated on the DM's posterior after updating over
all 38 models, then applying the strict threshold posterior > d):

* Model reconsideration: a previously excluded MODEL (T, h) enters TC(y).
* Theory reconsideration: an initially excluded THEORY (one with no model in
  TC_initial: T0, T2, T4, T5, T7) has at least one model in TC(y).
* Within-theory parameterisation reconsideration: a new parameterisation of an
  initially considered theory (T1, T3, T6) enters, e.g. (T1, h3).

Theory-level probabilities are probabilities of UNIONS of model-entry events,
sum_y m(y) 1[exists theta in T entering at y], never sums of model marginals.

Analytical prior conditions.  With w = (w1, w2, w3), background prior b,
considered mass M, likelihoods l_theta(y) and S_bg(y) = sum of background
likelihoods, the predictive probability is m(y) = b S_bg + M sum_k w_k l_k.  Using
sum_k w_k = 1, posterior(theta | y) > d is exactly the homogeneous linear condition

    kappa_1 w1 + kappa_2 w2 + kappa_3 w3 > 0,

    background theta:  kappa_k = b l_theta - d b S_bg - d M l_k
    initial theta_j:   kappa_k = M l_j 1[k=j] - d M l_k - d b S_bg

with exact rational coefficients.  Background models with identical likelihood
at a signal share the same condition and are grouped.  Ordered observational
sequences that differ only in their ordering have identical likelihood vectors;
they are grouped (with summed predictive probabilities) in the readable
mechanism tables only, and remain separate in the signal-level audit.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

import numpy as np
import pandas as pd

from .exact import evaluate_signal_exact
from .export import alloc_columns
from .xlsx import EXCEL_MAX_ROWS, write_workbook

AUDIT_WORKBOOK_LIMIT = 200_000


def _alloc_str(cache, a):
    return "(" + ", ".join(str(int(x)) for x in cache.alloc_array[a]) + ")"


def _signal_desc(cache, space, row) -> tuple[str, str]:
    seq = cache.row_sequence(row)
    obs = ",".join(str(z) for z in seq) if seq else ""
    ys = [f"y_{nm}={int(y)}" for nm, y in zip(space.relationship_names, cache.signal_y[row]) if y >= 0]
    return obs, "; ".join(ys) if ys else "none"


def _class_key(cache, row):
    return tuple(sorted(cache.row_sequence(row))), tuple(int(y) for y in cache.signal_y[row])


def _class_label(cache, space, key) -> str:
    seq, ys = key
    parts = []
    if seq:
        counts = defaultdict(int)
        for z in seq:
            counts[z] += 1
        parts.append("observations {" + ", ".join(
            f"z{z}={''.join(map(str, divmod_bits(z)))}" + (f" x{c}" if c > 1 else "")
            for z, c in sorted(counts.items())) + "} (any order)")
    act = [f"y_{nm}={y}" for nm, y in zip(space.relationship_names, ys) if y >= 0]
    parts += act
    return "; ".join(parts) if parts else "no experiment (prior)"


def divmod_bits(z: int):
    return ((z >> 2) & 1, (z >> 1) & 1, z & 1)


def _fmt(x: Fraction, digits=10) -> str:
    return f"{float(x):.{digits}g}"


def _threshold_form(kappa) -> str:
    """Single-weight form when the other two coefficients coincide."""
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        if kappa[j] == kappa[k]:
            a, c = kappa[i] - kappa[j], kappa[j]       # a w_i + c > 0  (w_j + w_k = 1 - w_i)
            if a == 0:
                return "always true" if c > 0 else "never true"
            t = -c / a
            return (f"w{i + 1} > {_fmt(t)} (= {t})" if a > 0 else f"w{i + 1} < {_fmt(t)} (= {t})")
    return ""


class ReconsiderationAnalysis:
    def __init__(self, cal, space, prims_exact, cache, evaluator, ev, solutions, ev_u, solutions_u, validator):
        self.cal, self.space, self.cache, self.evaluator = cal, space, cache, evaluator
        self.U_exact = prims_exact.U
        self.ev, self.sol, self.ev_u, self.sol_u, self.V = ev, solutions, ev_u, solutions_u, validator
        self.d = cal.num("d")
        self.b, self.Mmass = cal.num("background_prior"), cal.num("considered_mass")
        self.labels = [m.label for m in space.models]
        self.theories = space.theory_names
        self.excl, self.incl = space.excluded_theories, space.initial_theories
        self.considered_flags = {}            # (budget, prior_id, row) -> bool mask from the solver logic

    # ------------------------------------------------------------ prior level
    def prior_level(self) -> pd.DataFrame:
        frames = []
        for ev, sols in ((self.ev, self.sol), (self.ev_u, self.sol_u)):
            P = len(ev.priors)
            rows = np.arange(P)
            w = np.stack([p.w for p in ev.priors])
            for label, s in sols.items():
                sel = s.selected
                df = pd.DataFrame({"prior_id": [p.prior_id for p in ev.priors],
                                   "w1": w[:, 0], "w2": w[:, 1], "w3": w[:, 2],
                                   "experiment_budget": s.budget, "allocation_id": sel,
                                   "allocation": [_alloc_str(self.cache, a) for a in sel]})
                for t in self.excl:
                    df[f"P_reconsider_theory_{t}"] = ev.p_theory_new[rows, sel, self.theories.index(t)]
                df["P_any_new_theory"] = ev.p_any_new_theory[rows, sel]
                df["expected_number_new_theories"] = df[[f"P_reconsider_theory_{t}" for t in self.excl]].sum(axis=1)
                for t in self.incl:
                    df[f"P_within_theory_{t}"] = ev.p_theory_new[rows, sel, self.theories.index(t)]
                df["P_any_within_theory"] = ev.p_any_within_theory[rows, sel]
                df["P_any_excluded_model_enters"] = ev.p_recon[rows, sel]
                df["expected_number_excluded_models_entering"] = ev.exp_n_recon[rows, sel]
                for t in self.incl:
                    df[f"P_theory_{t}_still_considered"] = ev.p_theory_present[rows, sel, self.theories.index(t)]
                df["P_some_initial_model_excluded"] = ev.p_excl[rows, sel]
                frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        out["_o"] = out["prior_id"].map(lambda x: -1 if x == "uniform" else x)
        return out.sort_values(["_o", "experiment_budget"], kind="stable").drop(columns="_o").reset_index(drop=True)

    def theory_summary(self, pl: pd.DataFrame) -> pd.DataFrame:
        rows = []
        grid = pl[pl["prior_id"] != "uniform"]
        uni = pl[pl["prior_id"] == "uniform"]
        for budget in sorted(grid["experiment_budget"].unique()):
            g, u = grid[grid["experiment_budget"] == budget], uni[uni["experiment_budget"] == budget]
            for t in self.theories:
                models = [m.label for m in self.space.models if m.theory == t]
                initial = [self.space.models[k].label for k in self.space.initial if self.space.models[k].theory == t]
                if t in self.excl:
                    col, event = f"P_reconsider_theory_{t}", "entirely new causal theory enters (union over its models)"
                else:
                    col, event = f"P_within_theory_{t}", "new parameterisation of an initially considered theory enters"
                x = g[col]
                rows.append({
                    "experiment_budget": budget, "theory": t,
                    "role": "initially excluded theory" if t in self.excl else "initially considered theory",
                    "event": event, "number_of_models": len(models), "models": ", ".join(models),
                    "initially_considered_model": ", ".join(initial),
                    "mean_probability_over_grid": x.mean(), "max_probability_over_grid": x.max(),
                    "share_of_grid_priors_with_positive_probability": float((x > 0).mean()),
                    "probability_at_uniform_prior": float(u[col].iloc[0]) if len(u) else np.nan,
                    "mean_P_theory_still_considered": (g[f"P_theory_{t}_still_considered"].mean()
                                                       if t in self.incl else np.nan)})
            for col, event in (("P_any_new_theory", "any initially excluded theory enters (union)"),
                               ("P_any_within_theory", "any within-theory parameterisation enters (union)"),
                               ("P_any_excluded_model_enters", "any previously excluded model enters (union)")):
                x = g[col]
                rows.append({"experiment_budget": budget, "theory": "ANY", "role": "aggregate", "event": event,
                             "mean_probability_over_grid": x.mean(), "max_probability_over_grid": x.max(),
                             "share_of_grid_priors_with_positive_probability": float((x > 0).mean()),
                             "probability_at_uniform_prior": float(u[col].iloc[0]) if len(u) else np.nan})
        return pd.DataFrame(rows)

    def within_theory(self) -> pd.DataFrame:
        rows = []
        P = len(self.ev.priors)
        idx = np.arange(P)
        for label, s in self.sol.items():
            pm = self.ev.p_model[idx, s.selected, :]
            pu = self.ev_u.p_model[0, self.sol_u[label].selected[0], :]
            for m in self.space.models:
                if m.theory not in self.incl or self.space.initial_mask[m.model_id]:
                    continue
                x = pm[:, m.model_id]
                rows.append({"experiment_budget": s.budget, "theory": m.theory, "parameterization": m.h,
                             "model": m.label, "model_id": m.model_id,
                             "initially_considered_model_of_theory": ", ".join(
                                 self.space.models[k].label for k in self.space.initial
                                 if self.space.models[k].theory == m.theory),
                             "mean_probability_enters": x.mean(), "max_probability_enters": x.max(),
                             "share_of_grid_priors_with_positive_probability": float((x > 0).mean()),
                             "probability_at_uniform_prior": float(pu[m.model_id])})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ signal audit
    def signal_audit(self) -> pd.DataFrame:
        ev_ = self.evaluator
        recs = []
        for ev, sols in ((self.ev, self.sol), (self.ev_u, self.sol_u)):
            for label, s in sols.items():
                for a in np.unique(s.selected):
                    pos = np.flatnonzero(s.selected == a)
                    blk = self.cache.block(a)
                    rows = np.arange(blk.start, blk.stop)
                    L = self.cache.L[blk]
                    for k0 in range(0, len(pos), 64):
                        idx = pos[k0:k0 + 64]
                        priors = [ev.priors[i] for i in idx]
                        Mu = np.stack([p.mu for p in priors])
                        W = L[None] * Mu[:, None, :]
                        m = W.sum(axis=2)
                        memo = {}
                        cons = ev_.consideration(priors, W, m, m > 0, blk.start, memo, record=False, rows=rows)
                        restricted = np.where(cons, W, 0.0)
                        sv = (restricted @ ev_.U) / restricted.sum(axis=2)[:, :, None]
                        best = sv.argmax(axis=2)
                        srt = np.sort(sv, axis=2)
                        for b, r in np.argwhere(srt[:, :, -1] - srt[:, :, -2] <= ev_.tie_band):
                            best[b, r] = evaluate_signal_exact(self.cache, priors[b], int(rows[r]),
                                                               self.U_exact, self.d,
                                                               ev_.tie_order).best_strategy
                        post = W / m[:, :, None]
                        for b, p in enumerate(priors):
                            for r, row in enumerate(rows):
                                c = cons[b, r]
                                self.considered_flags[(label, p.prior_id, int(row))] = c.copy()
                                obs, ys = _signal_desc(self.cache, self.space, int(row))
                                entering = [t for t in np.flatnonzero(c & ~self.space.initial_mask)]
                                rec = {"prior_id": p.prior_id, "w1": p.w[0], "w2": p.w[1], "w3": p.w[2],
                                       "experiment_budget": s.budget, "allocation_id": int(a),
                                       "allocation": _alloc_str(self.cache, a),
                                       "joint_signal_id": int(row - blk.start),
                                       "ordered_observations": obs, "interventional_outcomes": ys,
                                       "predictive_probability": m[b, r],
                                       "consideration_set_size": int(c.sum()),
                                       "consideration_set": "; ".join(self.labels[t] for t in np.flatnonzero(c)),
                                       "previously_excluded_models_entering": "; ".join(self.labels[t] for t in entering),
                                       "new_theories_entering": "; ".join(sorted(
                                           {self.space.models[t].theory for t in entering} & set(self.excl))),
                                       "within_theory_entries": "; ".join(
                                           self.labels[t] for t in entering if self.space.models[t].theory in self.incl),
                                       "initial_models_excluded": "; ".join(
                                           self.labels[t] for t in self.space.initial if not c[t]),
                                       "posterior_optimal_strategy": int(best[b, r]),
                                       "baseline_strategy": int(ev.baseline_strategy[idx[b]])}
                                for t, lab in enumerate(self.space.models):
                                    rec[f"posterior_{lab.column}"] = post[b, r, t]
                                recs.append(rec)
        df = pd.DataFrame(recs)
        df["_o"] = df["prior_id"].map(lambda x: -1 if x == "uniform" else x)
        return df.sort_values(["_o", "experiment_budget", "joint_signal_id"], kind="stable") \
                 .drop(columns="_o").reset_index(drop=True)

    # ------------------------------------------------------ analytical conditions
    def conditions_and_mechanisms(self, audit: pd.DataFrame):
        grid = self.ev.priors
        W_exact = [p.w_exact for p in grid]
        optimal = {label: s.selected for label, s in self.sol.items()}
        allocs = sorted(set(np.concatenate(list(optimal.values())).tolist())
                        | set(np.concatenate([s.selected for s in self.sol_u.values()]).tolist()))
        cond_rows, mech_rows = [], []
        mismatches = checked = 0
        cid = 0
        for a in allocs:
            blk = self.cache.block(a)
            classes = defaultdict(list)
            for row in range(blk.start, blk.stop):
                classes[_class_key(self.cache, row)].append(row)
            for key, rows in classes.items():
                lik = self.cache.exact_row_likelihood(rows[0])
                S_bg = sum(lik[t] for t in range(self.space.n_models) if not self.space.initial_mask[t])
                l_init = [lik[t] for t in self.space.initial]
                groups = defaultdict(list)
                for t in range(self.space.n_models):
                    if self.space.initial_mask[t]:
                        groups[("initial", t)].append(t)
                    else:
                        groups[("background", lik[t])].append(t)
                for (kind, gkey), members in groups.items():
                    if kind == "background":
                        lt = gkey
                        kappa = [self.b * lt - self.d * self.b * S_bg - self.d * self.Mmass * lk for lk in l_init]
                        role = "entry of previously excluded model(s)"
                    else:
                        j = self.space.initial.index(gkey)
                        lt = lik[gkey]
                        kappa = [(self.Mmass * l_init[j] if k == j else 0) - self.d * self.Mmass * l_init[k]
                                 - self.d * self.b * S_bg for k in range(3)]
                        role = "retention of initially considered model"
                    holds = np.array([sum(k * w for k, w in zip(kappa, we)) > 0 for we in W_exact])
                    # verify against the solver's consideration sets at grid points where a is optimal
                    for label, sel in optimal.items():
                        for i in np.flatnonzero(sel == a):
                            for row in rows:
                                flags = self.considered_flags[(label, grid[i].prior_id, row)]
                                for t in members:
                                    checked += 1
                                    mismatches += bool(flags[t]) != bool(holds[i])
                    classes_of = sorted({"new theory" if self.space.models[t].theory in self.excl else
                                         ("within-theory parameterisation" if not self.space.initial_mask[t]
                                          else "initially considered model") for t in members})
                    scale = max(abs(k) for k in kappa) or Fraction(1)
                    rec = {"condition_id": cid, "allocation_id": a, "allocation": _alloc_str(self.cache, a),
                           "signal_class": _class_label(self.cache, self.space, key),
                           "ordered_signals_in_class": len(rows), "role": role,
                           "models": "; ".join(self.labels[t] for t in members),
                           "theories": ", ".join(sorted({self.space.models[t].theory for t in members})),
                           "classification": "; ".join(classes_of),
                           "likelihood_exact": str(lt), "likelihood": float(lt),
                           "kappa1_exact": str(kappa[0]), "kappa2_exact": str(kappa[1]), "kappa3_exact": str(kappa[2]),
                           "kappa1": float(kappa[0]), "kappa2": float(kappa[1]), "kappa3": float(kappa[2]),
                           "condition": (f"{_fmt(kappa[0] / scale, 8)}*w1 + {_fmt(kappa[1] / scale, 8)}*w2 + "
                                         f"{_fmt(kappa[2] / scale, 8)}*w3 > 0"),
                           "condition_in_w1_w2": (f"{_fmt((kappa[0] - kappa[2]) / scale, 8)}*w1 + "
                                                  f"{_fmt((kappa[1] - kappa[2]) / scale, 8)}*w2 + "
                                                  f"{_fmt(kappa[2] / scale, 8)} > 0"),
                           "single_weight_form": _threshold_form(kappa),
                           "grid_priors_satisfying_condition": int(holds.sum())}
                    for label, sel in optimal.items():
                        here = sel == a
                        rec[f"grid_priors_where_optimal_budget_{label}"] = int(here.sum())
                        rec[f"of_which_satisfying_budget_{label}"] = int((holds & here).sum())
                    cond_rows.append(rec)
                    for label, sel in optimal.items():
                        here = np.flatnonzero(sel == a)
                        if len(here) == 0:
                            continue
                        sub = audit[(audit["experiment_budget"] == self.sol[label].budget)
                                    & (audit["allocation_id"] == a) & (audit["prior_id"] != "uniform")
                                    & (audit["joint_signal_id"].isin([r - blk.start for r in rows]))]
                        prob = sub.groupby("prior_id")["predictive_probability"].sum()
                        mech_rows.append({
                            "experiment_budget": self.sol[label].budget, "allocation_id": a,
                            "allocation": _alloc_str(self.cache, a),
                            "signal_class": _class_label(self.cache, self.space, key),
                            "ordered_signals_in_class": len(rows),
                            "grid_priors_where_allocation_optimal": len(here),
                            "signal_probability_min": prob.min(), "signal_probability_mean": prob.mean(),
                            "signal_probability_max": prob.max(),
                            "role": role, "models": rec["models"], "theories": rec["theories"],
                            "classification": rec["classification"], "condition_id": cid,
                            "condition": rec["condition"], "single_weight_form": rec["single_weight_form"],
                            "grid_priors_satisfying_condition_where_optimal": int(holds[here].sum()),
                            "share_satisfying": float(holds[here].mean())})
                    cid += 1
        self.V.check("RECONSIDERATION", "Exact analytical prior conditions reproduce the solver's consideration "
                     "sets at every grid prior and ordered signal of the optimal allocation", mismatches == 0,
                     f"{checked} (prior, signal, model) comparisons, {mismatches} mismatches")
        return pd.DataFrame(cond_rows), pd.DataFrame(mech_rows)

    # ------------------------------------------------------------ workbook
    def write(self, results_dir, budget_labels) -> dict:
        pl = self.prior_level()
        summary = self.theory_summary(pl)
        within = self.within_theory()
        audit = self.signal_audit()
        conditions, mechanisms = self.conditions_and_mechanisms(audit)
        audit_path = results_dir / "theory_reconsideration_signal_audit.csv"
        audit.to_csv(audit_path, index=False)
        pl.to_csv(results_dir / "theory_reconsideration_prior_level.csv", index=False)
        if len(audit) <= AUDIT_WORKBOOK_LIMIT:
            audit_sheet = audit
            audit_note = "complete (also in results/theory_reconsideration_signal_audit.csv)"
        else:
            audit_sheet = audit.groupby(["experiment_budget", "allocation", "interventional_outcomes"]).agg(
                priors=("prior_id", "nunique"), mean_predictive_probability=("predictive_probability", "mean"),
                mean_consideration_set_size=("consideration_set_size", "mean")).reset_index()
            audit_note = "summarised; complete ordered-signal audit in results/theory_reconsideration_signal_audit.csv"
        notes = pd.DataFrame({"item": [
            "Model reconsideration", "Theory reconsideration", "Within-theory reconsideration",
            "Union rule", "Initially considered models", "Initially excluded theories",
            "Analytical conditions", "Signal grouping", "Signal audit", "Subjective vs objective",
            "Boundary cases"], "definition": [
            "A previously excluded model (T,h) has posterior > d after updating over all 38 models.",
            "An initially excluded theory (no model in TC_initial) has at least one model in the posterior "
            "consideration set.",
            "A new parameterisation of an initially considered theory (T1, T3, T6) enters, e.g. (T1,h3).",
            "Theory-level probabilities are sum_y m(y) 1[some model of T enters at y]: unions, not sums of "
            "model marginals. expected_number_new_theories is an expectation (sum of probabilities).",
            ", ".join(self.labels[t] for t in self.space.initial),
            ", ".join(self.excl),
            "posterior(theta|y) > d  <=>  kappa1*w1 + kappa2*w2 + kappa3*w3 > 0 with exact rational kappa "
            "(see module docstring). Displayed coefficients are scaled so max |kappa| = 1; exact values in "
            "kappa*_exact columns.",
            "Ordered observational sequences differing only in order are grouped in the readable tables "
            "(identical likelihoods, predictive probabilities summed). The audit keeps ordered signals.",
            audit_note,
            "All probabilities use the DM's subjective predictive distribution m(y) under her own prior; "
            "the true observational distribution is not used here.",
            "Posteriors within the numerical band of d and strategy near-ties are resolved in exact arithmetic."]})
        sheets = {"Notes": notes, "Theory summary": summary, "Mechanisms": mechanisms,
                  "Prior-level theory probs": pl, "Signal audit": audit_sheet,
                  "Within-theory params": within, "Analytical conditions": conditions}
        write_workbook(results_dir / "theory_reconsideration.xlsx", sheets)
        return {"prior_level": pl, "summary": summary, "within": within, "audit": audit,
                "conditions": conditions, "mechanisms": mechanisms}
