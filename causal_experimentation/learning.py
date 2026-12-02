"""Objective diagnostics of observational learning relative to the TRUE distribution.

These diagnostics are separate from the DM's experimentation problem.  For an
observational experiment of scale n_o, each ordered sequence y_o is weighted by
its probability under the true observational distribution q_true = L_O[:, h*]
(h* = TRUE_PARAMETERIZATION), while beliefs are the DM's full subjective
posterior over all 38 models (prior mu, ordinary model likelihoods):

    true_signal_probability[y_o] = prod_t q_true[z_t]
    posterior[y_o, theta]        = mu(theta) phi(y_o|theta) / sum mu phi
    posterior_h[y_o, h]          = sum_{theta with parameterisation h} posterior[y_o, theta]

The true observational distribution does not identify a causal theory (h67 is
admissible under T0, T1, T2, T6 and T7), so no causal-structure diagnostic is
computed here.  Threshold events (posterior_h > 1/2, the true h being the
strict posterior mode, posterior > d) within ``boundary_band`` are resolved in
exact rational arithmetic.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pandas as pd

from .observational import ObservationalTechnology


def _exact_observational(prior, seq, obs: ObservationalTechnology, d, n_h: int):
    lik = obs.exact_sequence_likelihood(seq)
    joint = [l * m for l, m in zip(lik, prior.mu_exact)]
    m = sum(joint)
    post = [w / m for w in joint]
    post_h = [Fraction(0)] * n_h
    for t, p in enumerate(post):
        post_h[int(obs.model_h_index[t])] += p
    considered = [w > d * m for w in joint]
    return post, post_h, considered


def observational_learning(priors, obs: ObservationalTechnology, cache, space, cal, validator,
                           progress: bool = True) -> pd.DataFrame:
    d, d_exact, band = cal.fl("d"), cal.num("d"), cal.boundary_band
    hs = obs.parameterizations
    n_h, ti = len(hs), obs.true_index
    true_h = obs.true_parameterization
    Hm = np.zeros((space.n_models, n_h))
    Hm[np.arange(space.n_models), obs.model_h_index] = 1.0
    true_models = np.flatnonzero(obs.model_h_index == ti)
    others = [k for k in range(n_h) if k != ti]
    bs, chunk = max(1, int(cal.batch_size)), max(1, int(cal.row_chunk))
    records = []
    for n_o in range(cache.max_n_o + 1):
        seqs, Lo = cache.obs_signals[n_o], cache.obs_lik[n_o]
        ptrue = obs.true_sequence_probability(seqs)
        validator.track("true sequence probabilities |sum - 1|", abs(ptrue.sum() - 1))
        for k0 in range(0, len(priors), bs):
            batch = priors[k0:k0 + bs]
            Mu = np.stack([p.mu for p in batch])
            B = len(batch)
            acc = {"post_h": np.zeros((B, n_h)), "entropy": np.zeros(B), "top": np.zeros(B),
                   "half": np.zeros(B), "any_true": np.zeros(B), "n_true": np.zeros(B), "mass": np.zeros(B)}
            for r0 in range(0, len(seqs), chunk):
                r1 = min(len(seqs), r0 + chunk)
                W = Lo[None, r0:r1, :] * Mu[:, None, :]
                m = W.sum(axis=2)
                post_h = (W / m[:, :, None]) @ Hm                             # (B, R, n_h)
                considered = W > d * m[:, :, None]
                p_true = post_h[:, :, ti]
                best_other = post_h[:, :, others].max(axis=2)
                top = p_true > best_other            # true h is the mode; ties -> earlier h in order
                half = p_true > 0.5
                near_d = (np.abs(W - d * m[:, :, None]) <= band * m[:, :, None]).any(axis=2)
                near = near_d | (np.abs(p_true - best_other) <= band) | (np.abs(p_true - 0.5) <= band)
                for b, r in np.argwhere(near):
                    seq = tuple(int(z) for z in seqs[r0 + r])
                    _, ph, cons = _exact_observational(batch[b], seq, obs, d_exact, n_h)
                    new_top = all(ph[ti] > ph[k] for k in others)
                    new_half = ph[ti] > Fraction(1, 2)
                    changed = (new_top != bool(top[b, r]) or new_half != bool(half[b, r])
                               or any(c != bool(x) for c, x in zip(cons, considered[b, r])))
                    top[b, r], half[b, r], considered[b, r] = new_top, new_half, cons
                    validator.learning_boundary.append({
                        "prior_id": batch[b].prior_id, "n_o": n_o, "sequence": seq,
                        "posterior_true_h": float(ph[ti]), "float_decision_changed": changed})
                n_true = considered[:, :, true_models].sum(axis=2)
                w = ptrue[None, r0:r1]
                ent = -(post_h * np.log(np.where(post_h > 0, post_h, 1.0))).sum(axis=2)
                acc["post_h"] += (post_h * w[:, :, None]).sum(axis=1)
                acc["entropy"] += (ent * w).sum(axis=1)
                acc["top"] += (top * w).sum(axis=1)
                acc["half"] += (half * w).sum(axis=1)
                acc["any_true"] += ((n_true > 0) * w).sum(axis=1)
                acc["n_true"] += (n_true * w).sum(axis=1)
                acc["mass"] += w.sum(axis=1)
            prior_h = Mu @ Hm
            for b, p in enumerate(batch):
                rec = {"prior_id": p.prior_id,
                       "j1": p.j[0] if p.j else np.nan, "j2": p.j[1] if p.j else np.nan,
                       "j3": p.j[2] if p.j else np.nan,
                       "w1": p.w[0], "w2": p.w[1], "w3": p.w[2],
                       "true_parameterization": true_h, "n_o": n_o,
                       "number_of_ordered_signals": len(seqs),
                       f"prior_probability_{true_h}": prior_h[b, ti],
                       f"expected_posterior_{true_h}": acc["post_h"][b, ti],
                       "prior_entropy_parameterizations": float(-sum(x * math.log(x) for x in prior_h[b] if x > 0)),
                       "expected_posterior_entropy_parameterizations": acc["entropy"][b],
                       f"probability_{true_h}_highest_posterior": acc["top"][b],
                       f"probability_{true_h}_posterior_above_half": acc["half"][b],
                       f"probability_{true_h}_model_considered": acc["any_true"][b],
                       f"expected_number_{true_h}_models_considered": acc["n_true"][b]}
                for k, h in enumerate(hs):
                    rec[f"expected_posterior_{h}"] = acc["post_h"][b, k]
                validator.track("learning: |sum_h expected posterior_h - 1|", abs(acc["post_h"][b].sum() - 1))
                records.append(rec)
        if progress:
            print(f"  observational learning: n_o = {n_o} ({len(seqs)} ordered sequences) done", flush=True)
    df = pd.DataFrame(records)
    df["normalized_expected_posterior_entropy"] = df["expected_posterior_entropy_parameterizations"] / math.log(n_h)
    df["_order"] = df["prior_id"].map(lambda x: -1 if x == "uniform" else x)
    df = df.sort_values(["_order", "n_o"], kind="stable").drop(columns="_order").reset_index(drop=True)
    return df
