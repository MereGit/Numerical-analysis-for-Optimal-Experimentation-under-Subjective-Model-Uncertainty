"""Explicit observational experimental technology (ordered-sample representation).

One observational draw reveals z = (X1, X2, XD).  The fundamental likelihood

    L_O[z, h] = P(Z = z | h),        shape (8, 6),

is a garbling of the fully revealing experiment (the 6 x 6 identity, which
would reveal h): every entry is strictly positive, so a single draw is
compatible with every candidate distribution.  The matrix is fixed across
priors, budgets, theories, interventional precision and observational scale.

An observational experiment of scale n_o yields the ordered sequence
y_o = (z_1, ..., z_{n_o}) in Z^{n_o}; draws are conditionally independent, so

    phi(y_o | theta) = prod_t L_O_MODELS[z_t, theta],

with no combinatorial coefficient.  Permutations of the same draws are
distinct signals.  Models sharing h share the column L_O[:, h] whatever their
causal theory, including theories that omit some of the variables.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .calibration import Calibration, to_fraction
from .models import ASSIGNMENTS, ModelSpace, Primitives

OBSERVATIONAL_SIGNALS = list(ASSIGNMENTS)          # (0,0,0), (0,0,1), ..., (1,1,1)
N_SIGNALS = len(OBSERVATIONAL_SIGNALS)


class ObservationalMismatchError(ValueError):
    """The fixed observational matrix disagrees with the analytical joints."""


@dataclass
class ObservationalTechnology:
    parameterizations: list          # column order of L_O
    base_exact: list                 # 8 x 6 Fractions
    base: np.ndarray                 # 8 x 6 floats (L_O)
    models_exact: list               # 8 x M Fractions
    models: np.ndarray               # 8 x M floats (L_O_MODELS)
    model_h_index: np.ndarray        # (M,) column of L_O used by each model
    true_parameterization: str
    true_index: int
    q_true: np.ndarray               # (8,) = L_O[:, true]
    q_true_exact: list

    def sequences(self, n_o: int) -> np.ndarray:
        """All ordered sequences in Z^{n_o}, lexicographic, shape (8**n_o, n_o)."""
        seqs = list(itertools.product(range(N_SIGNALS), repeat=n_o))
        return np.array(seqs, dtype=np.int64).reshape(len(seqs), n_o)

    def construct_observational_likelihood(self, n_o: int):
        """phi(y_o | theta) for every ordered sequence (rows) and model (columns)."""
        signals = self.sequences(n_o)
        if n_o == 0:
            return signals, np.ones((1, self.models.shape[1]))
        L = np.ones((len(signals), self.models.shape[1]))
        for t in range(n_o):
            L *= self.models[signals[:, t], :]
        if L.shape != (N_SIGNALS ** n_o, self.models.shape[1]):
            raise AssertionError("unexpected observational likelihood shape")
        if not np.allclose(L.sum(axis=0), 1.0, rtol=0, atol=1e-12):
            raise AssertionError(f"observational likelihood columns do not sum to one (n_o={n_o})")
        return signals, L

    def true_sequence_probability(self, signals: np.ndarray) -> np.ndarray:
        p = np.ones(len(signals))
        for t in range(signals.shape[1]):
            p *= self.q_true[signals[:, t]]
        return p

    def exact_sequence_likelihood(self, seq) -> list:
        out = []
        for t in range(len(self.models_exact[0])):
            lik = Fraction(1)
            for z in seq:
                lik *= self.models_exact[int(z)][t]
            out.append(lik)
        return out


def build_observational_technology(cal: Calibration, space: ModelSpace,
                                   prims_exact: Primitives) -> ObservationalTechnology:
    order = list(cal.observational_parameterizations)
    base_exact = [[to_fraction(x) for x in row] for row in cal.observational_likelihood]
    if len(base_exact) != N_SIGNALS or any(len(r) != len(order) for r in base_exact):
        raise ObservationalMismatchError(
            f"observational likelihood must be {N_SIGNALS} x {len(order)}")
    # The analytical construction must reproduce the fixed numerical matrix exactly.
    mismatches = []
    for k, h in enumerate(order):
        if h not in prims_exact.joints:
            raise ObservationalMismatchError(f"parameterization {h} not in the model space")
        for z in range(N_SIGNALS):
            if base_exact[z][k] != prims_exact.joints[h][z]:
                mismatches.append((h, OBSERVATIONAL_SIGNALS[z], str(base_exact[z][k]),
                                   str(prims_exact.joints[h][z])))
    if mismatches:
        raise ObservationalMismatchError(
            "fixed L_O disagrees with the analytical joint distributions: "
            + "; ".join(f"{h} z={z}: fixed {a} vs analytical {b}" for h, z, a, b in mismatches[:8]))
    h_index = np.array([order.index(m.h) for m in space.models], dtype=np.int64)
    models_exact = [[base_exact[z][h_index[t]] for t in range(space.n_models)] for z in range(N_SIGNALS)]
    true_h = cal.true_parameterization
    if true_h not in order:
        raise ValueError(f"true parameterization {true_h} not in {order}")
    ti = order.index(true_h)
    base = np.array([[float(x) for x in row] for row in base_exact])
    return ObservationalTechnology(
        parameterizations=order, base_exact=base_exact, base=base,
        models_exact=models_exact, models=base[:, h_index], model_h_index=h_index,
        true_parameterization=true_h, true_index=ti,
        q_true=base[:, ti].copy(), q_true_exact=[base_exact[z][ti] for z in range(N_SIGNALS)])
