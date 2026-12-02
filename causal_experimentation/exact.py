"""Exact rational evaluation of a single signal realisation.

Used only for numerical boundary cases detected by the vectorised solver:
posterior probabilities within ``boundary_band`` of the threshold d, and
signals whose two best final strategies are within ``strategy_tie_band``.
The strict inequality posterior > d and the strategy tie rule
(``Calibration.strategy_tie_order``) are then applied in exact arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass


def break_strategy_tie(tied, tie_order=None) -> int:
    """Most preferred strategy among exactly tied ones (tie_order: most preferred first)."""
    tied = list(tied)
    if not tie_order:
        return min(tied)
    for s in tie_order:
        if s in tied:
            return s
    raise ValueError(f"strategy tie order {tie_order} does not cover tied strategies {tied}")


@dataclass
class ExactSignal:
    likelihood: list
    joint: list            # W(y, theta) = L(y | theta) mu(theta)
    predictive: object     # m(y)
    posterior: list
    considered: list       # bool per model, posterior > d
    restricted: list       # restricted and renormalised posterior
    strategy_values: list
    best_strategy: int
    tied_strategies: list


def evaluate_signal_exact(cache, prior, row: int, U_exact, d, tie_order=None) -> ExactSignal:
    lik = cache.exact_row_likelihood(row)
    joint = [l * m for l, m in zip(lik, prior.mu_exact)]
    m = sum(joint)
    posterior = [w / m for w in joint]
    considered = [w > d * m for w in joint]          # strict inequality, exact
    total = sum(w for w, c in zip(joint, considered) if c)
    restricted = [w / total if c else 0 * w for w, c in zip(joint, considered)]
    n_s = len(U_exact[0])
    values = [sum(restricted[t] * U_exact[t][s] for t in range(len(restricted)))
              for s in range(n_s)]
    best = max(values)
    tied = [s for s, v in enumerate(values) if v == best]
    return ExactSignal(lik, joint, m, posterior, considered, restricted, values,
                       break_strategy_tie(tied, tie_order), tied)
