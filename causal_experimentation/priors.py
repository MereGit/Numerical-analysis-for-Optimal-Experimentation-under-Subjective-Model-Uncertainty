"""Prior simplex grid over the initially considered models (full support kept)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .calibration import Calibration
from .models import ModelSpace


@dataclass
class Prior:
    prior_id: object                 # int for grid points, "uniform" for the benchmark
    j: tuple | None                  # lattice coordinates (j1, j2, j3) or None
    w_exact: tuple                   # normalised weights on the initial models (Fraction)
    mu_exact: tuple                  # full prior over all models (Fraction)

    def __post_init__(self):
        self.w = np.array([float(x) for x in self.w_exact])
        self.mu = np.array([float(x) for x in self.mu_exact])

    @property
    def entropy(self) -> float:
        return float(-sum(x * math.log(x) for x in self.w if x > 0))

    @property
    def normalized_entropy(self) -> float:
        return self.entropy / math.log(len(self.w))


def make_prior(prior_id, j, w_exact, cal: Calibration, space: ModelSpace) -> Prior:
    mass, background = cal.num("considered_mass"), cal.num("background_prior")
    d = cal.num("d")
    if len(w_exact) != len(space.initial):
        raise ValueError("one weight per initially considered model is required")
    if sum(w_exact) != 1:
        raise ValueError("normalised weights must sum to one")
    mu = [background] * space.n_models
    for k, idx in enumerate(space.initial):
        mu[idx] = mass * w_exact[k]
    if sum(mu) != 1:
        raise ValueError(f"prior {prior_id} does not sum to one: check background_prior "
                         "and considered_mass against the size of the model space")
    if not all(x > 0 for x in mu):
        raise ValueError(f"prior {prior_id} does not have full support")
    considered = [t for t, x in enumerate(mu) if x > d]
    if sorted(considered) != sorted(space.initial):
        raise ValueError(f"prior {prior_id}: {{theta: mu > d}} differs from TC_initial")
    return Prior(prior_id, j, tuple(w_exact), tuple(mu))


def generate_prior_grid(cal: Calibration, space: ModelSpace) -> list[Prior]:
    """w_i = min_weight + (1 - 3 min_weight) j_i / G with j1 + j2 + j3 = G."""
    if len(space.initial) != 3:
        raise ValueError("the ternary prior grid requires exactly three initial models")
    G, low = cal.G, cal.num("min_weight")
    span = 1 - 3 * low
    grid = []
    for j1 in range(G + 1):
        for j2 in range(G - j1 + 1):
            j3 = G - j1 - j2
            w = tuple(low + span * Fraction(ji, G) for ji in (j1, j2, j3))
            grid.append(make_prior(len(grid), (j1, j2, j3), w, cal, space))
    return grid


def uniform_prior(cal: Calibration, space: ModelSpace) -> Prior:
    k = len(space.initial)
    return make_prior("uniform", None, tuple(Fraction(1, k) for _ in range(k)), cal, space)


def restricted_prior_exact(prior: Prior, space: ModelSpace, d) -> list:
    """Prior restricted to {mu > d} and renormalised (exact)."""
    kept = [x if x > d else 0 for x in prior.mu_exact]
    total = sum(kept)
    return [x / total for x in kept]


def baseline_strategy_exact(prior: Prior, space: ModelSpace, U_exact, d, tie_order=None):
    """Exact strategy values under the restricted prior; exact ties broken by tie_order."""
    from .exact import break_strategy_tie
    mu_d = restricted_prior_exact(prior, space, d)
    values = [sum(mu_d[t] * U_exact[t][s] for t in range(space.n_models))
              for s in range(space.n_strategies)]
    best = max(values)
    return values, break_strategy_tie([s for s, v in enumerate(values) if v == best], tie_order)
