"""Feasible experimental allocations and joint likelihood matrices (ordered signals).

An allocation is n = (n_o, n_12, n_21, n_1D, n_2D).  For every allocation
feasible under the largest budget the joint likelihood matrix

    L_n[y, theta] = phi(y_o | theta) * prod_{active ij} eta_ij(y_ij | theta, n_ij)

is built once.  y = (y_o, y_I): y_o is an ORDERED sequence of n_o observational
draws (Z^{n_o}, no count aggregation, no multinomial coefficient) and y_I holds
one binary signal per active interventional experiment.  All allocation
matrices are stacked into a single matrix with allocation segments; these
objects are prior independent and never recomputed.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .calibration import Calibration
from .models import ModelSpace
from .observational import ObservationalTechnology


def enumerate_allocations(budget_units: int, cost_o: int, cost_i: int, n_relationships: int):
    """All nonnegative integer allocations with cost_o*n_o + cost_i*sum(n_I) <= budget."""
    if cost_o <= 0 or cost_i <= 0:
        raise ValueError("experimental unit costs must be positive")
    feasible = []
    for n_o in range(budget_units // cost_o + 1):
        max_units = (budget_units - cost_o * n_o) // cost_i
        for quad in itertools.product(range(max_units + 1), repeat=n_relationships):
            if sum(quad) <= max_units:
                feasible.append((n_o,) + quad)
    return feasible


class ErrorRates:
    """alpha(n) = alpha_bar exp(-lambda_alpha (n-1)), beta(n) likewise."""

    def __init__(self, cal: Calibration):
        self.alpha_bar, self.beta_bar = cal.num("alpha_bar"), cal.num("beta_bar")
        self.decay_alpha, self.decay_beta = cal.decay("alpha"), cal.decay("beta")

    @staticmethod
    def _rate(bar, decay, n, exact):
        if n < 1:
            raise ValueError("error rates are defined for positive scales only")
        value = bar * decay.factor_exact ** (n - 1)
        if exact:
            return value
        if decay.is_exact:
            return float(value)
        return float(bar) * math.exp(-decay.rate * (n - 1))

    def alpha(self, n: int, exact: bool = False):
        return self._rate(self.alpha_bar, self.decay_alpha, n, exact)

    def beta(self, n: int, exact: bool = False):
        return self._rate(self.beta_bar, self.decay_beta, n, exact)


def intervention_likelihood(h: int, n: int, y: int, rates: ErrorRates, exact: bool = False):
    """eta(y | theta) for one interventional experiment of scale n (one binary signal)."""
    if n == 0:
        return 1
    if h == 1:
        b = rates.beta(n, exact)
        return 1 - b if y == 1 else b
    a = rates.alpha(n, exact)
    return a if y == 1 else 1 - a


class ExperimentCache:
    """Allocations, costs and stacked ordered-signal likelihood matrices."""

    def __init__(self, cal: Calibration, space: ModelSpace, obs: ObservationalTechnology):
        self.cal, self.space, self.obs = cal, space, obs
        self.rates = ErrorRates(cal)
        unit = cal.num("cost_unit")
        cost_o, cost_i = cal.num("kappa_o") / unit, cal.num("kappa_I") / unit
        if cost_o.denominator != 1 or cost_i.denominator != 1:
            raise ValueError("experimental costs must be integer multiples of cost_unit")
        self.cost_o, self.cost_i = int(cost_o), int(cost_i)
        self.budget_units = {}
        for b in cal.budgets:
            units = b / unit
            if units.denominator != 1:
                raise ValueError("budgets must be integer multiples of cost_unit")
            self.budget_units[cal.budget_label(b)] = int(units)
        self.budget_values = {cal.budget_label(b): float(b) for b in cal.budgets}
        self.n_rel = len(space.relationships)
        self.H = space.H

        max_units = max(self.budget_units.values())
        self.allocations = sorted(enumerate_allocations(max_units, self.cost_o, self.cost_i, self.n_rel))
        self.alloc_array = np.array(self.allocations, dtype=np.int64)
        self.n_alloc = len(self.allocations)
        self.cost_units = self.cost_o * self.alloc_array[:, 0] + self.cost_i * self.alloc_array[:, 1:].sum(1)
        self.cost_exact = [unit * int(c) for c in self.cost_units]
        self.cost = np.array([float(c) for c in self.cost_exact])
        self.zero_index = self.allocations.index((0,) * (1 + self.n_rel))
        self.feasible = {label: self.cost_units <= units for label, units in self.budget_units.items()}
        # Deterministic tie-breaking rank: (c_E(n), n_o, n_12, n_21, n_1D, n_2D)
        keys = [(int(self.cost_units[a]),) + self.allocations[a] for a in range(self.n_alloc)]
        order = sorted(range(self.n_alloc), key=lambda a: keys[a])
        self.tie_rank = np.empty(self.n_alloc, dtype=np.int64)
        self.tie_rank[order] = np.arange(self.n_alloc)

        # Ordered observational likelihood matrices for every feasible scale
        self.max_n_o = int(self.alloc_array[:, 0].max())
        self.obs_signals, self.obs_lik = {}, {}
        for n_o in range(self.max_n_o + 1):
            self.obs_signals[n_o], self.obs_lik[n_o] = obs.construct_observational_likelihood(n_o)
        # Interventional likelihood matrices for every relationship and positive scale
        self.max_scale = int(self.alloc_array[:, 1:].max()) if self.n_rel else 0
        self.int_lik = {(r, n): self.intervention_matrix(r, n)
                        for r in range(self.n_rel) for n in range(1, self.max_scale + 1)}

        # Joint likelihood matrices, stacked by allocation
        blocks, obs_rows, y_rows, n_rows = [], [], [], []
        for alloc in self.allocations:
            L, seqs, ys = self._allocation_block(alloc)
            blocks.append(L)
            obs_rows.append(seqs)
            y_rows.append(ys)
            n_rows.append(L.shape[0])
        self.L = np.vstack(blocks)                       # (rows, M)
        self.signal_obs = np.vstack(obs_rows)            # (rows, max_n_o); -1 = no draw
        self.signal_y = np.vstack(y_rows)                # (rows, n_rel);   -1 = inactive
        self.n_rows = np.array(n_rows, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.n_rows)[:-1]]).astype(np.int64)
        self.alloc_of_row = np.repeat(np.arange(self.n_alloc), self.n_rows)

    # ------------------------------------------------------------------
    def intervention_matrix(self, r: int, n: int, exact: bool = False):
        """(2, M): eta(y=0 | theta) and eta(y=1 | theta) for relationship r at scale n."""
        h = self.H[:, r]
        lik = [[intervention_likelihood(int(hh), n, y, self.rates, exact) for hh in h] for y in (0, 1)]
        return lik if exact else np.array(lik, dtype=float)

    def _allocation_block(self, alloc):
        n_o, scales = alloc[0], alloc[1:]
        M = self.space.n_models
        active = [(r, n) for r, n in enumerate(scales) if n > 0]
        int_lik = np.ones((1, M))
        for r, n in active:                               # last active varies fastest
            int_lik = (int_lik[:, None, :] * self.int_lik[(r, n)][None, :, :]).reshape(-1, M)
        y_list = list(itertools.product((0, 1), repeat=len(active)))
        y_active = np.array(y_list, dtype=np.int64).reshape(len(y_list), len(active))
        y_full = -np.ones((len(y_list), self.n_rel), dtype=np.int64)
        for k, (r, _) in enumerate(active):
            y_full[:, r] = y_active[:, k]
        obs_L, seqs = self.obs_lik[n_o], self.obs_signals[n_o]
        n_s, n_y = obs_L.shape[0], int_lik.shape[0]
        # ordered observational sequence (outer) x interventional outcomes (inner)
        L = (obs_L[:, None, :] * int_lik[None, :, :]).reshape(n_s * n_y, M)
        padded = -np.ones((n_s, self.max_n_o), dtype=np.int64)
        padded[:, :n_o] = seqs
        return L, np.repeat(padded, n_y, axis=0), np.tile(y_full, (n_s, 1))

    # ------------------------------------------------------------------
    def block(self, a: int) -> slice:
        return slice(int(self.offsets[a]), int(self.offsets[a] + self.n_rows[a]))

    def row_sequence(self, row: int) -> tuple:
        return tuple(int(z) for z in self.signal_obs[row] if z >= 0)

    def exact_row_likelihood(self, row: int) -> list:
        """Exact (Fraction) likelihood of an ordered joint signal under every model."""
        alloc = self.allocations[int(self.alloc_of_row[row])]
        seq = self.row_sequence(row)
        ys = [int(y) for y in self.signal_y[row]]
        out = self.obs.exact_sequence_likelihood(seq)
        for t in range(self.space.n_models):
            for r, y in enumerate(ys):
                if y >= 0:
                    out[t] = out[t] * intervention_likelihood(int(self.H[t, r]), alloc[1 + r], y,
                                                              self.rates, exact=True)
        return out

    def signal_rows_within(self, budget_label: str) -> int:
        return int(self.n_rows[self.feasible[budget_label]].sum())

    def experiment_type(self, a: int) -> str:
        n_o, n_i = self.alloc_array[a, 0], self.alloc_array[a, 1:].sum()
        if n_o == 0 and n_i == 0:
            return "No experimentation"
        if n_i == 0:
            return "Observational only"
        if n_o == 0:
            return "Interventional only"
        return "Mixed experimentation"

    def allocation_filename(self, a: int) -> str:
        n = self.alloc_array[a]
        names = self.space.relationship_names
        return "L_o{}_".format(n[0]) + "_".join(f"{nm}_{k}" for nm, k in zip(names, n[1:])) + ".csv"
