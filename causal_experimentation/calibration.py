"""Calibration of the experimentation exercise.

Every numerical primitive is stored as an exact decimal or rational string
(``"0.4"``, ``"1/65"``).  From these strings the code builds

* floating-point values used by the vectorised solver, and
* exact ``fractions.Fraction`` values used to verify the floating-point
  primitives and to resolve numerical boundary cases exactly (posterior
  probabilities numerically indistinguishable from the consideration
  threshold ``d`` and near-ties between final strategies).

Decay rates of the experimental error probabilities may be written
``"log(x)"`` with a rational ``x``, so that ``exp(-lambda) = 1/x`` is exactly
rational, or as a plain number.  In the latter case the exact layer uses the
binary value of ``exp(-lambda)`` and a warning is written to the validation
report.

A different exercise is obtained with ``Calibration.from_overrides({...})``
or by passing a JSON file of overrides to
``run_comparative_statics.py --calibration``.  No solver code has to change.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field, fields
from fractions import Fraction

_LOG_PATTERN = re.compile(r"^\s*log\(\s*([^()]+?)\s*\)\s*$")


def to_fraction(value) -> Fraction:
    """Exact rational value of a calibration entry (``"1/65"``, ``"0.4"``, 3, ...)."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("a boolean is not a numeric calibration value")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        # repr() gives the shortest decimal that round-trips, i.e. what was typed.
        return Fraction(repr(value))
    return Fraction(str(value).replace(" ", ""))


@dataclass(frozen=True)
class DecayFactor:
    """exp(-lambda) for an error-probability decay rate lambda."""

    spec: str
    rate: float
    factor: float
    factor_exact: Fraction
    is_exact: bool


def decay_factor(spec) -> DecayFactor:
    text = str(spec)
    match = _LOG_PATTERN.match(text)
    if match:
        base = to_fraction(match.group(1))
        if base <= 0:
            raise ValueError(f"log argument must be positive in {text!r}")
        exact = 1 / base
        return DecayFactor(text, math.log(float(base)), float(exact), exact, True)
    rate = float(to_fraction(text))
    value = math.exp(-rate)
    return DecayFactor(text, rate, value, Fraction(value), False)


ALL_PARAMETERIZATIONS = ["h0", "h3", "h4", "h5", "h2D", "h67"]

# Fundamental observational likelihood L_O[z, h] = P(Z = z | h) for one draw of
# Z = (X1, X2, XD); rows z = 000, 001, ..., 111, columns ALL_PARAMETERIZATIONS.
# Derived from the analytical joints at rho = 0.4; the code verifies the match
# exactly and raises an error otherwise.
DEFAULT_OBSERVATIONAL_LIKELIHOOD = [
    ["0.125", "0.245", "0.203", "0.195", "0.133", "0.220"],
    ["0.125", "0.105", "0.147", "0.055", "0.117", "0.080"],
    ["0.125", "0.045", "0.087", "0.095", "0.117", "0.070"],
    ["0.125", "0.105", "0.063", "0.155", "0.133", "0.130"],
    ["0.125", "0.105", "0.063", "0.155", "0.133", "0.130"],
    ["0.125", "0.045", "0.087", "0.095", "0.117", "0.070"],
    ["0.125", "0.105", "0.147", "0.055", "0.117", "0.080"],
    ["0.125", "0.245", "0.203", "0.195", "0.133", "0.220"],
]


def _default_theories():
    full = ["X1", "X2", "XD"]
    return {
        "T0": {"vertices": ["XD"], "edges": []},
        "T1": {"vertices": ["X1", "XD"], "edges": [["X1", "XD"]]},
        "T2": {"vertices": ["X2", "XD"], "edges": [["X2", "XD"]]},
        "T3": {"vertices": full, "edges": [["X1", "X2"], ["X2", "XD"]]},
        "T4": {"vertices": full, "edges": [["X2", "X1"], ["X1", "XD"]]},
        "T5": {"vertices": full, "edges": [["X1", "XD"], ["X2", "XD"]]},
        "T6": {"vertices": full, "edges": [["X1", "X2"], ["X1", "XD"], ["X2", "XD"]]},
        "T7": {"vertices": full, "edges": [["X2", "X1"], ["X1", "XD"], ["X2", "XD"]]},
    }


def _default_admissible():
    every = list(ALL_PARAMETERIZATIONS)
    return {
        "T0": every, "T1": every, "T2": every,
        "T3": ["h0", "h3", "h2D"],
        "T4": ["h0", "h4"],
        "T5": ["h0", "h5", "h2D"],
        "T6": every, "T7": every,
    }


@dataclass
class Calibration:
    # ---- observational distributions -------------------------------------
    rho: str = "0.4"
    tau_over_rho: str = "1/2"            # tau = rho / 2
    # ---- monetary quantities (millions of euros) --------------------------
    R: str = "10"
    K: str = "5.5"
    k1: str = "0.4"                       # cost of intervening on X1
    k2: str = "0.9"                       # cost of intervening on X2
    omega_p: str = "1.3"                  # policy budget
    # ---- experimental costs and budgets ------------------------------------
    kappa_o: str = "0.04"
    kappa_I: str = "0.05"
    experiment_budgets: tuple = ("0.10", "0.20")
    cost_unit: str = "0.01"               # integer cost units for feasibility
    # ---- consideration threshold -------------------------------------------
    d: str = "1/50"
    # ---- experimental technology --------------------------------------------
    alpha_bar: str = "0.1"
    beta_bar: str = "0.2"
    lambda_alpha: str = "log(2)"
    lambda_beta: str = "log(2)"
    # ---- prior distribution --------------------------------------------------
    G: int = 50
    min_weight: str = "0.05"
    background_prior: str = "1/65"
    considered_mass: str = "30/65"
    # ---- model space ----------------------------------------------------------
    theories: dict = field(default_factory=_default_theories)
    admissible: dict = field(default_factory=_default_admissible)
    initial_considered: list = field(
        default_factory=lambda: [["T1", "h5"], ["T3", "h3"], ["T6", "h67"]])
    policies: dict = field(default_factory=lambda: {
        "p0": {}, "p1": {"X1": 1}, "p2": {"X2": 1}, "p12": {"X1": 1, "X2": 1}})
    relationships: list = field(default_factory=lambda: [
        ["X1", "X2"], ["X2", "X1"], ["X1", "XD"], ["X2", "XD"]])
    # ---- observational experimental technology ----------------------------------
    observational_parameterizations: list = field(default_factory=lambda: list(ALL_PARAMETERIZATIONS))
    observational_likelihood: list = field(
        default_factory=lambda: [list(r) for r in DEFAULT_OBSERVATIONAL_LIKELIHOOD])
    # True observational data-generating process: used ONLY for the objective
    # learning diagnostics, never in the DM's subjective optimisation.
    true_parameterization: str = "h67"
    # ---- tie-breaking between exactly indifferent final strategies ---------------
    # Strategy ids, most preferred first: 0 = do not invest, 1 = invest without
    # intervention, 2 = invest + intervene on X1 (training), 3 = invest + intervene
    # on X2 (process), 4 = invest + intervene on both.  Investing beats not
    # investing; among interventions: none > X1 > X2 > both.
    strategy_tie_order: list = field(default_factory=lambda: [1, 2, 3, 4, 0])
    # ---- numerical parameters --------------------------------------------------
    tol: float = 1e-10                    # co-optimality of allocations
    boundary_band: float = 1e-9           # |posterior - d| <= band  -> exact check
    strategy_tie_band: float = 1e-9       # best-two strategy gap <= band -> exact check
    batch_size: int = 32                  # priors per vectorised batch
    row_chunk: int = 4096                 # ordered signal rows per vectorised chunk
    # ---- benchmark-specific validation targets ---------------------------------
    # Set to {} (or edit) when changing budgets, costs or the model space.
    expected_counts: dict = field(default_factory=lambda: {
        "n_theories": 8, "n_parameterizations": 6, "n_models": 38,
        "allocations": {"0.10": 21, "0.20": 127},
        "signal_rows": {"0.10": 177, "0.20": 45449},
    })

    # ------------------------------------------------------------------ access
    def num(self, name: str) -> Fraction:
        return to_fraction(getattr(self, name))

    def fl(self, name: str) -> float:
        return float(self.num(name))

    def intervention_costs(self, exact: bool = True) -> dict:
        get = self.num if exact else self.fl
        return {"X1": get("k1"), "X2": get("k2")}

    def decay(self, which: str) -> DecayFactor:
        return decay_factor(getattr(self, f"lambda_{which}"))

    @property
    def budgets(self) -> list:
        return [to_fraction(b) for b in self.experiment_budgets]

    @staticmethod
    def budget_label(budget) -> str:
        """'010' for 0.10, '020' for 0.20 (used in column names)."""
        return f"{int(round(float(to_fraction(budget)) * 100)):03d}"

    # ------------------------------------------------------------- (de)serialise
    @classmethod
    def from_overrides(cls, overrides: dict | None = None) -> "Calibration":
        cal = cls()
        for key, value in (overrides or {}).items():
            if key not in {f.name for f in fields(cls)}:
                raise KeyError(f"unknown calibration parameter {key!r}")
            setattr(cal, key, copy.deepcopy(value))
        if isinstance(cal.experiment_budgets, list):
            cal.experiment_budgets = tuple(cal.experiment_budgets)
        return cal

    @classmethod
    def from_json(cls, path) -> "Calibration":
        with open(path, encoding="utf-8") as fh:
            return cls.from_overrides(json.load(fh))

    def to_json_dict(self) -> dict:
        raw = {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}
        raw["experiment_budgets"] = list(self.experiment_budgets)
        numeric = ["rho", "tau_over_rho", "R", "K", "k1", "k2", "omega_p", "kappa_o",
                   "kappa_I", "cost_unit", "d", "alpha_bar", "beta_bar", "min_weight",
                   "background_prior", "considered_mass"]
        values = {name: {"exact": str(self.num(name)), "float": self.fl(name)}
                  for name in numeric}
        for which in ("alpha", "beta"):
            dec = self.decay(which)
            values[f"lambda_{which}"] = {
                "spec": dec.spec, "float": dec.rate,
                "exp_minus_lambda_exact": str(dec.factor_exact) if dec.is_exact else None,
                "exp_minus_lambda_float": dec.factor,
                "exactly_rational": dec.is_exact}
        values["experiment_budgets"] = [
            {"exact": str(b), "float": float(b)} for b in self.budgets]
        return {"parameters": raw, "values": values}
