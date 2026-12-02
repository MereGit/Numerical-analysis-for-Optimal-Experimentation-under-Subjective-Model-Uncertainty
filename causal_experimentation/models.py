"""Causal theories, observational distributions, model space and policy payoffs.

All numerical constructions are generic in the number type: called with
``fractions.Fraction`` parameters they are exact, called with ``float``
parameters they are ordinary floating-point computations.  The solver uses
the exact primitives rounded once to float; the float path is an independent
cross-check.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .calibration import Calibration

VARIABLES = ("X1", "X2", "XD")
VAR_INDEX = {v: k for k, v in enumerate(VARIABLES)}
TERMINAL = "XD"
# Observational outcome z = (x1, x2, xD); index = 4*x1 + 2*x2 + xD
ASSIGNMENTS = tuple(itertools.product((0, 1), repeat=len(VARIABLES)))
ASSIGNMENT_LABELS = tuple("".join(map(str, z)) for z in ASSIGNMENTS)


def s(i: int) -> int:
    return 2 * i - 1


# Observational parameterisations:  P -> (a, b(i), c(i, j))
#   a = P(X1=1), b(i) = P(X2=1 | X1=i), c(i,j) = P(XD=1 | X1=i, X2=j)
PARAMETERIZATIONS = {
    "h0": lambda P: (P.half, lambda i: P.half, lambda i, j: P.half),
    "h3": lambda P: (P.half, lambda i: (1 + P.rho * s(i)) / 2,
                     lambda i, j: (1 + P.rho * s(j)) / 2),
    "h4": lambda P: (P.half, lambda i: (1 + P.rho * s(i)) / 2,
                     lambda i, j: (1 + P.rho**2 * s(i)) / 2),
    "h5": lambda P: (P.half, lambda i: P.half,
                     lambda i, j: (1 + P.rho**2 * s(i) + P.rho * s(j)) / 2),
    "h2D": lambda P: (P.half, lambda i: P.half,
                      lambda i, j: (1 + P.rho**3 * s(j)) / 2),
    "h67": lambda P: (P.half, lambda i: (1 + P.tau * s(i)) / 2,
                      lambda i, j: (1 + P.gamma1 * s(i) + P.gamma2 * s(j)) / 2),
}


def parameter_namespace(rho, tau_over_rho):
    one = rho * 0 + 1
    tau = tau_over_rho * rho
    denominator = one - tau**2
    return SimpleNamespace(
        rho=rho, tau=tau, half=one / 2,
        gamma1=(rho**2 - tau * rho) / denominator,
        gamma2=(rho - tau * rho**2) / denominator)


def _bernoulli(p, x):
    return p if x == 1 else 1 - p


def construct_joint(name: str, P) -> list:
    """q_h(x1,x2,xD) = q(x1) q(x2|x1) q(xD|x1,x2) on ASSIGNMENTS order."""
    a, b, c = PARAMETERIZATIONS[name](P)
    q = [_bernoulli(a, x1) * _bernoulli(b(x1), x2) * _bernoulli(c(x1, x2), xd)
         for x1, x2, xd in ASSIGNMENTS]
    if not all(v > 0 for v in q):
        raise ValueError(f"{name}: observational distribution is not strictly positive")
    if abs(sum(q) - 1) > 1e-12:
        raise ValueError(f"{name}: observational distribution does not sum to one")
    return q


# --------------------------------------------------------------------------
# Causal theories (DAGs)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Theory:
    name: str
    vertices: tuple
    edges: tuple
    parents: dict
    ancestors: dict
    order: tuple            # topological ordering

    def is_ancestor(self, i: str, j: str) -> bool:
        """Directed path of positive length from i to j inside the theory."""
        return i in self.vertices and j in self.vertices and i in self.ancestors[j]


def build_theory(name: str, vertices, edges) -> Theory:
    vertices = tuple(v for v in VARIABLES if v in set(vertices))
    edges = tuple((u, v) for u, v in edges)
    for u, v in edges:
        if u not in vertices or v not in vertices or u == v:
            raise ValueError(f"{name}: invalid edge {(u, v)}")
    parents = {v: tuple(u for u in VARIABLES if (u, v) in edges) for v in vertices}
    order, remaining = [], list(vertices)
    while remaining:
        ready = [v for v in remaining if all(p in order for p in parents[v])]
        if not ready:
            raise ValueError(f"{name}: the graph contains a cycle")
        order.append(ready[0])
        remaining.remove(ready[0])
    ancestors = {}
    for v in vertices:
        found, stack = set(), list(parents[v])
        while stack:
            u = stack.pop()
            if u not in found:
                found.add(u)
                stack.extend(parents[u])
        ancestors[v] = tuple(u for u in VARIABLES if u in found)
    return Theory(name, vertices, edges, parents, ancestors, tuple(order))


# --------------------------------------------------------------------------
# Model space
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    model_id: int
    theory: str
    h: str

    @property
    def label(self) -> str:
        return f"({self.theory},{self.h})"

    @property
    def column(self) -> str:
        return f"{self.theory}_{self.h}"


class ModelSpace:
    """All admissible (T, h) pairs with permanent ids, ancestry matrix H, policies."""

    def __init__(self, cal: Calibration):
        self.theories = {name: build_theory(name, spec["vertices"], spec["edges"])
                         for name, spec in cal.theories.items()}
        self.models: list[Model] = []
        for tname in cal.theories:
            for h in cal.admissible[tname]:
                if h not in PARAMETERIZATIONS:
                    raise KeyError(f"unknown parameterization {h!r}")
                self.models.append(Model(len(self.models), tname, h))
        self.n_models = len(self.models)
        self.parameterizations = list(dict.fromkeys(m.h for m in self.models))
        index = {(m.theory, m.h): m.model_id for m in self.models}
        self.initial = [index[tuple(pair)] for pair in cal.initial_considered]
        self.initial_mask = np.zeros(self.n_models, dtype=bool)
        self.initial_mask[self.initial] = True

        self.relationships = [tuple(r) for r in cal.relationships]
        self.relationship_names = [i[1:] + j[1:] for i, j in self.relationships]
        self.H = np.array([[int(self.theories[m.theory].is_ancestor(i, j))
                            for i, j in self.relationships] for m in self.models],
                          dtype=np.int64)

        # Theory membership: theory-level events are unions over a theory's models
        self.theory_names = list(self.theories)
        self.model_theory = np.array([self.theory_names.index(m.theory) for m in self.models])
        self.theory_member = np.zeros((self.n_models, len(self.theory_names)))
        self.theory_member[np.arange(self.n_models), self.model_theory] = 1.0
        self.initial_theories = sorted({self.models[t].theory for t in self.initial},
                                       key=self.theory_names.index)
        self.excluded_theories = [t for t in self.theory_names if t not in self.initial_theories]

        self.policies = [(name, dict(spec)) for name, spec in cal.policies.items()]
        for name, spec in self.policies:
            for var in spec:
                if var not in VARIABLES or var == TERMINAL:
                    raise ValueError(f"policy {name} intervenes on invalid variable {var}")
        self.n_strategies = 1 + len(self.policies)
        self.strategy_labels = ["Do not invest"] + [
            "Invest, no intervention" if not spec else
            "Invest, intervene on " + " and ".join(spec) for _, spec in self.policies]


# --------------------------------------------------------------------------
# Numerical primitives: CPTs, factorisation check, policy success, payoffs
# --------------------------------------------------------------------------
def marginal(q, variables) -> dict:
    zero = q[0] * 0
    out = {}
    for z, x in enumerate(ASSIGNMENTS):
        key = tuple(x[VAR_INDEX[v]] for v in variables)
        out[key] = out.get(key, zero) + q[z]
    return out


def conditional_tables(q, theory: Theory) -> dict:
    """cpt[v][parent values] = q_theta(v = 1 | Parents_T(v)) from marginals of q_h."""
    cpts = {}
    for v in theory.vertices:
        pa = theory.parents[v]
        joint = marginal(q, (v,) + pa)
        pa_marginal = marginal(q, pa)
        cpts[v] = {vals: joint[(1,) + vals] / pa_marginal[vals]
                   for vals in itertools.product((0, 1), repeat=len(pa))}
    return cpts


def factorization_error(q, theory: Theory, cpts) -> object:
    """max |prod_v q(v | pa(v)) - q_h marginal on the theory's vertices|."""
    target = marginal(q, theory.vertices)
    worst = q[0] * 0
    for vals in itertools.product((0, 1), repeat=len(theory.vertices)):
        x = dict(zip(theory.vertices, vals))
        prob = q[0] * 0 + 1
        for v in theory.vertices:
            p1 = cpts[v][tuple(x[u] for u in theory.parents[v])]
            prob *= p1 if x[v] == 1 else 1 - p1
        worst = max(worst, abs(prob - target[vals]))
    return worst


def success_probability(theory: Theory, cpts, policy: dict):
    """P(XD = 1 | do(policy)) by the truncated causal factorisation over T."""
    total = 0
    for vals in itertools.product((0, 1), repeat=len(theory.vertices)):
        x = dict(zip(theory.vertices, vals))
        if x[TERMINAL] != 1:
            continue
        prob = 1
        for v in theory.order:
            fixed = policy.get(v)
            if fixed is not None:                      # intervened variable
                prob *= 1 if x[v] == fixed else 0
            else:
                p1 = cpts[v][tuple(x[u] for u in theory.parents[v])]
                prob *= p1 if x[v] == 1 else 1 - p1
        total += prob
    return total


@dataclass
class Primitives:
    exact: bool
    joints: dict            # h -> 8 probabilities
    q: list                 # n_models x 8  (r_theta = q_h)
    cpts: list              # per model: {variable: {parent values: P(v=1|pa)}}
    factorization_errors: list
    PI: list                # n_models x n_policies success probabilities
    policy_costs: list
    U: list                 # n_models x n_strategies payoffs (excluding experiment cost)

    def array(self, name: str) -> np.ndarray:
        return np.array([[float(x) for x in row] for row in getattr(self, name)])


def build_primitives(cal: Calibration, space: ModelSpace, exact: bool = True) -> Primitives:
    num = cal.num if exact else cal.fl
    P = parameter_namespace(num("rho"), num("tau_over_rho"))
    joints = {h: construct_joint(h, P) for h in space.parameterizations}
    R, K = num("R"), num("K")
    unit_costs = cal.intervention_costs(exact)
    policy_costs = [sum((unit_costs[v] for v in spec), R * 0) for _, spec in space.policies]
    q, cpts, errors, PI, U = [], [], [], [], []
    for m in space.models:
        theory = space.theories[m.theory]
        qh = joints[m.h]
        tables = conditional_tables(qh, theory)
        pis = [success_probability(theory, tables, spec) for _, spec in space.policies]
        q.append(list(qh))
        cpts.append(tables)
        errors.append(factorization_error(qh, theory, tables))
        PI.append(pis)
        U.append([R * 0] + [R * pi - K - c for pi, c in zip(pis, policy_costs)])
    return Primitives(exact, joints, q, cpts, errors, PI, policy_costs, U)
