"""Experimentation under subjective causal model uncertainty.

Exact numerical comparative statics of the optimal experimental allocation
over the simplex of prior weights on the initially considered causal models.

Modules
-------
calibration  Calibration parameters (exact decimal / rational strings).
models       Causal theories, observational distributions, model space,
             truncated-factorisation policy payoffs.
experiments  Feasible allocations, multinomial / interventional likelihoods,
             stacked likelihood matrices.
priors       Prior simplex grid and uniform benchmark.
exact        Exact rational evaluation of single signal realisations.
solver       Vectorised evaluation of every allocation for batches of priors,
             constrained optimisation for every budget.
validation   Collection of validation checks and the validation report.
export       CSV tables.
ternary      Reusable ternary (barycentric) heat-map utilities.
figures      The publication figures.
"""
