"""
Constraints — Penalty wrapper for unconstrained optimizers.

DE uses scipy's native constraint objects. PSO, SA, and ACO
use this PenalizedObjective wrapper instead.
"""
from __future__ import annotations

import numpy as np
from typing import Callable


class PenalizedObjective:
    """
    Wraps a callable objective with quadratic penalty terms for:
      1. Horizon violation: sum(x) > T
      2. Reversal violation: max(x[1:]) < min_reversal (C3)

    Mirrors CohortObjective's tracking attributes (eval_count, best_J).
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        T: float = 730.0,
        min_reversal: float = 7.0,
        penalty_coeff: float = 1e4,
    ):
        self.objective = objective
        self.T = T
        self.min_reversal = min_reversal
        self.penalty_coeff = penalty_coeff
        self.eval_count = 0
        self.best_J = float("inf")

    def __call__(self, x: np.ndarray) -> float:
        J = self.objective(x)
        penalty = 0.0

        # Horizon: sum(x) <= T
        horizon_violation = max(0.0, float(np.sum(x)) - self.T)
        penalty += self.penalty_coeff * horizon_violation ** 2

        # C3 reversal: max(x[1:]) >= min_reversal
        if len(x) > 1:
            reversal_shortfall = max(0.0, self.min_reversal - float(np.max(x[1:])))
            penalty += self.penalty_coeff * reversal_shortfall ** 2

        J_pen = J + penalty
        self.eval_count += 1
        if J_pen < self.best_J:
            self.best_J = J_pen
        return J_pen


def clamp_to_bounds(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Clip each dimension to its bounds."""
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    return np.clip(x, lb, ub)
