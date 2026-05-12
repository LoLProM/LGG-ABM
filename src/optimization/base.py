"""
BaseOptimizer — Abstract base class for metaheuristic optimizers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from optimization.result import OptimizationResult


class BaseOptimizer(ABC):
    """
    Abstract base class for metaheuristic optimizers.

    Every optimizer receives:
      - objective:      callable f(x) -> float
      - bounds:         per-variable bounds [(lb, ub), ...]
      - problem_params: dict with N, T, min_reversal, min_gap, E_0
      - seed:           random seed for this run

    And returns an OptimizationResult.
    """

    name: str = "base"
    description: str = ""

    @abstractmethod
    def optimize(
        self,
        objective: Callable[[np.ndarray], float],
        bounds: list[tuple[float, float]],
        problem_params: dict,
        seed: int,
    ) -> OptimizationResult:
        ...

    @classmethod
    def default_params(cls) -> dict:
        """Return default hyperparameters for this method."""
        return {}
