"""
Optimization Module — LGG-ABM
===============================
TMZ dosing schedule optimization via multiple metaheuristics
(DE, PSO, SA, ACO) with statistical comparison.

Usage:
    # Single-method (backward compatible)
    from optimization.optimizer import OptimizationConfig, evaluate_reference_protocols
    from optimization.objective import CohortObjective, load_cohort_from_csv

    # Multi-method
    from optimization.registry import get_optimizer, available_methods
    from optimization.runner import MultiMethodRunner
    from optimization.comparison import StatisticalComparison
"""

from .encoding import decode_gaps_to_protocol, protocol_to_gaps
from .objective import CohortObjective, load_cohort_from_csv
from .optimizer import OptimizationConfig, evaluate_reference_protocols
from .result import OptimizationResult
from .base import BaseOptimizer
from .registry import get_optimizer, available_methods, register
from .runner import MultiMethodRunner
from .comparison import StatisticalComparison

# Trigger method registration via @register decorators
import optimization.methods  # noqa: F401

__all__ = [
    # Encoding
    "decode_gaps_to_protocol",
    "protocol_to_gaps",
    # Objective
    "CohortObjective",
    "load_cohort_from_csv",
    # Config & references
    "OptimizationConfig",
    "evaluate_reference_protocols",
    # Result
    "OptimizationResult",
    # Strategy pattern
    "BaseOptimizer",
    "get_optimizer",
    "available_methods",
    "register",
    # Runner
    "MultiMethodRunner",
    # Statistics
    "StatisticalComparison",
]
