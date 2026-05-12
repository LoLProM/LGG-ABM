"""
OptimizationResult — Method-agnostic result of a single optimization run.
"""
from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from optimization.encoding import decode_gaps_to_protocol


@dataclass
class OptimizationResult:
    """Packaged result of a single optimization run."""

    method_name: str
    optimal_x: list[float]
    optimal_protocol: list[tuple[float, float]]
    J_optimal: float
    n_function_evals: int
    wall_time_seconds: float
    convergence_history: list[float]
    success: bool
    message: str
    seed: int

    N: int = 0
    T: float = 730.0
    E_0: float = 1.0

    extra: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        """Serialize result to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "method_name": self.method_name,
            "J_optimal": self.J_optimal,
            "optimal_x": self.optimal_x,
            "optimal_protocol": self.optimal_protocol,
            "n_function_evals": self.n_function_evals,
            "wall_time_seconds": self.wall_time_seconds,
            "convergence_history": self.convergence_history,
            "success": self.success,
            "message": self.message,
            "seed": self.seed,
            "N": self.N,
            "T": self.T,
            "E_0": self.E_0,
            "extra": self.extra,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load(path: str | Path) -> "OptimizationResult":
        """Load result from JSON."""
        with open(path) as f:
            data = json.load(f)
        protocol = [tuple(p) for p in data.get("optimal_protocol", [])]
        return OptimizationResult(
            method_name=data["method_name"],
            optimal_x=data["optimal_x"],
            optimal_protocol=protocol,
            J_optimal=data["J_optimal"],
            n_function_evals=data["n_function_evals"],
            wall_time_seconds=data["wall_time_seconds"],
            convergence_history=data["convergence_history"],
            success=data["success"],
            message=data["message"],
            seed=data["seed"],
            N=data.get("N", 0),
            T=data.get("T", 730.0),
            E_0=data.get("E_0", 1.0),
            extra=data.get("extra", {}),
        )
