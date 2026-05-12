"""
SAOptimizer — Simulated Annealing via scipy.optimize.dual_annealing.

dual_annealing does NOT support constraints, so PenalizedObjective is used.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import dual_annealing

from optimization.base import BaseOptimizer
from optimization.result import OptimizationResult
from optimization.registry import register
from optimization.constraints import PenalizedObjective
from optimization.encoding import decode_gaps_to_protocol


@register("sa")
class SAOptimizer(BaseOptimizer):
    name = "SA"
    description = "Simulated Annealing (scipy dual_annealing)"

    def __init__(
        self,
        maxiter: int = 1000,
        initial_temp: float = 5230.0,
        restart_temp_ratio: float = 2e-5,
        visit: float = 2.62,
        accept: float = -5.0,
        no_local_search: bool = True,
    ):
        self.maxiter = maxiter
        self.initial_temp = initial_temp
        self.restart_temp_ratio = restart_temp_ratio
        self.visit = visit
        self.accept = accept
        self.no_local_search = no_local_search

    @classmethod
    def default_params(cls) -> dict:
        return {
            "maxiter": 1000,
            "initial_temp": 5230.0,
            "restart_temp_ratio": 2e-5,
            "visit": 2.62,
            "accept": -5.0,
            "no_local_search": True,
        }

    def optimize(self, objective, bounds, problem_params, seed):
        N = problem_params["N"]
        T = problem_params["T"]
        E_0 = problem_params["E_0"]
        min_reversal = problem_params["min_reversal"]

        pen_obj = PenalizedObjective(
            objective, T=T, min_reversal=min_reversal,
        )

        convergence = []
        best_so_far = [float("inf")]

        def callback(x, f, context):
            if f < best_so_far[0]:
                best_so_far[0] = f
            convergence.append(best_so_far[0])

        t0 = time.time()
        result = dual_annealing(
            func=pen_obj,
            bounds=bounds,
            maxiter=self.maxiter,
            initial_temp=self.initial_temp,
            restart_temp_ratio=self.restart_temp_ratio,
            visit=self.visit,
            accept=self.accept,
            seed=seed,
            callback=callback,
            no_local_search=self.no_local_search,
        )
        wall_time = time.time() - t0

        # Decimate convergence if very long
        if len(convergence) > 500:
            step = len(convergence) // 500
            convergence = convergence[::step]

        return OptimizationResult(
            method_name="SA",
            optimal_x=result.x.tolist(),
            optimal_protocol=decode_gaps_to_protocol(result.x, E_0),
            J_optimal=float(result.fun),
            n_function_evals=result.nfev,
            wall_time_seconds=wall_time,
            convergence_history=convergence,
            success=result.success,
            message=result.message,
            seed=seed,
            N=N, T=T, E_0=E_0,
            extra={
                "initial_temp": self.initial_temp,
                "maxiter": self.maxiter,
                "no_local_search": self.no_local_search,
            },
        )
