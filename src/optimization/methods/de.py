"""
DEOptimizer — Differential Evolution via scipy.

Uses scipy's native constraint support (LinearConstraint, NonlinearConstraint).
Seeds initial population with known reference protocols.
"""
from __future__ import annotations

import sys
import os
import time
import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from optimization.base import BaseOptimizer
from optimization.result import OptimizationResult
from optimization.registry import register
from optimization.encoding import (
    get_bounds,
    build_constraints,
    decode_gaps_to_protocol,
    protocol_to_gaps,
)


def _build_seed_population(
    N: int, T: float = 730.0, min_pop: int = 5, rng_seed: int = 42,
) -> np.ndarray | None:
    """
    Build initial population seeded from reference protocols.

    If fewer than min_pop seeds are available, pads with random
    feasible individuals to meet scipy's minimum population requirement.
    """
    try:
        from main import build_c28_protocol, build_id_protocol
    except ImportError:
        return None

    seeds = []
    n_cycles = max(1, (N + 4) // 5)
    c28 = build_c28_protocol(n_cycles=n_cycles)
    if len(c28) >= N:
        seeds.append(protocol_to_gaps(c28[:N]))

    for interval in [7, 14, 21, 28]:
        idp = build_id_protocol(n_doses=N, interval_days=interval)
        idp_filt = [(t, e) for t, e in idp if t <= T]
        if len(idp_filt) >= N:
            seeds.append(protocol_to_gaps(idp_filt[:N]))

    if not seeds:
        return None

    # Pad to meet scipy's min population (S > 4)
    bounds = get_bounds(N, T)
    rng = np.random.default_rng(rng_seed)
    while len(seeds) < min_pop:
        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])
        x = rng.uniform(lb, ub)
        # Scale so sum(x) <= T to improve feasibility
        if np.sum(x) > T:
            x = x * (T / np.sum(x)) * 0.9
            x = np.clip(x, lb, ub)
        seeds.append(x)

    return np.array(seeds)


@register("de")
class DEOptimizer(BaseOptimizer):
    name = "DE"
    description = "Differential Evolution (scipy)"

    def __init__(
        self,
        strategy: str = "best1bin",
        popsize: int = 5,
        maxiter: int = 50,
        tol: float = 1e-3,
        mutation: tuple = (0.5, 1.0),
        recombination: float = 0.7,
    ):
        self.strategy = strategy
        self.popsize = popsize
        self.maxiter = maxiter
        self.tol = tol
        self.mutation = mutation
        self.recombination = recombination

    @classmethod
    def default_params(cls) -> dict:
        return {
            "strategy": "best1bin",
            "popsize": 5,
            "maxiter": 50,
            "tol": 1e-3,
            "mutation": (0.5, 1.0),
            "recombination": 0.7,
        }

    def optimize(self, objective, bounds, problem_params, seed):
        N = problem_params["N"]
        T = problem_params["T"]
        E_0 = problem_params["E_0"]
        min_reversal = problem_params["min_reversal"]

        constraints = build_constraints(N, T, min_reversal)
        seeds_pop = _build_seed_population(N, T)
        init = seeds_pop if seeds_pop is not None else "latinhypercube"

        convergence = []

        def callback(xk, convergence_val=None):
            if hasattr(objective, "best_J"):
                convergence.append(objective.best_J)

        t0 = time.time()
        result = differential_evolution(
            func=objective,
            bounds=bounds,
            constraints=constraints,
            strategy=self.strategy,
            maxiter=self.maxiter,
            popsize=self.popsize,
            tol=self.tol,
            mutation=self.mutation,
            recombination=self.recombination,
            seed=seed,
            callback=callback,
            disp=False,
            polish=False,
            init=init,
        )
        wall_time = time.time() - t0

        return OptimizationResult(
            method_name="DE",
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
            extra={"strategy": self.strategy, "popsize": self.popsize},
        )
