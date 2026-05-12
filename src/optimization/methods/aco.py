"""
ACOROptimizer — Ant Colony Optimization for Continuous Domains (ACO-R).

Implemented from scratch following:
  Socha K, Dorigo M. Ant colony optimization for continuous domains.
  European Journal of Operational Research. 2008;185(3):1155-1173.

Uses PenalizedObjective for constraints and clamping for bounds.
"""
from __future__ import annotations

import time
import numpy as np

from optimization.base import BaseOptimizer
from optimization.result import OptimizationResult
from optimization.registry import register
from optimization.constraints import PenalizedObjective
from optimization.encoding import decode_gaps_to_protocol


@register("aco")
class ACOROptimizer(BaseOptimizer):
    name = "ACO"
    description = "Ant Colony Optimization for Continuous Domains (ACO-R)"

    def __init__(
        self,
        archive_size: int = 50,
        n_ants: int = 10,
        q: float = 0.1,
        xi: float = 0.85,
        max_iter: int = 200,
    ):
        self.archive_size = archive_size
        self.n_ants = n_ants
        self.q = q
        self.xi = xi
        self.max_iter = max_iter

    @classmethod
    def default_params(cls) -> dict:
        return {
            "archive_size": 50,
            "n_ants": 10,
            "q": 0.1,
            "xi": 0.85,
            "max_iter": 200,
        }

    def optimize(self, objective, bounds, problem_params, seed):
        t0 = time.time()
        rng = np.random.default_rng(seed)
        N = problem_params["N"]
        T = problem_params["T"]
        E_0 = problem_params["E_0"]
        min_reversal = problem_params["min_reversal"]

        pen_obj = PenalizedObjective(
            objective, T=T, min_reversal=min_reversal,
        )

        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])

        # Step 1: Initialize solution archive
        archive = rng.uniform(lb, ub, size=(self.archive_size, N))
        archive_fit = np.array([pen_obj(archive[i]) for i in range(self.archive_size)])
        n_evals = self.archive_size

        # Step 2: Sort archive by fitness (ascending = best first)
        order = np.argsort(archive_fit)
        archive = archive[order]
        archive_fit = archive_fit[order]

        # Precompute rank-based Gaussian selection weights
        k = self.archive_size
        weights = np.array([
            np.exp(-(l ** 2) / (2 * (self.q * k) ** 2))
            for l in range(k)
        ])
        weights /= weights.sum()

        convergence = [float(archive_fit[0])]

        # Main loop
        for iteration in range(self.max_iter):
            new_solutions = np.empty((self.n_ants, N))

            for ant in range(self.n_ants):
                # Step 3a: Select guiding solution by rank-weighted probability
                l = rng.choice(k, p=weights)

                # Step 3b: Sample each dimension from Gaussian kernel
                for j in range(N):
                    sigma_j = self.xi * np.sum(
                        np.abs(archive[:, j] - archive[l, j])
                    ) / max(k - 1, 1)
                    sigma_j = max(sigma_j, 1e-10)
                    new_solutions[ant, j] = rng.normal(archive[l, j], sigma_j)

                # Step 3c: Clamp to bounds
                new_solutions[ant] = np.clip(new_solutions[ant], lb, ub)

            # Step 4: Evaluate new solutions
            new_fit = np.array([pen_obj(new_solutions[i]) for i in range(self.n_ants)])
            n_evals += self.n_ants

            # Step 5-6: Merge, sort, truncate to archive_size
            all_solutions = np.vstack([archive, new_solutions])
            all_fit = np.concatenate([archive_fit, new_fit])
            order = np.argsort(all_fit)[:k]
            archive = all_solutions[order]
            archive_fit = all_fit[order]

            convergence.append(float(archive_fit[0]))

        wall_time = time.time() - t0

        return OptimizationResult(
            method_name="ACO",
            optimal_x=archive[0].tolist(),
            optimal_protocol=decode_gaps_to_protocol(archive[0], E_0),
            J_optimal=float(archive_fit[0]),
            n_function_evals=n_evals,
            wall_time_seconds=wall_time,
            convergence_history=convergence,
            success=True,
            message=f"ACO-R completed {self.max_iter} iterations",
            seed=seed,
            N=N, T=T, E_0=E_0,
            extra={
                "archive_size": self.archive_size,
                "n_ants": self.n_ants,
                "q": self.q,
                "xi": self.xi,
            },
        )
