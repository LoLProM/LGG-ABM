"""
PSOOptimizer — Particle Swarm Optimization via pymoo.

Uses pymoo's PSO implementation (Coello et al. 2002 variant) which provides:
  - Inertia weight + cognitive + social components
  - Bounds clamping per dimension
  - Velocity clamping (v_max = 0.2 * range)

Constraints (horizon, reversal) are handled via quadratic penalty because
pymoo PSO is a single-objective unconstrained solver — penalties are applied
inside the Problem._evaluate() method.

Reference:
  pymoo: Multi-Objective Optimization in Python
  Blank & Deb, IEEE Access 2020. https://doi.org/10.1109/ACCESS.2020.2990567
"""
from __future__ import annotations

import time
import numpy as np

from optimization.base import BaseOptimizer
from optimization.result import OptimizationResult
from optimization.registry import register
from optimization.encoding import decode_gaps_to_protocol


def _make_pymoo_problem(objective, bounds, T: float, min_reversal: float,
                         penalty_coeff: float = 1e4):
    """Build a pymoo Problem wrapping CohortObjective with penalty constraints."""
    from pymoo.core.problem import Problem

    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    n_var = len(bounds)

    class _TMZProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=n_var,
                n_obj=1,
                n_ieq_constr=0,
                xl=lb,
                xu=ub,
            )
            self._objective = objective
            self._T = T
            self._min_reversal = min_reversal
            self._penalty = penalty_coeff

        def _evaluate(self, X, out, *args, **kwargs):
            """Evaluate a batch of candidate solutions."""
            F = np.empty((len(X), 1))
            for i, x in enumerate(X):
                J = float(self._objective(x))
                # Quadratic penalty: horizon constraint
                h_viol = max(0.0, float(np.sum(x)) - self._T)
                pen = self._penalty * h_viol ** 2
                # Quadratic penalty: reversal constraint
                if len(x) > 1:
                    rev_short = max(0.0, self._min_reversal - float(np.max(x[1:])))
                    pen += self._penalty * rev_short ** 2
                F[i, 0] = J + pen
            out["F"] = F

    return _TMZProblem()


@register("pso")
class PSOOptimizer(BaseOptimizer):
    name = "PSO"
    description = "Particle Swarm Optimization (pymoo)"

    def __init__(
        self,
        pop_size: int = 40,
        max_iter: int = 200,
        w: float = 0.9,
        c1: float = 2.0,
        c2: float = 2.0,
        adaptive: bool = True,
    ):
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.adaptive = adaptive

    @classmethod
    def default_params(cls) -> dict:
        return {
            "pop_size": 40,
            "max_iter": 200,
            "w": 0.9,
            "c1": 2.0,
            "c2": 2.0,
            "adaptive": True,
        }

    def optimize(self, objective, bounds, problem_params, seed):
        from pymoo.algorithms.soo.nonconvex.pso import PSO
        from pymoo.optimize import minimize
        from pymoo.termination import get_termination

        t0 = time.time()
        N = problem_params["N"]
        T = problem_params["T"]
        E_0 = problem_params["E_0"]
        min_reversal = problem_params["min_reversal"]

        problem = _make_pymoo_problem(objective, bounds, T, min_reversal)

        algorithm = PSO(
            pop_size=self.pop_size,
            w=self.w,
            c1=self.c1,
            c2=self.c2,
            adaptive=self.adaptive,
        )

        termination = get_termination("n_gen", self.max_iter)

        res = minimize(
            problem,
            algorithm,
            termination,
            seed=seed,
            save_history=True,
            verbose=False,
        )

        wall_time = time.time() - t0

        # Extract convergence history (best F per generation)
        convergence = []
        for entry in res.history:
            # entry.opt[0].F is the best objective of that generation
            if entry.opt is not None and len(entry.opt) > 0:
                convergence.append(float(entry.opt[0].F[0]))
        # Clip penalized values out of convergence display
        if convergence:
            convergence = [
                v if v < 1e3 else convergence[i - 1] if i > 0 else v
                for i, v in enumerate(convergence)
            ]

        best_x = res.X
        if best_x is None:
            # Fallback: extract best from final population
            best_idx = np.argmin(res.pop.get("F").flatten())
            best_x = res.pop.get("X")[best_idx]

        J_best = float(objective(best_x))  # Re-evaluate without penalty for clean J

        return OptimizationResult(
            method_name="PSO",
            optimal_x=best_x.tolist(),
            optimal_protocol=decode_gaps_to_protocol(best_x, E_0),
            J_optimal=J_best,
            n_function_evals=res.algorithm.evaluator.n_eval,
            wall_time_seconds=wall_time,
            convergence_history=convergence,
            success=True,
            message=f"PSO completed {self.max_iter} generations (pymoo {self.pop_size} particles)",
            seed=seed,
            N=N, T=T, E_0=E_0,
            extra={
                "pop_size": self.pop_size,
                "w": self.w, "c1": self.c1, "c2": self.c2,
                "adaptive": self.adaptive,
            },
        )
