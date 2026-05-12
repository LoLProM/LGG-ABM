"""
MultiMethodRunner — Orchestrates multiple optimization methods x multiple seeds.
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optimization.result import OptimizationResult
from optimization.registry import get_optimizer
from optimization.objective import CohortObjective


class MultiMethodRunner:
    """
    Run multiple optimization methods with multiple independent seeds.

    Each (method, seed) pair constitutes one independent run.
    Results are grouped by method for downstream statistical comparison.
    """

    def __init__(
        self,
        method_names: list[str],
        n_runs: int,
        objective: CohortObjective,
        bounds: list[tuple[float, float]],
        problem_params: dict,
        method_configs: dict[str, dict] | None = None,
        base_seed: int = 42,
    ):
        self.method_names = method_names
        self.n_runs = n_runs
        self.objective = objective
        self.bounds = bounds
        self.problem_params = problem_params
        self.method_configs = method_configs or {}
        self.base_seed = base_seed

    def run_all(self) -> dict[str, list[OptimizationResult]]:
        """Execute all method x run combinations and return grouped results."""
        results: dict[str, list[OptimizationResult]] = {}

        for method_name in self.method_names:
            cls = get_optimizer(method_name)
            config = self.method_configs.get(method_name, cls.default_params())
            optimizer = cls(**config)

            print(f"\n{'=' * 60}")
            print(f"  Metodo: {optimizer.name} — {optimizer.description}")
            print(f"  Runs: {self.n_runs}")
            print(f"{'=' * 60}")

            runs = []
            for run_idx in range(self.n_runs):
                run_seed = self.base_seed + run_idx * 1000 + abs(hash(method_name)) % 1000

                # Fresh objective to reset eval_count, best_J
                fresh_obj = self._clone_objective()

                print(f"\n  Run {run_idx + 1}/{self.n_runs} (seed={run_seed})")
                result = optimizer.optimize(
                    objective=fresh_obj,
                    bounds=self.bounds,
                    problem_params=self.problem_params,
                    seed=run_seed,
                )
                runs.append(result)
                print(
                    f"    J* = {result.J_optimal:.6f}, "
                    f"evals = {result.n_function_evals}, "
                    f"time = {result.wall_time_seconds:.1f}s"
                )

            results[method_name] = runs

        return results

    def _clone_objective(self) -> CohortObjective:
        """
        Create a fresh CohortObjective with reset counters.

        Uses n_patient_workers=1 because metaheuristic methods call the
        objective thousands of times sequentially — the overhead of spawning
        a new ProcessPoolExecutor per call far exceeds the benefit of
        patient-level parallelism for small cohorts.
        """
        return CohortObjective(
            patients=self.objective.patients,
            t_end=self.objective.t_end,
            E_0=self.objective.E_0,
            rtol=self.objective.rtol,
            atol=self.objective.atol,
            n_patient_workers=1,
        )
