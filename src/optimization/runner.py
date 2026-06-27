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

    def run_all(
        self,
        output_dir: str | None = None,
    ) -> dict[str, list[OptimizationResult]]:
        """Execute all method x run combinations and return grouped results.

        If *output_dir* is given, each method's results are saved immediately
        after that method finishes — so a later crash cannot lose already-
        completed work.
        """
        from pathlib import Path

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

                # Fresh objective with reset counters; use as context manager
                # so the worker pool is created once and kept alive for the
                # entire run (critical speedup for SA with ~18k evaluations).
                fresh_obj = self._clone_objective()

                print(f"\n  Run {run_idx + 1}/{self.n_runs} (seed={run_seed})")
                with fresh_obj:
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

                # Checkpoint: save immediately so a later crash doesn't
                # lose this run's results.
                if output_dir is not None:
                    method_dir = Path(output_dir) / method_name.lower()
                    method_dir.mkdir(parents=True, exist_ok=True)
                    result.save(method_dir / f"run_{run_idx:02d}.json")

            results[method_name] = runs

            # Save method-level best after all runs of this method finish.
            if output_dir is not None:
                best_run = min(runs, key=lambda r: r.J_optimal)
                method_dir = Path(output_dir) / method_name.lower()
                best_run.save(method_dir / "best_result.json")
                print(f"  [checkpoint] {method_name.upper()} guardado en {method_dir}")

        return results

    def _clone_objective(self) -> CohortObjective:
        """
        Create a fresh CohortObjective with reset counters.

        Preserves n_patient_workers from the parent objective so that
        persistent-pool parallelism is available when the clone is used
        as a context manager.
        """
        return CohortObjective(
            patients=self.objective.patients,
            t_end=self.objective.t_end,
            E_0=self.objective.E_0,
            rtol=self.objective.rtol,
            atol=self.objective.atol,
            n_patient_workers=self.objective.n_patient_workers,
        )
