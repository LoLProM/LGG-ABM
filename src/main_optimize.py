"""
LGG-ABM — TMZ Dosing Optimization Entry Point
================================================
Optimizes TMZ dose schedule via metaheuristic methods.

Usage:
    # Single method (backward compatible)
    python src/main_optimize.py --tier quick

    # All methods, 1 run each
    python src/main_optimize.py --tier quick --methods all

    # Statistical comparison: 4 methods x 10 runs
    python src/main_optimize.py --tier quick --methods de,pso,sa,aco --n_runs 10

    # Two methods only
    python src/main_optimize.py --tier standard --methods de,pso --n_runs 5

    # Evaluate references only
    python src/main_optimize.py --eval_only
"""
from __future__ import annotations

import argparse
import sys
import os
import time

# Ensure src/ is on the import path
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from optimization.optimizer import (
    OptimizationConfig,
    evaluate_reference_protocols,
)
from optimization.objective import (
    CohortObjective,
    load_cohort_from_csv,
    select_proxy_cohort,
)
from optimization.encoding import get_bounds
from optimization.registry import available_methods
from optimization.runner import MultiMethodRunner
from optimization.analysis import (
    generate_optimization_report,
    generate_multimethod_report,
)


# ── Tier presets ────────────────────────────────────────────────────────────

TIERS = {
    "quick": {
        "N": 15, "n_proxy": 10, "popsize": 3, "maxiter": 20,
        "patient_workers": 4,
        # Per-method iteration budgets scaled for ~5-15 min per run
        "method_configs": {
            "de":  {"strategy": "best1bin", "popsize": 3, "maxiter": 20,
                    "tol": 1e-3, "mutation": (0.5, 1.0), "recombination": 0.7},
            "sa":  {"maxiter": 100, "initial_temp": 5230.0, "restart_temp_ratio": 2e-5,
                    "visit": 2.62, "accept": -5.0, "no_local_search": True},
            "pso": {"pop_size": 15, "max_iter": 30, "w": 0.9,
                    "c1": 2.0, "c2": 2.0, "adaptive": True},
            "aco": {"archive_size": 15, "n_ants": 5, "q": 0.1,
                    "xi": 0.85, "max_iter": 30},
        },
    },
    "standard": {
        "N": 30, "n_proxy": 25, "popsize": 5, "maxiter": 50,
        "patient_workers": 8,
        # Per-method iteration budgets for thorough exploration
        "method_configs": {
            "de":  {"strategy": "best1bin", "popsize": 5, "maxiter": 50,
                    "tol": 1e-3, "mutation": (0.5, 1.0), "recombination": 0.7},
            "sa":  {"maxiter": 300, "initial_temp": 5230.0, "restart_temp_ratio": 2e-5,
                    "visit": 2.62, "accept": -5.0, "no_local_search": True},
            "pso": {"pop_size": 30, "max_iter": 100, "w": 0.9,
                    "c1": 2.0, "c2": 2.0, "adaptive": True},
            "aco": {"archive_size": 30, "n_ants": 8, "q": 0.1,
                    "xi": 0.85, "max_iter": 100},
        },
    },
    "full": {
        "N": 60, "n_proxy": 50, "popsize": 8, "maxiter": 100,
        "patient_workers": 8,
        # Per-method iteration budgets for publication-quality results
        "method_configs": {
            "de":  {"strategy": "best1bin", "popsize": 8, "maxiter": 100,
                    "tol": 1e-4, "mutation": (0.5, 1.0), "recombination": 0.7},
            "sa":  {"maxiter": 500, "initial_temp": 5230.0, "restart_temp_ratio": 2e-5,
                    "visit": 2.62, "accept": -5.0, "no_local_search": True},
            "pso": {"pop_size": 40, "max_iter": 200, "w": 0.9,
                    "c1": 2.0, "c2": 2.0, "adaptive": True},
            "aco": {"archive_size": 50, "n_ants": 10, "q": 0.1,
                    "xi": 0.85, "max_iter": 200},
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LGG-ABM: TMZ dose schedule optimization"
    )
    parser.add_argument(
        "--tier", choices=["quick", "standard", "full"],
        help="Use preset configuration tier",
    )
    parser.add_argument("--N", type=int, default=30,
                        help="Number of doses (decision variables)")
    parser.add_argument("--T", type=float, default=730.0,
                        help="Time horizon [days]")
    parser.add_argument("--n_proxy", type=int, default=25,
                        help="Proxy cohort size for optimization")
    parser.add_argument("--popsize", type=int, default=5,
                        help="DE population size multiplier")
    parser.add_argument("--maxiter", type=int, default=50,
                        help="Maximum DE generations")
    parser.add_argument("--patient_workers", type=int, default=8,
                        help="Parallel workers for patient evaluation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--cohort_csv", type=str,
                        default="results/cohort/cohort.csv",
                        help="Path to cohort CSV")
    parser.add_argument("--output", type=str,
                        default="results/optimization",
                        help="Output directory")
    parser.add_argument("--eval_only", action="store_true",
                        help="Only evaluate reference protocols (no optimization)")
    parser.add_argument("--no_validate", action="store_true",
                        help="Skip full-cohort validation at the end")

    # Multi-method arguments
    parser.add_argument(
        "--methods", type=str, default=None,
        help="Comma-separated list of methods (de,pso,sa,aco) or 'all'. "
             "If omitted, runs single-method DE flow.",
    )
    parser.add_argument(
        "--n_runs", type=int, default=1,
        help="Number of independent runs per method (for statistical comparison)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Apply tier preset if given (overrides individual args)
    # method_configs is extracted separately and not set on args
    tier_method_configs = {}
    if args.tier:
        tier = TIERS[args.tier]
        # Detect which args were explicitly provided on the command line
        # so tier defaults don't override explicit user values
        explicit_args = {
            arg.lstrip("-").replace("-", "_")
            for arg in sys.argv[1:]
            if arg.startswith("--")
        }
        for k, v in tier.items():
            if k == "method_configs":
                tier_method_configs = v
            elif k not in explicit_args:
                setattr(args, k, v)

    # Determine which methods to run
    if args.methods:
        if args.methods.lower() == "all":
            method_names = available_methods()
        else:
            method_names = [m.strip().lower() for m in args.methods.split(",")]
    else:
        method_names = None  # Single-method DE backward-compatible flow

    multi_method = method_names is not None

    print("=" * 64)
    print("  LGG-ABM — Optimizacion de esquema de dosificacion TMZ")
    print("=" * 64)
    print(f"  N (dosis)        : {args.N}")
    print(f"  T (horizonte)    : {args.T} dias")
    print(f"  Proxy cohort     : {args.n_proxy} pacientes")
    if multi_method:
        print(f"  Metodos          : {', '.join(m.upper() for m in method_names)}")
        print(f"  Runs por metodo  : {args.n_runs}")
        if tier_method_configs:
            for m in method_names:
                cfg = tier_method_configs.get(m, {})
                budget_key = "maxiter" if "maxiter" in cfg else "max_iter"
                budget = cfg.get(budget_key, "?")
                print(f"    {m.upper():<5s}: iters={budget}", end="")
                if "pop_size" in cfg:
                    print(f", pop={cfg['pop_size']}", end="")
                if "popsize" in cfg:
                    print(f", pop={cfg['popsize']}×N", end="")
                if "n_ants" in cfg:
                    print(f", ants={cfg['n_ants']}", end="")
                print()
    else:
        print(f"  Metodo           : DE (Evolucion Diferencial)")
        print(f"  DE pop x maxiter : {args.popsize}x{args.N} x {args.maxiter}")
    print(f"  Patient workers  : {args.patient_workers}")
    print(f"  Cohort CSV       : {args.cohort_csv}")
    print(f"  Output           : {args.output}")
    print("=" * 64)

    # ── Build config ────────────────────────────────────────────────────
    config = OptimizationConfig(
        N=args.N,
        T=args.T,
        n_proxy=args.n_proxy,
        popsize=args.popsize,
        maxiter=args.maxiter,
        patient_workers=args.patient_workers,
        seed=args.seed,
        cohort_csv=args.cohort_csv,
        output_dir=args.output,
    )

    # ── Load proxy cohort ───────────────────────────────────────────────
    print(f"\n[1] Cargando cohorte proxy ({config.n_proxy} pacientes)...")
    t0 = time.time()
    patients = select_proxy_cohort(
        config.cohort_csv, n_proxy=config.n_proxy, seed=config.seed
    )
    print(f"    {len(patients)} pacientes cargados en {time.time() - t0:.1f}s")

    # ── Build objective ─────────────────────────────────────────────────
    objective = CohortObjective(
        patients=patients,
        t_end=config.T,
        E_0=config.E_0,
        rtol=config.rtol,
        atol=config.atol,
        n_patient_workers=config.patient_workers,
    )

    # ── Evaluate reference protocols ────────────────────────────────────
    print("\n[2] Evaluando protocolos de referencia...")
    ref_results = evaluate_reference_protocols(objective, N=config.N, T=config.T)

    if args.eval_only:
        print("\n  --eval_only: Terminado.")
        return

    if multi_method:
        # ── Multi-method flow ──────────────────────────────────────────
        print(f"\n[3] Ejecutando optimizacion multi-metodo...")
        bounds = get_bounds(config.N, config.T, config.min_gap)
        problem_params = {
            "N": config.N,
            "T": config.T,
            "E_0": config.E_0,
            "min_gap": config.min_gap,
            "min_reversal": config.min_reversal,
        }

        runner = MultiMethodRunner(
            method_names=method_names,
            n_runs=args.n_runs,
            objective=objective,
            bounds=bounds,
            problem_params=problem_params,
            method_configs=tier_method_configs if tier_method_configs else None,
            base_seed=config.seed,
        )
        all_results = runner.run_all(output_dir=config.output_dir)

        # ── Generate multi-method report ───────────────────────────────
        print("\n[4] Generando reporte multi-metodo...")
        generate_multimethod_report(all_results, ref_results, config.output_dir)

        # ── Full-cohort validation (best method, best run) ─────────────
        if not args.no_validate:
            # Find overall best result
            best_method = None
            best_result = None
            for method_name, runs in all_results.items():
                for r in runs:
                    if best_result is None or r.J_optimal < best_result.J_optimal:
                        best_result = r
                        best_method = method_name

            print(f"\n[5] Validando mejor resultado ({best_method.upper()}) en cohorte completa...")
            full_patients = load_cohort_from_csv(config.cohort_csv)
            full_obj = CohortObjective(
                patients=full_patients,
                t_end=config.T,
                rtol=1e-8,
                atol=1e-10,
                n_patient_workers=config.patient_workers,
            )
            J_full = full_obj(np.array(best_result.optimal_x))
            print(f"    J_full(u*) = {J_full:.6f}  (proxy: {best_result.J_optimal:.6f})")
            print(f"    Discrepancia: {abs(J_full - best_result.J_optimal) / max(best_result.J_optimal, 1e-12) * 100:.2f}%")

    else:
        # ── Single-method DE flow (backward compatible) ────────────────
        print("\n[3] Ejecutando optimizacion por Evolucion Diferencial...")

        from optimization.registry import get_optimizer
        bounds = get_bounds(config.N, config.T, config.min_gap)
        problem_params = {
            "N": config.N,
            "T": config.T,
            "E_0": config.E_0,
            "min_gap": config.min_gap,
            "min_reversal": config.min_reversal,
        }

        de_cls = get_optimizer("de")
        de_optimizer = de_cls(
            strategy=config.strategy,
            popsize=config.popsize,
            maxiter=config.maxiter,
            tol=config.tol,
            mutation=config.mutation,
            recombination=config.recombination,
        )
        opt_result = de_optimizer.optimize(
            objective=objective,
            bounds=bounds,
            problem_params=problem_params,
            seed=config.seed,
        )

        print(f"\n  J* = {opt_result.J_optimal:.6f}")
        print(f"  Evals: {opt_result.n_function_evals}")
        print(f"  Time: {opt_result.wall_time_seconds:.1f}s")

        # ── Generate report ───────────────────────────────────────────
        print("\n[4] Generando reporte...")
        generate_optimization_report(opt_result, ref_results, config.output_dir)

        # ── Full-cohort validation ────────────────────────────────────
        if not args.no_validate:
            print("\n[5] Validando en cohorte completa (100 pacientes, tol estricta)...")
            full_patients = load_cohort_from_csv(config.cohort_csv)
            full_obj = CohortObjective(
                patients=full_patients,
                t_end=config.T,
                rtol=1e-8,
                atol=1e-10,
                n_patient_workers=config.patient_workers,
            )
            J_full = full_obj(np.array(opt_result.optimal_x))
            print(f"    J_full(u*) = {J_full:.6f}  (proxy: {opt_result.J_optimal:.6f})")
            print(f"    Discrepancia: {abs(J_full - opt_result.J_optimal) / max(opt_result.J_optimal, 1e-12) * 100:.2f}%")

    print(f"\nResultados guardados en: {config.output_dir}/")
    print("Listo.")


if __name__ == "__main__":
    main()
