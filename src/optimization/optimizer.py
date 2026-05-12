"""
Optimizer — Configuration and reference protocol utilities.

Retains OptimizationConfig for backward compatibility with main_optimize.py
and evaluate_reference_protocols for comparing against clinical schedules.

Method-specific optimization logic has been moved to optimization.methods.*.
"""
from __future__ import annotations

import sys
import os
import numpy as np
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optimization.encoding import protocol_to_gaps


@dataclass
class OptimizationConfig:
    """All parameters for one optimization run."""

    # Problem definition
    N: int = 30
    T: float = 730.0
    E_0: float = 1.0
    min_gap: float = 1.0
    min_reversal: float = 7.0

    # ODE solver tolerances
    rtol: float = 1e-4
    atol: float = 1e-6

    # DE parameters (kept for backward compat with single-method flow)
    strategy: str = "best1bin"
    popsize: int = 5
    maxiter: int = 50
    tol: float = 1e-3
    mutation: tuple = (0.5, 1.0)
    recombination: float = 0.7
    seed: int = 42

    # Parallelization
    de_workers: int = 1
    patient_workers: int = 8

    # Cohort
    cohort_csv: str = "results/cohort/cohort.csv"
    n_proxy: int = 25

    # Logging
    log_every: int = 5
    output_dir: str = "results/optimization"


def evaluate_reference_protocols(
    objective,
    N: int = 30,
    T: float = 730.0,
) -> dict[str, float]:
    """
    Evaluate J for reference protocols for comparison table.
    Uses the same objective (same patients, tolerances) for fair comparison.
    """
    from main import build_c28_protocol, build_id_protocol

    refs: dict[str, list[tuple[float, float]]] = {}

    # C28 standard (6 cycles = 30 doses)
    refs["C28_6cyc"] = build_c28_protocol(n_cycles=6)

    # ID protocols with N doses each, filtered to horizon
    for interval in [7, 14, 21, 28]:
        idp = build_id_protocol(n_doses=N, interval_days=interval)
        idp = [(t, e) for t, e in idp if t <= T]
        refs[f"ID{interval}"] = idp

    results = {}
    print("\n  Reference protocol evaluation:")
    for name, protocol in refs.items():
        gaps = protocol_to_gaps(protocol)
        J = objective(gaps)
        results[name] = J
        print(f"    {name:<12s}: J = {J:.6f} ({len(protocol)} doses)")

    return results
