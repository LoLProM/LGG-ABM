"""
Objective — Fitness function for TMZ dose schedule optimization.

J(u) = (1/N_p) * sum_j v_T^(j)(T; u)

Lean simulation: no print, no dense output, no trajectory storage.
Returns only the scalar v_T(T) per patient.
"""
from __future__ import annotations

import sys
import os
import numpy as np
import pandas as pd
from dataclasses import fields
from scipy.integrate import solve_ivp

# Ensure src/ is on path for model imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model.parameters import ModelParameters, InitialConditions
from model.ode_system import lgg_abm_ode
from optimization.encoding import decode_gaps_to_protocol


# ── Lean simulator (module-level for pickling) ──────────────────────────────

def simulate_final_tumor(
    params: ModelParameters,
    y0: list[float],
    t_end: float,
    protocol: list[tuple[float, float]],
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> float:
    """
    Lean ODE integration returning only v_T(T).

    Replicates the logic of run_simulation() from main.py but strips
    dense_output, print statements, and trajectory storage.  Uses
    relaxed tolerances by default for ~4x speedup with < 0.02%
    accuracy loss.

    Returns float('inf') if the solver fails (acts as penalty).
    """
    dose_times = sorted(protocol) if protocol else []
    dose_times = [(t, e0) for t, e0 in dose_times if 0.0 < t < t_end]
    breakpoints = sorted(set([t for t, _ in dose_times] + [t_end]))
    dose_lookup = {t: e0 for t, e0 in dose_times}

    y_current = np.array(y0, dtype=float)
    t_current = 0.0

    for t_next in breakpoints:
        if t_next <= t_current:
            continue

        sol = solve_ivp(
            fun=lambda t, y: lgg_abm_ode(t, y, params),
            t_span=(t_current, t_next),
            y0=y_current,
            method="BDF",
            rtol=rtol,
            atol=atol,
        )

        if not sol.success:
            return float("inf")

        y_current = sol.y[:, -1].copy()

        # Discrete drug jump (Delobel et al. 2023)
        if t_next in dose_lookup:
            y_current[7] = min(y_current[7] + dose_lookup[t_next], 1.0)

        # Enforce non-negativity
        y_current[:5] = np.maximum(y_current[:5], 0.0)
        y_current[5:7] = np.maximum(y_current[5:7], 0.0)
        t_current = t_next

    # v_T = v_S + v_D + v_PI + v_P + v_R
    return float(np.sum(y_current[:5]))


def _eval_single_patient(args):
    """Module-level worker for ProcessPoolExecutor (pickleable)."""
    params, y0, t_end, protocol, rtol, atol = args
    return simulate_final_tumor(params, y0, t_end, protocol, rtol, atol)


def simulate_trajectory_metrics(
    params: ModelParameters,
    y0: list[float],
    t_end: float,
    protocol: list[tuple[float, float]],
    rtol: float = 1e-6,
    atol: float = 1e-8,
    progression_threshold: float = 2.0,
) -> dict:
    """
    Lean ODE integration returning per-patient metrics that require full trajectory.

    Returns
    -------
    dict with keys:
        vT_final      : float  — v_T(T)
        ttp           : float  — time to progression (days), t_end if no progression
        min_immune    : float  — minimum I(t) during treatment
        final_immune  : float  — I(T)
    """
    dose_times = sorted(protocol) if protocol else []
    dose_times = [(t, e0) for t, e0 in dose_times if 0.0 < t < t_end]
    breakpoints = sorted(set([t for t, _ in dose_times] + [t_end]))
    dose_lookup = {t: e0 for t, e0 in dose_times}

    y_current = np.array(y0, dtype=float)
    t_current = 0.0

    # Accumulators for trajectory
    t_all = [0.0]
    vT_all = [float(np.sum(y_current[:5]))]
    I_all = [float(y_current[5])]

    ttp = t_end  # default: no progression

    for t_next in breakpoints:
        if t_next <= t_current:
            continue

        sol = solve_ivp(
            fun=lambda t, y: lgg_abm_ode(t, y, params),
            t_span=(t_current, t_next),
            y0=y_current,
            method="BDF",
            rtol=rtol,
            atol=atol,
            dense_output=True,
        )

        if not sol.success:
            return {"vT_final": float("inf"), "ttp": t_end,
                    "min_immune": float("nan"), "final_immune": float("nan")}

        # Sample trajectory at ~daily resolution
        n_pts = max(int(t_next - t_current), 5)
        t_seg = np.linspace(t_current, t_next, n_pts)
        y_seg = sol.sol(t_seg)
        vT_seg = np.sum(y_seg[:5], axis=0)
        I_seg = y_seg[5]

        # Check progression in this segment (v_T > threshold * v_T(0), v_T(0)=1)
        if ttp == t_end:
            prog_mask = vT_seg > progression_threshold
            if np.any(prog_mask):
                ttp = float(t_seg[np.argmax(prog_mask)])

        t_all.extend(t_seg.tolist())
        vT_all.extend(vT_seg.tolist())
        I_all.extend(I_seg.tolist())

        y_current = sol.y[:, -1].copy()
        if t_next in dose_lookup:
            y_current[7] = min(y_current[7] + dose_lookup[t_next], 1.0)
        y_current[:5] = np.maximum(y_current[:5], 0.0)
        y_current[5:7] = np.maximum(y_current[5:7], 0.0)
        t_current = t_next

    return {
        "vT_final":    float(np.sum(y_current[:5])),
        "ttp":         ttp,
        "min_immune":  float(np.min(I_all)),
        "final_immune": float(y_current[5]),
    }


def _eval_trajectory_metrics(args):
    """Module-level worker for ProcessPoolExecutor (pickleable)."""
    params, y0, t_end, protocol, rtol, atol = args
    return simulate_trajectory_metrics(params, y0, t_end, protocol, rtol, atol)


# ── Cohort loading ──────────────────────────────────────────────────────────

def load_cohort_from_csv(
    csv_path: str,
    max_patients: int | None = None,
) -> list[tuple[ModelParameters, list[float]]]:
    """
    Load patient parameters from the cohort CSV.

    Returns list of (ModelParameters, y0) tuples.
    """
    df = pd.read_csv(csv_path)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    if max_patients is not None:
        df = df.head(max_patients)

    ic = InitialConditions()
    y0 = ic.to_list()

    param_field_names = [f.name for f in fields(ModelParameters)]
    patients = []
    for _, row in df.iterrows():
        kwargs = {k: float(row[k]) for k in param_field_names if k in row.index}
        params = ModelParameters(**kwargs)
        patients.append((params, y0[:]))
    return patients


def select_proxy_cohort(
    csv_path: str,
    n_proxy: int = 25,
    seed: int = 42,
) -> list[tuple[ModelParameters, list[float]]]:
    """
    Select a stratified proxy cohort for optimization.

    Ensures representation of responders, stable, and non-responders
    based on the response_ratio column in the CSV.
    """
    df = pd.read_csv(csv_path)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    rng = np.random.default_rng(seed)

    # Stratified sampling by outcome
    responders = df[df["response_ratio"] < 0.5]
    stable = df[(df["response_ratio"] >= 0.5) & (df["response_ratio"] < 1.5)]
    non_resp = df[df["response_ratio"] >= 1.5]

    groups = [
        ("responder", responders),
        ("stable", stable),
        ("non_responder", non_resp),
    ]
    total = sum(len(g) for _, g in groups)

    selected = []
    for name, group_df in groups:
        if len(group_df) == 0:
            continue
        n_group = max(3, round(n_proxy * len(group_df) / total))
        n_group = min(n_group, len(group_df))
        sampled = group_df.sample(n=n_group, random_state=int(rng.integers(0, 2**31)))
        selected.append(sampled)

    df_proxy = pd.concat(selected)

    # Trim to exact n_proxy if oversampled
    if len(df_proxy) > n_proxy:
        df_proxy = df_proxy.sample(n=n_proxy, random_state=seed)

    ic = InitialConditions()
    y0 = ic.to_list()
    param_field_names = [f.name for f in fields(ModelParameters)]

    patients = []
    for _, row in df_proxy.iterrows():
        kwargs = {k: float(row[k]) for k in param_field_names if k in row.index}
        patients.append((ModelParameters(**kwargs), y0[:]))
    return patients


# ── Cohort objective ────────────────────────────────────────────────────────

class CohortObjective:
    """
    Callable objective for TMZ schedule optimization.

    J(u) = mean v_T(T) across patient cohort.

    For parallelism, use as a context manager so the worker pool is created
    once and reused across all evaluations (critical for SA which makes
    ~18,000 calls — creating a pool per call would cost more than the work):

        with CohortObjective(...) as obj:
            result = dual_annealing(obj, ...)
    """

    def __init__(
        self,
        patients: list[tuple[ModelParameters, list[float]]],
        t_end: float = 730.0,
        E_0: float = 1.0,
        rtol: float = 1e-4,
        atol: float = 1e-6,
        n_patient_workers: int = 1,
    ):
        self.patients = patients
        self.t_end = t_end
        self.E_0 = E_0
        self.rtol = rtol
        self.atol = atol
        self.n_patient_workers = n_patient_workers
        self.eval_count = 0
        self.best_J = float("inf")
        self.history: list[float] = []
        self._executor = None  # persistent pool; activated via __enter__

    # ── Context manager: keeps worker pool alive for the full run ──────────

    def __enter__(self):
        if self.n_patient_workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            self._executor = ProcessPoolExecutor(
                max_workers=self.n_patient_workers
            )
        return self

    def __exit__(self, *_):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        return False

    def __deepcopy__(self, memo):
        """Excluye _executor del deepcopy (pymoo lo hace en cada iteración PSO)."""
        import copy
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == '_executor':
                setattr(result, k, None)  # no copiar el pool
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

    def __call__(self, x: np.ndarray) -> float:
        """Evaluate J(u) for a gap-encoded dose schedule x."""
        protocol = decode_gaps_to_protocol(x, self.E_0)

        # Fast reject if last dose exceeds horizon
        if protocol[-1][0] > self.t_end:
            return 1e6

        args_list = [
            (p, y0, self.t_end, protocol, self.rtol, self.atol)
            for p, y0 in self.patients
        ]

        if self._executor is not None:
            # Persistent pool path (fast — no spawn overhead per call)
            vT_finals = list(
                self._executor.map(_eval_single_patient, args_list, chunksize=1)
            )
        elif self.n_patient_workers > 1:
            # Fallback: temporary pool (slow for SA, fine for single calls)
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=self.n_patient_workers) as ex:
                vT_finals = list(ex.map(_eval_single_patient, args_list))
        else:
            vT_finals = [
                simulate_final_tumor(p, y0, self.t_end, protocol,
                                     self.rtol, self.atol)
                for p, y0 in self.patients
            ]

        J = float(np.mean(vT_finals))
        self.eval_count += 1
        if J < self.best_J:
            self.best_J = J
        return J
