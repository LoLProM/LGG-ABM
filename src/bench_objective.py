"""Benchmark: mide tiempo por evaluación con pool persistente vs secuencial."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from optimization.objective import CohortObjective, select_proxy_cohort
from optimization.encoding import get_bounds

N = 30; T = 730.0; N_PROXY = 25; N_EVALS = 20
rng = np.random.default_rng(42)

def random_valid_x():
    """Genera x válido: t1 + sum(gaps) < T con distribución uniforme razonable."""
    t1 = rng.uniform(1, 20)
    n_gaps = N - 1
    # Intervalos uniformes de ~17 días (similar a lo que SA converge a encontrar)
    gaps = rng.uniform(10, 25, size=n_gaps)
    if t1 + gaps.sum() >= T:
        # Escalar para que quepan
        gaps = gaps / (gaps.sum() + t1) * (T - t1 - 5.0)
    return np.concatenate([[t1], gaps])


if __name__ == '__main__':
    patients = select_proxy_cohort("results/cohort/cohort.csv", n_proxy=N_PROXY, seed=42)
    print(f"Pacientes cargados: {len(patients)}")

    xs = [random_valid_x() for _ in range(N_EVALS)]

    # ── Benchmark secuencial (n_workers=1) ──────────────────────────────────
    obj_seq = CohortObjective(patients, t_end=T, n_patient_workers=1)
    t0 = time.perf_counter()
    for x in xs:
        obj_seq(x)
    t_seq = time.perf_counter() - t0
    ms_seq = t_seq / N_EVALS * 1000
    print(f"\nSecuencial      : {t_seq:.1f}s total -> {ms_seq:.0f} ms/eval")

    # ── Benchmark pool persistente (n_workers=6) ────────────────────────────
    obj_par = CohortObjective(patients, t_end=T, n_patient_workers=6)
    with obj_par:
        t0 = time.perf_counter()
        for x in xs:
            obj_par(x)
        t_par = time.perf_counter() - t0
    ms_par = t_par / N_EVALS * 1000
    print(f"Pool persistente: {t_par:.1f}s total -> {ms_par:.0f} ms/eval")

    speedup = t_seq / t_par
    print(f"\nSpeedup        : {speedup:.1f}x")

    # Proyecciones para SA maxiter=300 (~6000 evals reales)
    n_sa_evals = 6000
    print(f"\nProyección SA (maxiter=300, ~{n_sa_evals} evals):")
    print(f"  Secuencial      : {n_sa_evals * ms_seq / 3_600_000:.1f} h")
    print(f"  Pool persistente: {n_sa_evals * ms_par / 3_600_000:.1f} h")
    print(f"\nProyección SA (maxiter=300) con N_PROXY=100:")
    factor = 100 / N_PROXY
    print(f"  Secuencial      : {n_sa_evals * ms_seq * factor / 3_600_000:.1f} h")
    print(f"  Pool persistente: {n_sa_evals * ms_par * factor / 6 / 3_600_000:.1f} h  (6 workers)")
