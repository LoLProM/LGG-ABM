"""
CohortGenerator — Generador de cohortes virtuales de pacientes LGG-ABM.

Implementa el ABM como generador de heterogeneidad interpaciente:
  - Muestreo Latin Hypercube (LHS) para cobertura uniforme del espacio
  - Distribuciones log-normales para parámetros farmacodinámicos de Delobel et al.
  - Distribuciones uniformes para parámetros inmunes
  - Filtro de viabilidad fisiológica (restricciones biológicas del modelo)
  - Simulación en paralelo con ProcessPoolExecutor

Referencia de rangos: Delobel et al. (2023), Tabla 1 + docstrings de parameters.py.
"""

from __future__ import annotations

import math
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

from model.parameters import ModelParameters
from cohort.patient import VirtualPatient


# ── Especificación del espacio paramétrico ────────────────────────────────────

@dataclass
class ParamSpec:
    """Especificación de distribución para un único parámetro."""
    name: str
    low: float
    high: float
    dist: str        # "lognormal" | "uniform"
    base: float      # valor nominal (mediana Delobel et al.)


# Parámetros variables entre pacientes con rangos de literatura
# Fuente: Delobel et al. (2023) Tabla 1 + docstrings de parameters.py
VARIABLE_PARAMS: list[ParamSpec] = [
    # ── Crecimiento tumoral ──────────────────────────────────────────────
    ParamSpec("rho_1",   5.7e-4,  12.6e-4, "lognormal", 8.26e-4),
    ParamSpec("rho_2",   1.73e-3, 10.2e-3, "lognormal", 4.35e-3),
    # ── Farmacodinámica TMZ ──────────────────────────────────────────────
    ParamSpec("psi",     0.190,   0.979,   "lognormal", 0.390),
    ParamSpec("alpha_1", 0.220,   0.513,   "lognormal", 0.350),
    ParamSpec("alpha_2", 0.040,   0.099,   "lognormal", 0.072),
    ParamSpec("tau",     1.69e-3, 9.64e-3, "lognormal", 2.89e-3),
    # ── Killing inmune ───────────────────────────────────────────────────
    ParamSpec("kappa_S", 0.05,    0.15,    "uniform",   0.09),
    ParamSpec("kappa_P", 0.01,    0.06,    "uniform",   0.03),
    ParamSpec("kappa_R", 0.005,   0.02,    "uniform",   0.01),
    # ── Dinámica de CD8+ ─────────────────────────────────────────────────
    ParamSpec("eta_0",   0.05,    0.20,    "uniform",   0.10),
    ParamSpec("gamma",   0.3,     0.8,     "uniform",   0.5),
    ParamSpec("delta_I", 0.03,    0.10,    "uniform",   0.03),
    ParamSpec("rho_I",   0.005,   0.03,    "uniform",   0.01),
    # ── Inmunosupresión tumoral ───────────────────────────────────────────
    ParamSpec("sigma",   0.02,    0.08,    "uniform",   0.04),
    # ── Macrófagos ───────────────────────────────────────────────────────
    ParamSpec("xi",      0.05,    0.20,    "uniform",   0.10),
]

PARAM_NAMES = [p.name for p in VARIABLE_PARAMS]
N_PARAMS    = len(VARIABLE_PARAMS)


# ── Transformación LHS → parámetros físicos ───────────────────────────────────

def _lhs_to_physical(u: np.ndarray, spec: ParamSpec) -> float:
    """
    Transforma una muestra uniforme u ∈ (0,1) al espacio del parámetro físico.

    - uniform   : mapeo lineal entre [low, high]
    - lognormal : mapeo log-lineal (preserva asimetría positiva de parámetros bio)
    """
    if spec.dist == "uniform":
        return spec.low + u * (spec.high - spec.low)

    # lognormal: interpolar en escala log
    log_low  = math.log(spec.low)
    log_high = math.log(spec.high)
    return math.exp(log_low + u * (log_high - log_low))


def _sample_to_params(sample: np.ndarray) -> ModelParameters:
    """Convierte un vector de muestras LHS en un ModelParameters completo."""
    kwargs: dict[str, Any] = {}
    for i, spec in enumerate(VARIABLE_PARAMS):
        kwargs[spec.name] = _lhs_to_physical(float(sample[i]), spec)
    return ModelParameters(**kwargs)


# ── Filtro de viabilidad fisiológica ─────────────────────────────────────────

def _is_viable(p: ModelParameters) -> bool:
    """
    Verifica restricciones biológicas del modelo.

    Restricciones documentadas en parameters.py:
      - rho_2 > rho_1  : fenotipo resistente más agresivo
      - alpha_2 < alpha_1 : resistencia más difícil de inducir que persistencia
      - kappa_P < kappa_S  : persistentes menos accesibles al sistema inmune
      - kappa_R < kappa_P  : resistentes más evasivas que persistentes
    """
    return (
        p.rho_2    >  p.rho_1    and
        p.alpha_2  <  p.alpha_1  and
        p.kappa_P  <  p.kappa_S  and
        p.kappa_R  <  p.kappa_P
    )


# ── Función auxiliar para paralelismo (debe ser pickleable → nivel módulo) ────

def _simulate_patient(
    args: tuple[VirtualPatient, list[tuple[float, float]] | None, float],
) -> VirtualPatient:
    """Worker function para ProcessPoolExecutor."""
    patient, protocol, t_end = args
    try:
        patient.simulate(protocol, t_end)
    except Exception as exc:
        warnings.warn(f"Paciente {patient.patient_id} falló: {exc}", RuntimeWarning)
    return patient


# ── CohortGenerator ───────────────────────────────────────────────────────────

class CohortGenerator:
    """
    Generador de cohortes virtuales de pacientes LGG-ABM.

    Flujo interno:
      1. LHS sobre [0,1]^N_PARAMS con semilla reproducible
      2. Transformación al espacio físico (uniform / lognormal)
      3. Filtro de viabilidad → se regeneran muestras inviables
      4. Construcción de VirtualPatient por cada vector válido

    Parameters
    ----------
    n_patients : número de pacientes virtuales a generar
    seed       : semilla para reproducibilidad
    max_tries  : intentos máximos para alcanzar n_patients viables
    """

    def __init__(
        self,
        n_patients: int = 500,
        seed: int = 42,
        max_tries: int = 5,
    ) -> None:
        self.n_patients  = n_patients
        self.seed        = seed
        self.max_tries   = max_tries
        self._patients: list[VirtualPatient] = []

    # ── Generación ────────────────────────────────────────────────────────

    def generate(self) -> list[VirtualPatient]:
        """
        Genera la cohorte de pacientes virtuales.

        Usa sobre-muestreo iterativo para compensar rechazos del filtro
        de viabilidad, garantizando exactamente n_patients pacientes válidos.

        Returns
        -------
        Lista de VirtualPatient con parámetros asignados (sin simular).
        """
        patients: list[VirtualPatient] = []
        rng = np.random.default_rng(self.seed)
        patient_id = 0

        for attempt in range(self.max_tries):
            needed       = self.n_patients - len(patients)
            oversample   = max(int(needed * 1.5), needed + 50)

            sampler  = qmc.LatinHypercube(d=N_PARAMS, seed=int(rng.integers(0, 2**31)))
            raw      = sampler.random(n=oversample)   # shape (oversample, N_PARAMS)

            for row in raw:
                if len(patients) >= self.n_patients:
                    break
                params = _sample_to_params(row)
                if _is_viable(params):
                    patients.append(VirtualPatient(patient_id=patient_id, params=params))
                    patient_id += 1

            if len(patients) >= self.n_patients:
                break

        if len(patients) < self.n_patients:
            warnings.warn(
                f"Solo se generaron {len(patients)} pacientes viables "
                f"(solicitados: {self.n_patients}). "
                "Considera ampliar los rangos o reducir n_patients.",
                RuntimeWarning,
            )

        self._patients = patients
        print(f"Cohorte generada: {len(patients)} pacientes virtuales "
              f"(semilla={self.seed}, parámetros variables={N_PARAMS})")
        return patients

    # ── Simulación ────────────────────────────────────────────────────────

    def run_cohort(
        self,
        protocol: list[tuple[float, float]] | None,
        t_end: float = 300.0,
        n_workers: int = 4,
        verbose: bool = True,
    ) -> list[VirtualPatient]:
        """
        Simula todos los pacientes de la cohorte en paralelo.

        Cada worker corre run_simulation() (BDF solver) de forma independiente.
        Los fallos individuales se reportan como advertencias sin detener la cohorte.

        Parameters
        ----------
        protocol  : lista de dosis [(t_i, E_0)] — None para sin TMZ
        t_end     : horizonte de simulación [días]
        n_workers : procesos paralelos (recomendado: cpu_count - 1)
        verbose   : imprime barra de progreso

        Returns
        -------
        Lista de VirtualPatient con trajectory poblada.
        """
        if not self._patients:
            raise RuntimeError("Llama generate() antes de run_cohort().")

        patients = self._patients
        n = len(patients)
        args_list = [(p, protocol, t_end) for p in patients]

        if verbose:
            print(f"Simulando cohorte: {n} pacientes | "
                  f"t_end={t_end} días | workers={n_workers}")

        completed_count = 0
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(_simulate_patient, args): args[0]
                for args in args_list
            }
            for future in as_completed(futures):
                result_patient = future.result()
                # actualizar el paciente original con la trayectoria
                orig = futures[future]
                orig.trajectory = result_patient.trajectory
                completed_count += 1

                if verbose and completed_count % max(n // 10, 1) == 0:
                    pct = 100 * completed_count / n
                    print(f"  {completed_count}/{n} ({pct:.0f}%) completados...")

        simulated = sum(1 for p in patients if p.trajectory is not None)
        print(f"Simulación completada: {simulated}/{n} pacientes exitosos.")
        return patients

    # ── Información del espacio paramétrico ──────────────────────────────

    @staticmethod
    def param_space_summary() -> None:
        """Imprime un resumen del espacio paramétrico definido."""
        print(f"\n{'Parámetro':<12} {'Dist':<10} {'Mín':>10} {'Base':>10} {'Máx':>10}")
        print("-" * 54)
        for spec in VARIABLE_PARAMS:
            print(f"{spec.name:<12} {spec.dist:<10} "
                  f"{spec.low:>10.4g} {spec.base:>10.4g} {spec.high:>10.4g}")
        print(f"\nTotal parámetros variables: {N_PARAMS}")
        print(f"Parámetros fijos: beta, lam, a, E_c, sigma_E, K_h, K_T, K_sigma, "
              f"mu_PI, delta_M, s_I, s_M")
