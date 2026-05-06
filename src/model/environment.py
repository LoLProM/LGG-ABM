"""
Environment Module
==================
Entorno principal del modelo LGG-ABM: gestiona la cohorte virtual de pacientes.

En esta tesis, el ABM opera a nivel poblacional — cada "agente" es un paciente
virtual caracterizado por un vector de parámetros biológicos. El Environment
orquesta la generación, simulación y recolección de datos de la cohorte.
"""

from __future__ import annotations

from typing import Any

from cohort.generator import CohortGenerator
from cohort.outcomes import classify_cohort, cohort_summary
from cohort.patient import VirtualPatient


class Environment:
    """
    Entorno de simulación de cohorte virtual LGG-ABM.

    Gestiona el ciclo completo:
      1. Generación de pacientes virtuales (LHS sobre espacio paramétrico)
      2. Simulación ODE por paciente (protocolo TMZ configurable)
      3. Clasificación de outcomes clínicos
      4. Recolección de estadísticos poblacionales por paso

    Parameters
    ----------
    config : dict con claves:
        - n_patients  (int)   : tamaño de la cohorte (default 200)
        - seed        (int)   : semilla aleatoria (default 42)
        - t_end       (float) : horizonte de simulación en días (default 300)
        - n_workers   (int)   : procesos paralelos (default 4)
        - protocol    (list)  : lista de dosis [(t, E0)] o None
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config      = config
        self.n_patients  = config.get("n_patients", 200)
        self.seed        = config.get("seed", 42)
        self.t_end       = config.get("t_end", 300.0)
        self.n_workers   = config.get("n_workers", 4)
        self.protocol    = config.get("protocol", None)

        self._generator: CohortGenerator | None = None
        self.patients:   list[VirtualPatient]   = []
        self._step_data: list[dict]             = []

        self._setup()

    def _setup(self) -> None:
        """Inicializa el generador de cohorte."""
        self._generator = CohortGenerator(
            n_patients=self.n_patients,
            seed=self.seed,
        )
        self.patients = self._generator.generate()

    def run(self) -> None:
        """
        Ejecuta la simulación completa de la cohorte:
          1. Simula todos los pacientes en paralelo (paso único de integración ODE)
          2. Clasifica los outcomes clínicos
          3. Recolecta estadísticos poblacionales
        """
        if not self.patients:
            raise RuntimeError("No hay pacientes. Verifica _setup().")

        print(f"Environment: simulando {len(self.patients)} pacientes "
              f"(t_end={self.t_end}d, workers={self.n_workers})...")

        self._generator.run_cohort(
            protocol=self.protocol,
            t_end=self.t_end,
            n_workers=self.n_workers,
        )

        print("Clasificando outcomes...")
        classify_cohort(self.patients)

        self._collect_data(step=0)
        print(f"Simulación completada: {self.steps} pasos de datos recolectados.")

    def _collect_data(self, step: int) -> None:
        """Recolecta estadísticos poblacionales al finalizar la simulación."""
        summary = cohort_summary(self.patients)
        if summary:
            self._step_data.append({"step": step, **summary})

    @property
    def steps(self) -> int:
        """Número de registros de datos recolectados."""
        return len(self._step_data)

    def get_summary(self) -> dict:
        """Retorna el último resumen estadístico de la cohorte."""
        if not self._step_data:
            return {}
        return self._step_data[-1]

    def get_patients_by_outcome(self, label: str) -> list[VirtualPatient]:
        """
        Filtra pacientes por outcome clínico.

        Parameters
        ----------
        label : "responder" | "stable" | "non_responder"
        """
        return [p for p in self.patients
                if p.outcome is not None and p.outcome.label == label]

    def get_representative_patients(self, n_per_group: int = 1) -> list[VirtualPatient]:
        """
        Selecciona pacientes representativos de cada outcome (los más cercanos
        a la mediana de response_ratio del grupo). Útil como entrada a PhysiCell.

        Parameters
        ----------
        n_per_group : cuántos pacientes representativos por grupo
        """
        import numpy as np

        representatives = []
        for label in ["responder", "stable", "non_responder"]:
            group = self.get_patients_by_outcome(label)
            if not group:
                continue
            ratios = np.array([p.response_ratio() for p in group])
            median = np.median(ratios)
            dists  = np.abs(ratios - median)
            idx    = np.argsort(dists)[:n_per_group]
            representatives.extend([group[i] for i in idx])

        return representatives
