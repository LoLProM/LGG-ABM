"""
VirtualPatient — Agente del modelo de cohorte virtual LGG-ABM.

Cada paciente virtual encapsula:
  - Un vector de parámetros biológicos (ModelParameters)
  - La trayectoria ODE resultante de la simulación
  - El outcome clínico clasificado (ResponseOutcome)

El método simulate() delega en run_simulation() de main.py,
manteniendo la lógica de dosificación y el solver BDF intactos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cohort.outcomes import ResponseOutcome


@dataclass
class VirtualPatient:
    """
    Agente-paciente virtual del modelo LGG-ABM.

    Attributes
    ----------
    patient_id   : identificador único entero
    params       : vector de parámetros biológicos del paciente
    trajectory   : dict con claves 't', 'y', 'names', 'dose_times'
                   (poblado tras llamar a simulate())
    outcome      : ResponseOutcome tras llamar a classify()
    """

    patient_id: int
    params: object                          # ModelParameters
    trajectory: dict | None = field(default=None, repr=False)
    outcome: "ResponseOutcome | None" = field(default=None)

    # ── Simulación ────────────────────────────────────────────────────────

    def simulate(
        self,
        protocol: list[tuple[float, float]] | None,
        t_end: float = 300.0,
    ) -> None:
        """
        Corre el solver ODE para este paciente con el protocolo dado.

        Importa run_simulation localmente para evitar dependencia circular
        con main.py al nivel de módulo.
        """
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from main import run_simulation
        from model.parameters import InitialConditions

        ic = InitialConditions()
        self.trajectory = run_simulation(self.params, ic.to_list(), t_end, protocol)

    # ── Métricas derivadas ────────────────────────────────────────────────

    def tumor_volume(self) -> np.ndarray:
        """v_T(t) = v_S + v_D + v_PI + v_P + v_R (índices 0-4)."""
        if self.trajectory is None:
            raise RuntimeError("Paciente no simulado. Llama simulate() primero.")
        y = self.trajectory["y"]
        return y[0] + y[1] + y[2] + y[3] + y[4]

    def tumor_burden_final(self) -> float:
        """Carga tumoral normalizada al final de la simulación."""
        return float(self.tumor_volume()[-1])

    def tumor_burden_initial(self) -> float:
        """Carga tumoral inicial (siempre 1.0 por normalización C1)."""
        return float(self.tumor_volume()[0])

    def response_ratio(self) -> float:
        """v_T(T_end) / v_T(0). <1 = reducción, >1 = crecimiento."""
        return self.tumor_burden_final() / max(self.tumor_burden_initial(), 1e-12)

    def time_to_progression(self, threshold: float = 2.0) -> float:
        """
        Tiempo (días) hasta que v_T(t) supera threshold * v_T(0).
        Retorna t_end si no hay progresión en el horizonte simulado.
        """
        if self.trajectory is None:
            raise RuntimeError("Paciente no simulado.")
        t = self.trajectory["t"]
        vT = self.tumor_volume()
        v0 = self.tumor_burden_initial()
        mask = vT > threshold * v0
        if not np.any(mask):
            return float(t[-1])
        return float(t[np.argmax(mask)])

    def resistant_fraction_final(self) -> float:
        """Fracción de células resistentes al final: v_R / v_T."""
        if self.trajectory is None:
            raise RuntimeError("Paciente no simulado.")
        vR_final = float(self.trajectory["y"][4, -1])
        vT_final = self.tumor_burden_final()
        return vR_final / max(vT_final, 1e-12)

    def immune_score_final(self) -> float:
        """Nivel de linfocitos CD8+ (I) al final de la simulación."""
        if self.trajectory is None:
            raise RuntimeError("Paciente no simulado.")
        return float(self.trajectory["y"][5, -1])

    def min_tumor_volume(self) -> float:
        """Mínimo de v_T(t) durante la simulación (profundidad de respuesta)."""
        return float(np.min(self.tumor_volume()))

    # ── Serialización ─────────────────────────────────────────────────────

    def to_record(self) -> dict:
        """
        Serializa el paciente a un dict plano apto para pandas DataFrame.
        Incluye todos los parámetros + todas las métricas de outcome.
        """
        from dataclasses import asdict
        record = {"patient_id": self.patient_id}
        record.update(asdict(self.params))

        if self.trajectory is not None:
            record["response_ratio"]        = self.response_ratio()
            record["tumor_burden_final"]    = self.tumor_burden_final()
            record["min_tumor_volume"]      = self.min_tumor_volume()
            record["time_to_progression"]   = self.time_to_progression()
            record["resistant_fraction"]    = self.resistant_fraction_final()
            record["immune_score_final"]    = self.immune_score_final()

        if self.outcome is not None:
            record["outcome"]    = self.outcome.label
            record["phenotype"]  = self.outcome.phenotype

        return record

    def __repr__(self) -> str:
        status = "simulado" if self.trajectory is not None else "no simulado"
        outcome_str = f", outcome={self.outcome.label}" if self.outcome else ""
        return f"VirtualPatient(id={self.patient_id}, {status}{outcome_str})"
