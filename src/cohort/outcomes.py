"""
Outcomes — Clasificación clínica de pacientes virtuales LGG-ABM.

Define la taxonomía de respuesta al tratamiento TMZ y las funciones
que asignan un outcome a cada VirtualPatient tras su simulación.

Criterios basados en métricas estándar de ensayos clínicos en LGG:
  - Respondedor    : reducción tumoral ≥ 50%  (response_ratio < 0.5)
  - Estable        : cambio entre -50% y +50% (0.5 ≤ ratio < 1.5)
  - No-respondedor : crecimiento ≥ 50%        (ratio ≥ 1.5)

Fenotipos adicionales por características inmunes y de resistencia:
  - "immune_hot"   : immune_score_final > umbral  → buen pronóstico
  - "immune_cold"  : immune_score_final ≤ umbral  → mal pronóstico
  - "resistant"    : resistant_fraction_final > 0.5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cohort.patient import VirtualPatient


# ── Umbrales clínicos ─────────────────────────────────────────────────────────

RESPONSE_THRESHOLD    = 0.5   # ratio < 0.5  → respondedor
PROGRESSION_THRESHOLD = 1.5   # ratio ≥ 1.5  → no-respondedor
IMMUNE_HOT_THRESHOLD  = 0.08  # I_final > 0.08 → immune-hot
RESISTANT_THRESHOLD   = 0.40  # v_R/v_T > 0.40 → dominado por resistentes


# ── Dataclass de resultado ────────────────────────────────────────────────────

@dataclass
class ResponseOutcome:
    """
    Resultado clínico de un paciente virtual.

    Attributes
    ----------
    label          : categoría primaria  ("responder" | "stable" | "non_responder")
    phenotype      : fenotipo detallado  (combina respuesta + inmunidad + resistencia)
    response_ratio : v_T(T_end) / v_T(0)
    ttp_days       : tiempo hasta progresión [días]
    resistant_frac : fracción resistente final
    immune_score   : I(T_end)
    """

    label: str
    phenotype: str
    response_ratio: float
    ttp_days: float
    resistant_frac: float
    immune_score: float

    def __repr__(self) -> str:
        return (
            f"ResponseOutcome(label={self.label!r}, phenotype={self.phenotype!r}, "
            f"ratio={self.response_ratio:.3f}, ttp={self.ttp_days:.1f}d)"
        )


# ── Función principal de clasificación ───────────────────────────────────────

def classify_patient(patient: "VirtualPatient") -> ResponseOutcome:
    """
    Asigna un ResponseOutcome a un VirtualPatient ya simulado.

    Pasos:
      1. Calcular métricas del paciente
      2. Clasificar label primario (responder/stable/non_responder)
      3. Asignar fenotipo detallado (combina respuesta + inmune + resistencia)
      4. Almacenar el outcome en patient.outcome y retornarlo

    Parameters
    ----------
    patient : VirtualPatient con trajectory poblada

    Returns
    -------
    ResponseOutcome con todas las métricas
    """
    ratio      = patient.response_ratio()
    ttp        = patient.time_to_progression()
    res_frac   = patient.resistant_fraction_final()
    imm_score  = patient.immune_score_final()

    # ── Clasificación primaria ────────────────────────────────────────────
    if ratio < RESPONSE_THRESHOLD:
        label = "responder"
    elif ratio < PROGRESSION_THRESHOLD:
        label = "stable"
    else:
        label = "non_responder"

    # ── Fenotipo detallado ────────────────────────────────────────────────
    immune_tag    = "hot"  if imm_score   > IMMUNE_HOT_THRESHOLD else "cold"
    resistant_tag = "_resistant" if res_frac > RESISTANT_THRESHOLD else ""

    phenotype = f"{label}_immune{immune_tag}{resistant_tag}"

    outcome = ResponseOutcome(
        label          = label,
        phenotype      = phenotype,
        response_ratio = ratio,
        ttp_days       = ttp,
        resistant_frac = res_frac,
        immune_score   = imm_score,
    )

    patient.outcome = outcome
    return outcome


# ── Clasificación de cohorte completa ─────────────────────────────────────────

def classify_cohort(patients: list["VirtualPatient"]) -> dict[str, list]:
    """
    Clasifica todos los pacientes de la cohorte y retorna un resumen.

    Returns
    -------
    dict con claves 'responder', 'stable', 'non_responder',
    cada una conteniendo la lista de VirtualPatient correspondiente.
    """
    groups: dict[str, list] = {"responder": [], "stable": [], "non_responder": []}

    for p in patients:
        if p.trajectory is None:
            continue
        outcome = classify_patient(p)
        groups[outcome.label].append(p)

    total = sum(len(v) for v in groups.values())
    if total > 0:
        for label, lst in groups.items():
            pct = 100 * len(lst) / total
            print(f"  {label:<15}: {len(lst):>4} pacientes ({pct:.1f}%)")

    return groups


# ── Resumen estadístico ───────────────────────────────────────────────────────

def cohort_summary(patients: list["VirtualPatient"]) -> dict:
    """
    Calcula estadísticos descriptivos de las métricas clínicas de la cohorte.

    Returns
    -------
    dict con media, mediana, std, p25, p75 para cada métrica clave.
    """
    import numpy as np

    simulated = [p for p in patients if p.trajectory is not None]
    if not simulated:
        return {}

    ratios   = np.array([p.response_ratio()          for p in simulated])
    ttps     = np.array([p.time_to_progression()      for p in simulated])
    res_frac = np.array([p.resistant_fraction_final() for p in simulated])
    imm      = np.array([p.immune_score_final()       for p in simulated])

    def stats(arr: np.ndarray) -> dict:
        return {
            "mean":   float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std":    float(np.std(arr)),
            "p25":    float(np.percentile(arr, 25)),
            "p75":    float(np.percentile(arr, 75)),
            "min":    float(np.min(arr)),
            "max":    float(np.max(arr)),
        }

    return {
        "response_ratio":     stats(ratios),
        "time_to_progression": stats(ttps),
        "resistant_fraction": stats(res_frac),
        "immune_score":       stats(imm),
        "n_simulated":        len(simulated),
    }
