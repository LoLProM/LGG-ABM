"""
Mapper — Conversión de parámetros ODE → PhysiCell.

Toda la lógica de conversión de unidades y mapeo biológico en un único lugar.

Unidades ODE   → PhysiCell:
  Tiempo:  día⁻¹  → min⁻¹   (÷ 1440)
  Espacio: normalizado V_0  → micrómetros (radio tumoral inicial estimado)

Referencia de geometría:
  V_0 = 1 cm³ → radio esferoide R = (3V/4π)^(1/3) ≈ 6203 µm
  En la práctica, PhysiCell usa dominios de ~750–1500 µm.
  Usamos R_tumor = 200 µm (micrometástasis clínica detectable ~0.5 cm³)
  para que la simulación sea computacionalmente viable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from model.parameters import ModelParameters

# ── Constantes de conversión ──────────────────────────────────────────────────

MINUTES_PER_DAY: float = 1440.0

# Radio tumoral inicial en µm para simulación PhysiCell.
# Corresponde a un nódulo de ~0.03 cm³ (~3×10⁴ células), computacionalmente viable.
DEFAULT_TUMOR_RADIUS_UM: float = 200.0

# Dominio 3D en µm (caja cúbica): ±DOMAIN_HALF_SIZE
DOMAIN_HALF_SIZE_UM: float = 750.0

# Número estimado de células inmunes iniciales (proporcional a eta_0 normalizado)
BASE_IMMUNE_CELLS: int = 500


# ── Dataclass de parámetros PhysiCell ─────────────────────────────────────────

@dataclass
class PhysiCellParams:
    """
    Vector completo de parámetros para una simulación PhysiCell LGG-TMZ.

    Todos los rates de tiempo están en min⁻¹.
    Todas las distancias están en µm.
    """

    patient_id: int = 0
    phenotype_label: str = "unknown"

    # ── Ciclo celular ─────────────────────────────────────────────────────
    sensitive_cycle_rate:  float = 5.74e-7    # rho_1 / 1440
    resistant_cycle_rate:  float = 3.02e-6    # rho_2 / 1440

    # ── TMZ — sustrato BioFVM ─────────────────────────────────────────────
    tmz_diffusion_coeff:   float = 500.0      # µm²/min — TMZ difunde lentamente en cerebro
    tmz_decay_rate:        float = 5.78e-3    # lam / 1440
    tmz_uptake_sensitive:  float = 2.71e-4    # psi / 1440 (células sensibles consumen TMZ)
    tmz_dose_magnitude:    float = 1.0        # E_0 normalizado (0–1)

    # ── Muerte por TMZ ────────────────────────────────────────────────────
    tmz_apoptosis_rate:    float = 2.01e-6    # tau / 1440 (catástrofe mitótica)

    # ── Cambio de fenotipo S → R ──────────────────────────────────────────
    resistance_switch_rate: float = 5.0e-5   # alpha_2 / 1440

    # ── Inmunidad CD8+ ────────────────────────────────────────────────────
    cd8_kill_rate_sensitive: float = 6.25e-5  # kappa_S / 1440
    cd8_kill_rate_persistent: float = 2.08e-5 # kappa_P / 1440
    cd8_kill_rate_resistant: float = 6.94e-6  # kappa_R / 1440
    cd8_death_rate:          float = 2.08e-5  # delta_I / 1440
    cd8_migration_speed:     float = 1.0      # µm/min (literatura: 1–4 µm/min)
    n_immune_cells:          int   = BASE_IMMUNE_CELLS

    # ── Inmunosupresión ───────────────────────────────────────────────────
    immunosuppression_sigma:  float = 0.04    # adimensional (sigma del ODE)
    tmz_immune_suppression:   float = 0.5     # gamma del ODE (factor e^{-γE})

    # ── Geometría y dominio ───────────────────────────────────────────────
    tumor_radius_um:    float = DEFAULT_TUMOR_RADIUS_UM
    domain_half_size:   float = DOMAIN_HALF_SIZE_UM
    use_2D:             bool  = False

    # ── Tiempo de simulación ──────────────────────────────────────────────
    t_end_days:         float = 21.0           # días iniciales (1 ciclo C28)
    save_interval_min:  float = 60.0           # intervalo de guardado

    # ── Protocolo de dosis ────────────────────────────────────────────────
    dose_times_days:    list[float] = field(default_factory=list)  # días de dosis


# ── Función de mapeo principal ────────────────────────────────────────────────

def ode_to_physicell(
    params: "ModelParameters",
    patient_id: int = 0,
    phenotype_label: str = "unknown",
    t_end_days: float = 21.0,
    dose_times_days: list[float] | None = None,
) -> PhysiCellParams:
    """
    Convierte un ModelParameters (ODE) en PhysiCellParams.

    Aplica la conversión de unidades día⁻¹ → min⁻¹ y el mapeo biológico
    documentado en el plan de integración.

    Parameters
    ----------
    params          : parámetros ODE del paciente virtual
    patient_id      : ID del paciente para nombrar archivos output
    phenotype_label : etiqueta del fenotipo ("responder", "non_responder", etc.)
    t_end_days      : horizonte de la simulación PhysiCell
    dose_times_days : lista de tiempos de dosis [días] para el protocolo

    Returns
    -------
    PhysiCellParams con todos los campos en unidades PhysiCell.
    """
    # Número de células inmunes iniciales proporcional a eta_0
    # 2D: escala con periferia del disco (~50 base) vs 3D: superficie esférica (~500 base)
    n_immune = max(20, int(50 * (params.eta_0 / 0.10)))

    # Nivel de inmunosupresión → oncoprotein level (controla umbral de killing)
    # sigma alto → tumor más inmunosupresor → oncoprotein más alto
    oncoprotein = min(2.0, max(0.5, params.sigma / 0.04))

    return PhysiCellParams(
        patient_id              = patient_id,
        phenotype_label         = phenotype_label,

        # Ciclo celular
        sensitive_cycle_rate    = params.rho_1   / MINUTES_PER_DAY,
        resistant_cycle_rate    = params.rho_2   / MINUTES_PER_DAY,

        # TMZ
        tmz_diffusion_coeff     = 500.0,         # fijo: literatura neuroncología
        tmz_decay_rate          = params.lam     / MINUTES_PER_DAY,
        tmz_uptake_sensitive    = params.psi     / MINUTES_PER_DAY,
        tmz_dose_magnitude      = 1.0,

        # Muerte por TMZ
        tmz_apoptosis_rate      = params.tau     / MINUTES_PER_DAY,

        # Resistencia
        resistance_switch_rate  = params.alpha_2 / MINUTES_PER_DAY,

        # Inmunidad
        cd8_kill_rate_sensitive  = params.kappa_S / MINUTES_PER_DAY,
        cd8_kill_rate_persistent = params.kappa_P / MINUTES_PER_DAY,
        cd8_kill_rate_resistant  = params.kappa_R / MINUTES_PER_DAY,
        cd8_death_rate           = params.delta_I / MINUTES_PER_DAY,
        cd8_migration_speed      = 1.0,
        n_immune_cells           = n_immune,

        # Inmunosupresión
        immunosuppression_sigma  = params.sigma,
        tmz_immune_suppression   = params.gamma,

        # Geometría
        tumor_radius_um          = DEFAULT_TUMOR_RADIUS_UM,
        domain_half_size         = DOMAIN_HALF_SIZE_UM,
        use_2D                   = True,

        # Tiempo
        t_end_days               = t_end_days,
        save_interval_min        = 60.0,
        dose_times_days          = dose_times_days or [],
    )


# ── Resumen de mapeo ──────────────────────────────────────────────────────────

def print_mapping_summary(ode_params: "ModelParameters", pc_params: PhysiCellParams) -> None:
    """Imprime tabla comparativa ODE vs PhysiCell para verificación."""
    print(f"\n{'Parámetro ODE':<22} {'Valor ODE':>12}  →  {'Valor PhysiCell':>16}  {'Unidad PC'}")
    print("-" * 72)
    rows = [
        ("rho_1",   ode_params.rho_1,   pc_params.sensitive_cycle_rate,   "min⁻¹"),
        ("rho_2",   ode_params.rho_2,   pc_params.resistant_cycle_rate,   "min⁻¹"),
        ("lam",     ode_params.lam,     pc_params.tmz_decay_rate,         "min⁻¹"),
        ("psi",     ode_params.psi,     pc_params.tmz_uptake_sensitive,   "min⁻¹"),
        ("tau",     ode_params.tau,     pc_params.tmz_apoptosis_rate,     "min⁻¹"),
        ("alpha_2", ode_params.alpha_2, pc_params.resistance_switch_rate, "min⁻¹"),
        ("kappa_S", ode_params.kappa_S, pc_params.cd8_kill_rate_sensitive,"min⁻¹"),
        ("kappa_R", ode_params.kappa_R, pc_params.cd8_kill_rate_resistant,"min⁻¹"),
        ("delta_I", ode_params.delta_I, pc_params.cd8_death_rate,         "min⁻¹"),
        ("sigma",   ode_params.sigma,   pc_params.immunosuppression_sigma,"adim"),
        ("gamma",   ode_params.gamma,   pc_params.tmz_immune_suppression, "adim"),
    ]
    for name, ode_val, pc_val, unit in rows:
        print(f"  {name:<20} {ode_val:>12.4g}  →  {pc_val:>16.4g}  {unit}")
    print(f"\n  n_immune_cells = {pc_params.n_immune_cells}")
    print(f"  tumor_radius   = {pc_params.tumor_radius_um} µm")
    print(f"  t_end          = {pc_params.t_end_days} días "
          f"({pc_params.t_end_days * MINUTES_PER_DAY:.0f} min)")
