"""
ODE System — LGG-ABM
=====================
Implementación del sistema compartimental de 8 ecuaciones diferenciales.

Correspondencia directa con la formulación matemática del manuscrito
(ecuación \\ref{eq:full_model}).

Índices del vector de estado y:
    0 → V_S   células sensibles
    1 → V_D   células dañadas
    2 → V_PI  persistentes intermedias
    3 → V_P   persistentes estabilizadas
    4 → V_R   células resistentes
    5 → I     linfocitos CD8+
    6 → M     macrófagos / microglía
    7 → E     efecto/concentración normalizada de TMZ
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .parameters import ModelParameters


# ── Función de activación f(E) ────────────────────────────────────────────────

def f_activation(E: float, p: ModelParameters) -> float:
    """
    Función sigmoidea invertida que controla la estabilización V_PI → V_P.

        f(E) = a * (1 - tanh((E - E_c) / sigma_E))

    - E alto  → f(E) ≈ 0  : bloqueo de la estabilización durante la dosis.
    - E bajo  → f(E) ≈ 2a : estabilización máxima tras la eliminación del fármaco.

    Parameters
    ----------
    E : concentración/efecto normalizado de TMZ ∈ [0, 1]
    p : instancia de ModelParameters
    """
    return p.a * (1.0 - np.tanh((E - p.E_c) / p.sigma_E))


# ── Sistema de ODEs ───────────────────────────────────────────────────────────

def lgg_abm_ode(
    t: float,
    y: ArrayLike,
    p: ModelParameters,
) -> list[float]:
    """
    Sistema de 8 EDOs del modelo LGG-ABM.

    DOSIFICACIÓN: Las dosis de TMZ se modelan como saltos discretos
    en E (Ec. 8-13 del paper), NO como términos continuos en esta función.
    El manejo de dosis se hace externamente mediante integración por tramos
    en run_simulation(): antes de cada dosis, se aplica E += E_0.

    Puede pasarse directamente a scipy.integrate.solve_ivp:

        sol = solve_ivp(
            fun=lambda t, y: lgg_abm_ode(t, y, params),
            t_span=(t_start, t_next_dose),
            y0=y0,
            method='Radau',
            rtol=1e-8,
            atol=1e-10,
        )

    Parameters
    ----------
    t  : tiempo actual [días]
    y  : vector de estado [V_S, V_D, V_PI, V_P, V_R, I, M, E]
    p  : parámetros del modelo (ModelParameters)

    Returns
    -------
    dy/dt como lista de 8 floats.
    """
    # ── Desestructurar vector de estado ───────────────────────────────────
    V_S, V_D, V_PI, V_P, V_R, I, M, E = y  # noqa: N806

    # Garantizar no-negatividad (importante para solver stiff)
    V_S  = max(V_S,  0.0)
    V_D  = max(V_D,  0.0)
    V_PI = max(V_PI, 0.0)
    V_P  = max(V_P,  0.0)
    V_R  = max(V_R,  0.0)
    I    = max(I,    0.0)
    M    = max(M,    0.0)
    E    = max(min(E, 1.0), 0.0)  # E ∈ [0, 1]

    # ── Variables auxiliares ──────────────────────────────────────────────
    fE = f_activation(E, p)             # f(E): función de activación

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (1): dV_S/dt  — Valero 2024, Ec. (1)
    # = ρ₁·V_S                (A) proliferación exponencial (sin logístico)
    #   - ψ·V_S·E             (B) daño por TMZ → V_D
    #   - α₁·V_S·E            (C) inducción de persistencia → V_PI
    #   - κ_S·V_S·I           (D) killing inmunológico [extensión]
    #   + β·V_P               (E) reversión de persistentes
    #
    # NOTA: El paper usa crecimiento EXPONENCIAL, no logístico.
    # Justificación (Valero 2024): LGG muestra crecimiento acelerado
    # continuo; la capacidad de carga K es no identificable en el rango
    # clínico de volúmenes pequeños. El killing inmune κ_S·V_S·I
    # actúa como freno natural en el modelo extendido.
    # ══════════════════════════════════════════════════════════════════════
    dV_S = (
          p.rho_1 * V_S                    # (A) exponencial
        - p.psi   * V_S * E                # (B)
        - p.alpha_1 * V_S * E              # (C)
        - p.kappa_S * V_S * I              # (D)
        + p.beta  * V_P                    # (E)
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (2): dV_D/dt
    # = ψ·V_S·E     entrada desde sensibles dañados por TMZ
    #   - τ·V_D     eliminación (catástrofe mitótica)
    # ══════════════════════════════════════════════════════════════════════
    dV_D = (
          p.psi * V_S * E    # entrada
        - p.tau * V_D        # eliminación
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (3): dV_PI/dt
    # = α₁·V_S·E      inducción rápida bajo exposición a TMZ
    #   - V_PI·f(E)   estabilización hacia V_P (bloqueada con E alto)
    # ══════════════════════════════════════════════════════════════════════
    dV_PI = (
          p.alpha_1 * V_S * E   # entrada desde V_S
        - V_PI * fE              # salida → V_P (controlada por f(E))
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (4): dV_P/dt
    # = V_PI·f(E)      flujo entrante desde persistentes intermedias
    #   - α₂·V_P·E    conversión a resistentes bajo reexposición
    #   - β·V_P       reversión espontánea a sensibles
    #   - κ_P·V_P·I  killing inmunológico (reducido vs V_S)
    # ══════════════════════════════════════════════════════════════════════
    dV_P = (
          V_PI * fE                  # entrada desde V_PI
        - p.alpha_2 * V_P * E        # conversión → V_R
        - p.beta    * V_P            # reversión → V_S
        - p.kappa_P * V_P * I        # killing inmune
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (5): dV_R/dt  — Valero 2024, Ec. (5)
    # = ρ₂·V_R               proliferación exponencial (sin logístico)
    #   + α₂·V_P·E           ganancia desde persistentes re-expuestas a TMZ
    #   - κ_R·V_R·I          killing inmune [extensión]
    #
    # NOTA: El paper usa crecimiento EXPONENCIAL para V_R.
    # Justificación (Valero 2024, Discusión): ρ₂ es una proliferación neta
    # que ya incluye muertes naturales. Términos logísticos o de Gompertz
    # son no identificables en el rango clínico y añaden un parámetro K
    # que no puede estimarse de los datos de LGG.
    # ══════════════════════════════════════════════════════════════════════
    dV_R = (
          p.rho_2 * V_R                   # exponencial (paper)
        + p.alpha_2 * V_P * E             # ganancia desde V_P
        - p.kappa_R * V_R * I             # killing inmune
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (6): dI/dt
    # = s_I                   fuente basal de CD8+
    #   + η₀·(1 - γ·E)·M     activación por macrófagos (suprimida por TMZ)
    #   - δ_I·I              pérdida / agotamiento
    # ══════════════════════════════════════════════════════════════════════
    immuno_suppression = max(1.0 - p.gamma * E, 0.0)   # (1 - γE) ≥ 0
    dI = (
          p.s_I
        + p.eta_0 * immuno_suppression * M
        - p.delta_I * I
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (7): dM/dt
    # = s_M                              fuente basal
    #   + ξ·(τ·V_D                       señal DAMP por células dañadas
    #         + κ_S·V_S·I               + lisis de sensibles
    #         + κ_P·V_P·I               + lisis de persistentes
    #         + κ_R·V_R·I)              + lisis de resistentes
    #   - δ_M·M                         desactivación
    # ══════════════════════════════════════════════════════════════════════
    lysis_signal = (
          p.tau     * V_D
        + p.kappa_S * V_S * I
        + p.kappa_P * V_P * I
        + p.kappa_R * V_R * I
    )
    dM = (
          p.s_M
        + p.xi * lysis_signal
        - p.delta_M * M
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (8): dE/dt  — Valero 2024, Ec. (6)
    # = -λ·E   decaimiento exponencial puro
    #
    # Las dosis se modelan como SALTOS DISCRETOS fuera de esta función:
    #   E(t_T,i) = E(t_T,i⁻) + E_0   [Valero 2024, Ec. (13)]
    # con E_0 = 1.0 (dosis plena) ó E_0 = 0.5 (Stupp concomitante).
    # Solución analítica entre dosis: E(t) = E_0·e^(−λ·(t−t_T,i))
    # λ = 24·ln(2)/2 = 8.32 día⁻¹  (vida media ≈ 2 h)
    # ══════════════════════════════════════════════════════════════════════
    dE = -p.lam * E

    return [dV_S, dV_D, dV_PI, dV_P, dV_R, dI, dM, dE]


# ── Nombres para graficación ───────────────────────────────────────────────────

STATE_NAMES = ["V_S", "V_D", "V_PI", "V_P", "V_R", "I", "M", "E"]
STATE_LABELS = [
    r"$V_S$ (sensibles)",
    r"$V_D$ (dañadas)",
    r"$V_{PI}$ (persist. interm.)",
    r"$V_P$ (persist. estab.)",
    r"$V_R$ (resistentes)",
    r"$I$ (CD8$^+$)",
    r"$M$ (macrófagos)",
    r"$E$ (TMZ efecto)",
]
