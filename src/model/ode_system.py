"""
ODE System — LGG-ABM v2.0
==========================
Implementación del sistema compartimental de 8 ecuaciones diferenciales.

Correspondencia directa con la formulación matemática del manuscrito,
Sección "Sistema de ecuaciones diferenciales — v2.0".

Índices del vector de estado y:
    0 → v_S   células sensibles          [0, ∞)
    1 → v_D   células dañadas            [0, ∞)
    2 → v_PI  persistentes intermedias   [0, ∞)
    3 → v_P   persistentes estabilizadas [0, ∞)
    4 → v_R   células resistentes        [0, ∞)
    5 → I     linfocitos CD8+            [0, 1]
    6 → M     macrófagos / microglía     [0, 1]
    7 → E     efecto/concentración norm. de TMZ [0, 1]

Correcciones v2.0 implementadas:
  C1 — Normalización: v_i = V_i/V_0, rango [0,∞) en lugar de [0,1]
  C2 — Killing M-M: κ·v_i·I → κ·v_i·I/(K_h + v_i)
  C3 — Inmunosupresión tumoral: −σ·v_T·I/(K_σ + v_T) en dI/dt
  C4 — e^(−γE) reemplaza (1−γE) en dI/dt
  C5 — Degradación basal: −μ_PI·v_PI en dv_PI/dt
  C6 — Expansión clonal: +ρ_I·v_T·I/(K_T + v_T) en dI/dt
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .parameters import ModelParameters


# ── Función de activación f(E) ────────────────────────────────────────────────

def f_activation(E: float, p: ModelParameters) -> float:
    """
    Función sigmoidea invertida que controla la estabilización v_PI → v_P.

        f(E) = a · (1 − tanh((E − E_c) / σ_E))

    - E alto (≫ 0.01) → f(E) ≈ 0  : bloqueo durante la dosis.
    - E bajo (≪ 0.01) → f(E) ≈ 2a : estabilización máxima tras el descanso.

    Parameters
    ----------
    E : efecto/concentración normalizado de TMZ ∈ [0, 1]
    p : instancia de ModelParameters
    """
    return p.a * (1.0 - np.tanh((E - p.E_c) / p.sigma_E))


# ── Sistema de ODEs v2.0 ──────────────────────────────────────────────────────

def lgg_abm_ode(
    _t: float,
    y: ArrayLike,
    p: ModelParameters,
) -> list[float]:
    """
    Sistema de 8 EDOs del modelo LGG-ABM v2.0.

    DOSIFICACIÓN: Las dosis de TMZ se modelan como saltos discretos en E,
    NO como términos continuos aquí. El manejo se hace externamente en
    run_simulation() mediante integración por tramos:
        E(t_{T,i}) = E(t_{T,i}⁻) + E_0   [Delobel et al. 2023]

    Usar solver implícito obligatoriamente (sistema extremadamente rígido,
    ratio escala temporal ~10 000:1):

        sol = solve_ivp(
            fun=lambda t, y: lgg_abm_ode(t, y, params),
            t_span=(t_start, t_next_dose),
            y0=y0,
            method='BDF',   # o 'Radau' — ambos válidos
            rtol=1e-8,
            atol=1e-10,
        )

    Parameters
    ----------
    t  : tiempo actual [días]
    y  : vector de estado [v_S, v_D, v_PI, v_P, v_R, I, M, E]
    p  : parámetros del modelo (ModelParameters)

    Returns
    -------
    dy/dt como lista de 8 floats.
    """
    # ── Desestructurar vector de estado ───────────────────────────────────
    v_S, v_D, v_PI, v_P, v_R, I, M, E = y  # noqa: N806

    # Garantizar no-negatividad (importante para solver stiff)
    # v_i ∈ [0, ∞) — sin cota superior por la normalización C1
    v_S  = max(v_S,  0.0)
    v_D  = max(v_D,  0.0)
    v_PI = max(v_PI, 0.0)
    v_P  = max(v_P,  0.0)
    v_R  = max(v_R,  0.0)
    I    = max(I,    0.0)
    M    = max(M,    0.0)
    E    = max(min(E, 1.0), 0.0)  # E ∈ [0, 1]

    # ── Variables auxiliares ──────────────────────────────────────────────
    fE  = f_activation(E, p)            # f(E): función de activación

    # Volumen tumoral total normalizado (variable derivada)
    v_T = v_S + v_D + v_PI + v_P + v_R

    # Killing Michaelis-Menten por compartimento [C2]
    kill_S = p.kappa_S * v_S * I / (p.K_h + v_S)
    kill_P = p.kappa_P * v_P * I / (p.K_h + v_P)
    kill_R = p.kappa_R * v_R * I / (p.K_h + v_R)

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (1): dv_S/dt
    # = ρ₁·v_S                   (A) proliferación exponencial
    # − (ψ + α₁)·v_S·E           (B) daño TMZ + inducción persistencia
    # − κ_S·v_S·I/(K_h + v_S)    (C) killing CD8+ saturado [C2]
    # + β·v_P                     (D) reversión de persistentes
    # ══════════════════════════════════════════════════════════════════════
    dv_S = (
          p.rho_1 * v_S                        # (A)
        - (p.psi + p.alpha_1) * v_S * E        # (B)
        - kill_S                                # (C) [C2]
        + p.beta * v_P                          # (D)
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (2): dv_D/dt
    # = ψ·v_S·E     entrada desde sensibles dañados por TMZ
    # − τ·v_D       eliminación por catástrofe mitótica
    # (sin cambios respecto a v1)
    # ══════════════════════════════════════════════════════════════════════
    dv_D = (
          p.psi * v_S * E    # entrada desde v_S
        - p.tau * v_D        # eliminación
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (3): dv_PI/dt
    # = α₁·v_S·E      inducción rápida bajo exposición a TMZ
    # − v_PI·f(E)     estabilización → v_P (bloqueada con E alto)
    # − μ_PI·v_PI     degradación/apoptosis basal [C5]
    # ══════════════════════════════════════════════════════════════════════
    dv_PI = (
          p.alpha_1 * v_S * E   # entrada desde v_S
        - v_PI * fE              # salida → v_P
        - p.mu_PI * v_PI         # degradación basal [C5]
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (4): dv_P/dt
    # = v_PI·f(E)                   flujo desde persistentes intermedias
    # − α₂·v_P·E                    conversión a resistentes (reexposición)
    # − β·v_P                       reversión espontánea → v_S
    # − κ_P·v_P·I/(K_h + v_P)      killing inmune saturado [C2]
    # ══════════════════════════════════════════════════════════════════════
    dv_P = (
          v_PI * fE                  # entrada desde v_PI
        - p.alpha_2 * v_P * E        # conversión → v_R
        - p.beta    * v_P            # reversión → v_S
        - kill_P                     # killing inmune [C2]
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (5): dv_R/dt
    # = ρ₂·v_R                      proliferación exponencial (ρ₂ > ρ₁)
    # + α₂·v_P·E                    ganancia desde persistentes re-expuestas
    # − κ_R·v_R·I/(K_h + v_R)      killing inmune saturado [C2]
    # ══════════════════════════════════════════════════════════════════════
    dv_R = (
          p.rho_2 * v_R              # exponencial
        + p.alpha_2 * v_P * E        # ganancia desde v_P
        - kill_R                     # killing inmune [C2]
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (6): dI/dt
    # = s_I                              fuente basal de CD8+
    # + η₀·e^(−γE)·M                    activación por M, suprimida por TMZ [C4]
    # + ρ_I·v_T·I/(K_T + v_T)          expansión clonal [C6]
    # − σ·v_T·I/(K_σ + v_T)            inmunosupresión tumoral [C3]
    # − δ_I·I                           pérdida / agotamiento
    # ══════════════════════════════════════════════════════════════════════
    dI = (
          p.s_I
        + p.eta_0 * np.exp(-p.gamma * E) * M              # [C4]
        + p.rho_I * v_T * I / (p.K_T + v_T)               # [C6]
        - p.sigma  * v_T * I / (p.K_sigma + v_T)           # [C3]
        - p.delta_I * I
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (7): dM/dt
    # = s_M                              fuente basal (microglía residente)
    # + ξ·[τ·v_D                         señal DAMP (catástrofe mitótica)
    #      + κ_S·v_S·I/(K_h+v_S)        + lisis de sensibles [C2]
    #      + κ_P·v_P·I/(K_h+v_P)        + lisis de persistentes [C2]
    #      + κ_R·v_R·I/(K_h+v_R)]       + lisis de resistentes [C2]
    # − δ_M·M                            desactivación
    # ══════════════════════════════════════════════════════════════════════
    damp_signal = (
          p.tau * v_D    # DAMPs por catástrofe mitótica
        + kill_S          # lisis de sensibles
        + kill_P          # lisis de persistentes
        + kill_R          # lisis de resistentes
    )
    dM = (
          p.s_M
        + p.xi * damp_signal
        - p.delta_M * M
    )

    # ══════════════════════════════════════════════════════════════════════
    # Ecuación (8): dE/dt  (sin cambios respecto a v1)
    # = −λ·E   decaimiento exponencial puro
    #
    # Saltos discretos de dosis (implementados externamente):
    #   E(t_{T,i}) = E(t_{T,i}⁻) + E_0
    # con E_0 = 1.0 (dosis plena) ó E_0 = 0.5 (Stupp concomitante).
    # λ = 8.32 día⁻¹  (t_1/2 ≈ 2 h)
    # ══════════════════════════════════════════════════════════════════════
    dE = -p.lam * E

    return [dv_S, dv_D, dv_PI, dv_P, dv_R, dI, dM, dE]


# ── Nombres para graficación ───────────────────────────────────────────────────

STATE_NAMES = ["v_S", "v_D", "v_PI", "v_P", "v_R", "I", "M", "E"]

STATE_LABELS = [
    r"$v_S$ (sensibles)",
    r"$v_D$ (dañadas)",
    r"$v_{PI}$ (persist. interm.)",
    r"$v_P$ (persist. estab.)",
    r"$v_R$ (resistentes)",
    r"$I$ (CD8$^+$)",
    r"$M$ (macrófagos)",
    r"$E$ (TMZ efecto)",
]
