"""
Parameters Module
=================
Define y almacena todos los parámetros del modelo LGG-ABM.

Cada parámetro incluye su símbolo LaTeX, unidades y referencia bibliográfica
para facilitar la trazabilidad entre código y manuscrito.
"""

from dataclasses import dataclass, field


@dataclass
class ModelParameters:
    """
    Parámetros del sistema compartimental LGG-ABM.

    Variables de estado:
        y[0] = V_S   Células sensibles
        y[1] = V_D   Células dañadas
        y[2] = V_PI  Persistentes intermedias
        y[3] = V_P   Persistentes estabilizadas
        y[4] = V_R   Células resistentes
        y[5] = I     Linfocitos CD8+
        y[6] = M     Macrófagos / microglía
        y[7] = E     Efecto/concentración normalizada de TMZ
    """

    # ── Crecimiento tumoral ────────────────────────────────────────────────
    rho_1: float = 8.26e-4
    """Tasa de proliferación de células sensibles [día⁻¹].
    Mediana de 7 pacientes LGG: rango [5.7e-4, 12.6e-4]. (Valero 2024, Tabla 1)
    NOTA: El paper usa crecimiento exponencial puro (sin logístico) porque
    la literatura apunta a crecimiento acelerado continuo en LGG no tratado."""

    rho_2: float = 4.35e-3
    """Tasa de proliferación de células resistentes [día⁻¹].
    Mediana de 7 pacientes LGG: rango [1.73e-3, 10.2e-3]. (Valero 2024, Tabla 1)
    Cumple rho_2 > rho_1 (fenotipo más agresivo post-TMZ)."""

    # ── Farmacodinámica TMZ ────────────────────────────────────────────────
    psi: float = 0.390
    """Tasa de daño por TMZ: V_S → V_D [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.190, 0.979]. (Valero 2024, Tabla 1)"""

    alpha_1: float = 0.350
    """Tasa de inducción de persistencia: V_S → V_PI por efecto E [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.220, 0.513]. (Valero 2024, Tabla 1)
    Restricción del paper: alpha_2 < alpha_1 (una dosis genera persistentes
    pero se necesitan varias para generar resistencia total)."""

    alpha_2: float = 0.072
    """Tasa de conversión a resistencia: V_P → V_R bajo reexposición a E [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.040, 0.099]. (Valero 2024, Tabla 1)
    Cumple constraint del paper: alpha_2 < alpha_1."""

    tau: float = 2.89e-3
    """Tasa de eliminación de células dañadas (catástrofe mitótica) [día⁻¹].
    Mediana de 7 pacientes LGG: rango [1.69e-3, 9.64e-3]. (Valero 2024, Tabla 1)"""

    beta: float = 0.1
    """Tasa de reversión espontánea: V_P → V_S en ausencia de fármaco [día⁻¹].
    Valor fijo universal: beta ≈ 0.1 día⁻¹ para TODOS los pacientes.
    Tiempo característico de reversión ~7 días. (Valero 2024, Sec. Métodos)
    Implicación para protocolos: espaciar dosis >7 días permite que
    las persistentes vuelvan a ser sensibles."""

    lam: float = 8.32
    """Tasa de decaimiento de TMZ (lambda) [día⁻¹].
    Cálculo exacto del paper: λ = 24·ln(2)/2 = 8.32 día⁻¹
    (vida media t_1/2 = 2 h exactas). (Valero 2024, Sec. Métodos)"""

    # ── Función de activación f(E) ─────────────────────────────────────────
    a: float = 7.5
    """Amplitud máxima de f(E) [día⁻¹]. (Valero, 2024)"""

    E_c: float = 0.01
    """Punto de inflexión de f(E) [adim]. (Valero, 2024)"""

    sigma_E: float = 0.01
    """Escala de transición de f(E) [adim]. (Valero, 2024)"""

    # ── Inmunidad ──────────────────────────────────────────────────────────
    kappa_S: float = 0.10
    """Tasa de killing inmune sobre V_S [día⁻¹]."""

    kappa_P: float = 0.04
    """Tasa de killing inmune sobre V_P [día⁻¹]. kappa_P < kappa_S."""

    kappa_R: float = 0.02
    """Tasa de killing inmune sobre V_R [día⁻¹]. kappa_R < kappa_P."""

    eta_0: float = 0.1
    """Tasa de activación de CD8 por macrófagos [día⁻¹]."""

    gamma: float = 0.5
    """Sensibilidad inmunosupresora de TMZ [adim]."""

    delta_I: float = 0.05
    """Tasa de pérdida/agotamiento de linfocitos I [día⁻¹]."""

    xi: float = 0.1
    """Eficiencia de activación de macrófagos por señales DAMP/lisis [adim]."""

    delta_M: float = 0.1
    """Tasa de desactivación de macrófagos [día⁻¹]."""

    # ── Fuentes basales (evita extinción espuria) ──────────────────────────
    s_I: float = 0.001
    """Fuente basal de linfocitos CD8+ [adim·día⁻¹]."""

    s_M: float = 0.001
    """Fuente basal de macrófagos [adim·día⁻¹]."""


@dataclass
class InitialConditions:
    """Condiciones iniciales del sistema."""

    V_S:  float = 0.80
    """Fracción inicial de células sensibles."""

    V_D:  float = 0.0
    V_PI: float = 0.0
    V_P:  float = 0.0
    V_R:  float = 0.0

    I: float = 0.05
    """Nivel basal de linfocitos CD8+."""

    M: float = 0.05
    """Nivel basal de macrófagos."""

    E: float = 0.0
    """Concentración inicial de TMZ (0 = sin fármaco al inicio)."""

    def to_list(self) -> list[float]:
        """Devuelve el vector de estado y₀ en el orden del sistema ODE."""
        return [self.V_S, self.V_D, self.V_PI, self.V_P, self.V_R,
                self.I, self.M, self.E]
