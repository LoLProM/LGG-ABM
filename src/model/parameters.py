"""
Parameters Module
=================
Define y almacena todos los parámetros del modelo LGG-ABM v2.0.

Cada parámetro incluye su símbolo LaTeX, unidades y referencia bibliográfica
para facilitar la trazabilidad entre código y manuscrito.

Correcciones v2.0 respecto a v1:
  C1 — Normalización dimensional: v_i = V_i/V_0 (variables adimensionales)
  C2 — Saturación Michaelis-Menten en killing inmune (K_h)
  C3 — Inmunosupresión mediada por el tumor (sigma, K_sigma)
  C4 — e^(-γE) reemplaza (1-γE) para robustez estructural
  C5 — Degradación basal de v_PI (mu_PI)
  C6 — Expansión clonal de CD8+ por antigenicidad tumoral (rho_I, K_T)
  Ref — Fuente correcta: Delobel et al. (2023), no "Valero et al. (2024)"
"""

from dataclasses import dataclass


@dataclass
class ModelParameters:
    """
    Parámetros del sistema compartimental LGG-ABM v2.0.

    Variables de estado (todas normalizadas por V_0 = V_S(0)):
        y[0] = v_S   Células sensibles        — rango [0, ∞)
        y[1] = v_D   Células dañadas          — rango [0, ∞)
        y[2] = v_PI  Persistentes intermedias — rango [0, ∞)
        y[3] = v_P   Persistentes estabilizadas — rango [0, ∞)
        y[4] = v_R   Células resistentes      — rango [0, ∞)
        y[5] = I     Linfocitos CD8+          — rango [0, 1]
        y[6] = M     Macrófagos / microglía   — rango [0, 1]
        y[7] = E     Efecto/concentración normalizada de TMZ — rango [0, 1]
    """

    # ── Crecimiento tumoral ────────────────────────────────────────────────
    rho_1: float = 8.26e-4
    """Tasa de proliferación de células sensibles [día⁻¹].
    Mediana de 7 pacientes LGG: rango [5.7e-4, 12.6e-4].
    Delobel et al. (2023), Tabla 1.
    NOTA: Crecimiento exponencial puro (sin logístico) — Delobel et al. 2023
    descarta término logístico para LGG porque la literatura indica crecimiento
    acelerado continuo y K no es identificable en el rango clínico."""

    rho_2: float = 4.35e-3
    """Tasa de proliferación de células resistentes [día⁻¹].
    Mediana de 7 pacientes LGG: rango [1.73e-3, 10.2e-3].
    Delobel et al. (2023), Tabla 1.
    Restricción: rho_2 > rho_1 (fenotipo más agresivo, transición proneural–mesenquimal)."""

    # ── Farmacodinámica TMZ ────────────────────────────────────────────────
    psi: float = 0.390
    """Tasa de daño alquilante por TMZ: v_S → v_D [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.190, 0.979].
    Delobel et al. (2023), Tabla 1."""

    alpha_1: float = 0.350
    """Tasa de inducción de persistencia: v_S → v_PI por efecto E [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.220, 0.513].
    Delobel et al. (2023), Tabla 1.
    Restricción: alpha_2 < alpha_1 (una dosis genera persistentes
    pero se necesitan varias para generar resistencia total)."""

    alpha_2: float = 0.072
    """Tasa de conversión a resistencia: v_P → v_R bajo reexposición a E [día⁻¹].
    Mediana de 7 pacientes LGG: rango [0.040, 0.099].
    Delobel et al. (2023), Tabla 1.
    Restricción: alpha_2 < alpha_1."""

    tau: float = 2.89e-3
    """Tasa de eliminación de células dañadas (catástrofe mitótica) [día⁻¹].
    Mediana de 7 pacientes LGG: rango [1.69e-3, 9.64e-3].
    Delobel et al. (2023), Tabla 1."""

    beta: float = 0.1
    """Tasa de reversión espontánea: v_P → v_S en ausencia de fármaco [día⁻¹].
    Valor fijo universal: beta ≈ 0.1 día⁻¹ para TODOS los pacientes.
    Tiempo característico de reversión ~7 días.
    Delobel et al. (2023), Sección Métodos.
    Implicación para protocolos: espaciar dosis >7 días (> 1/beta) permite
    que las persistentes vuelvan a ser sensibles (ID14, ID21 óptimas)."""

    lam: float = 8.32
    """Tasa de decaimiento de TMZ (lambda) [día⁻¹].
    Cálculo exacto: λ = 24·ln(2)/2 = 8.32 día⁻¹ (vida media t_1/2 = 2 h).
    Delobel et al. (2023), Sección Métodos."""

    # ── Función de activación f(E) ─────────────────────────────────────────
    a: float = 7.5
    """Amplitud máxima de f(E) [día⁻¹]. (Delobel et al. 2023)"""

    E_c: float = 0.01
    """Punto de inflexión de f(E) [adim]. (Delobel et al. 2023)"""

    sigma_E: float = 0.01
    """Escala de transición de f(E) [adim]. (Delobel et al. 2023)"""

    # ── Inmunidad: killing tumoral con saturación M-M [C2] ────────────────
    kappa_S: float = 0.09
    """Tasa de killing inmune CD8+ sobre v_S (sensibles) [día⁻¹].
    Derivado de Robertson-Tessi et al. (2012): r0/k2 = 0.9/1.2 ≈ 0.75 día⁻¹,
    reescalado a variables normalizadas.
    Rango: [0.05, 0.15] día⁻¹."""

    kappa_P: float = 0.03
    """Tasa de killing inmune CD8+ sobre v_P (persistentes estab.) [día⁻¹].
    kappa_P < kappa_S: las persistentes son quiescentes y menos accesibles
    al sistema inmune (menor presentación antigénica).
    Rango: [0.01, 0.06] día⁻¹."""

    kappa_R: float = 0.01
    """Tasa de killing inmune CD8+ sobre v_R (resistentes) [día⁻¹].
    kappa_R << kappa_S: fenotipo mesenquimal evasivo post-TMZ.
    Robertson-Tessi 2012, Kirschner & Panetta 1998.
    Rango: [0.005, 0.02] día⁻¹."""

    K_h: float = 1.0
    """Constante de saturación Michaelis-Menten del killing inmune [adim]. [C2]
    Reemplaza killing lineal κ·v_i·I por κ·v_i·I/(K_h + v_i).
    K_h = 1.0 en unidades normalizadas (v_i = V_i/V_0).
    Previene divergencia cuando v_T >> δ_I·δ_M/(η_0·ξ·κ_eff) ≈ 6.7.
    Refleja acceso proporcional a la superficie tumoral.
    Robertson-Tessi et al. (2012).
    Rango: [0.5, 2.0] — pendiente de análisis de sensibilidad."""

    # ── Inmunidad: dinámica de linfocitos CD8+ ────────────────────────────
    eta_0: float = 0.10
    """Tasa de activación/reclutamiento de CD8+ por macrófagos [día⁻¹].
    Colapsa la cadena M_E → A_E → E de Robertson-Tessi (2012):
    η₀ ≈ a1·a2/(a1+dA+a2) normalizado ≈ 0.05–0.20 día⁻¹.
    LGG tiene baja antigenicidad → η₀ conservador.
    Robertson-Tessi 2012, Tablas 2-3.
    Rango: [0.05, 0.20] día⁻¹."""

    gamma: float = 0.5
    """Sensibilidad inmunosupresora de TMZ sobre CD8+ [adim]. [C4]
    Factor e^(-γE) (v2.0): reemplaza (1-γE) de v1 para garantizar positividad.
    Siempre positivo, sin discontinuidades en la derivada.
    Justificación: TMZ induce linfopenia grado 3-4 en ~20% pacientes LGG.
    Belcaid et al. (2016); Diefenbach et al. (2023).
    Rango: [0.3, 0.8] — pendiente de calibración experimental."""

    delta_I: float = 0.03
    """Tasa de pérdida/agotamiento de linfocitos CD8+ [día⁻¹].
    Kirschner & Panetta (1998): μ₂ = 0.03 día⁻¹ (vida media ~33 días,
    población total de efectores).
    Rango: [0.03, 0.10] día⁻¹."""

    rho_I: float = 0.01
    """Tasa de expansión clonal de CD8+ por antigenicidad tumoral [día⁻¹]. [C6]
    Término: +ρ_I·v_T·I/(K_T + v_T).
    En gliomas ('tumores fríos'), ρ_I es pequeño pero necesario para
    que la respuesta inmune escale con el tamaño tumoral.
    Basado en Kirschner & Panetta (1998).
    Rango: [0.005, 0.03] día⁻¹."""

    K_T: float = 2.0
    """Constante de saturación de la expansión clonal [adim]. [C6]
    K_T = 2.0 en unidades normalizadas (v_T = V_T/V_0).
    Rango: [1.0, 4.0]."""

    sigma: float = 0.04
    """Tasa de inmunosupresión mediada por el tumor [día⁻¹]. [C3]
    Término: -σ·v_T·I/(K_σ + v_T).
    Captura TGF-β, PD-L1, IDO, IL-10 implícitos.
    Crítico: sin este término el modelo sobrestima la eficacia inmune
    en gliomas (entorno profundamente inmunosupresor).
    Belcaid et al. (2016); Diefenbach et al. (2023).
    Rango: [0.02, 0.08] día⁻¹."""

    K_sigma: float = 0.5
    """Constante de saturación de la inmunosupresión tumoral [adim]. [C3]
    Rango: [0.2, 1.0]."""

    # ── Inmunidad: dinámica de macrófagos / microglía ─────────────────────
    xi: float = 0.10
    """Eficiencia de activación de macrófagos por señales DAMP y lisis [adim].
    Escala la producción de M a partir de células dañadas τ·v_D y
    células lisadas κᵢ·vᵢ·I/(K_h+vᵢ). Gong et al. (2017); Finley et al. (2015).
    Rango: [0.05, 0.20] — pendiente de calibración."""

    delta_M: float = 0.20
    """Tasa de desactivación/muerte de macrófagos activados [día⁻¹].
    Robertson-Tessi (2012): dU = 0.14 día⁻¹ (DCs no licenciadas),
                             dD = 0.50 día⁻¹ (DCs licenciadas).
    Valor adoptado: δ_M = 0.20 día⁻¹ (vida media ~5 días).
    Rango: [0.14, 0.50] día⁻¹."""

    # ── Degradación basal de v_PI [C5] ────────────────────────────────────
    mu_PI: float = 1e-4
    """Tasa de degradación/apoptosis basal de persistentes intermedias [día⁻¹]. [C5]
    Término: -μ_PI·v_PI.
    Previene acumulación espuria bajo dosificación continua cuando f(E) ≈ 0.
    Muerte muy lenta, coherente con quiescencia prolongada.
    Rabé et al. (2020); Oliver et al. (2020).
    Rango: [5e-5, 5e-4] día⁻¹."""

    # ── Fuentes basales (evita extinción espuria de I y M) ────────────────
    s_I: float = 0.001
    """Fuente basal de linfocitos CD8+ en microambiente tumoral [adim·día⁻¹].
    Evita extinción espuria cuando el tumor es muy pequeño al inicio.
    Equilibrio libre de tumor: I* = s_I/δ_I ≈ 0.033."""

    s_M: float = 0.001
    """Fuente basal de macrófagos/microglía en microambiente tumoral [adim·día⁻¹].
    Microglía residente siempre presente en tejido cerebral.
    Equilibrio libre de tumor: M* = s_M/δ_M = 0.005."""


@dataclass
class InitialConditions:
    """
    Condiciones iniciales del sistema v2.0.

    Normalización C1: v_i = V_i/V_0 donde V_0 = V_S(0) es el volumen tumoral
    inicial del paciente [cm³]. Con esta definición, v_S(0) = 1 siempre.
    """

    v_S:  float = 1.0
    """Fracción inicial de células sensibles (normalizada a 1 por definición de V_0)."""

    v_D:  float = 0.0
    v_PI: float = 0.0
    v_P:  float = 0.0
    v_R:  float = 0.0

    I: float = 0.05
    """Nivel basal de linfocitos CD8+ (ligeramente por encima de I* = 0.033)."""

    M: float = 0.05
    """Nivel basal de macrófagos."""

    E: float = 0.0
    """Concentración inicial de TMZ (0 = sin fármaco al inicio)."""

    def to_list(self) -> list[float]:
        """Devuelve el vector de estado y₀ en el orden del sistema ODE."""
        return [self.v_S, self.v_D, self.v_PI, self.v_P, self.v_R,
                self.I, self.M, self.E]
