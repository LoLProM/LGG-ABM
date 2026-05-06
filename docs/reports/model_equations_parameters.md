# LGG-ABM: Formulación Matemática y Calibración de Parámetros — v2.0

> **Versión:** 2.0 — Marzo 2026
> **Autor:** Mauricio Sunde Jiménez
> **Base:** Delobel et al. (2023) + Extensión inmunológica (Kirschner & Panetta 1998; Robertson-Tessi et al. 2012)
> **Cambios respecto a v1:** Correcciones C1–C6 (ver §6)

---

## 1. Variables de Estado

Sea $V_0 = V_S(0)$ el volumen tumoral inicial del paciente (cm³). Se definen las
variables normalizadas $v_i(t) = V_i(t)/V_0 \in [0,\infty)$.

| Símbolo | Descripción | Rango |
|---|---|---|
| $v_S(t)$ | Volumen normalizado — células sensibles a TMZ | $[0,\infty)$ |
| $v_D(t)$ | Volumen normalizado — células dañadas (catástrofe mitótica) | $[0,\infty)$ |
| $v_{PI}(t)$ | Volumen normalizado — persistentes intermedias | $[0,\infty)$ |
| $v_P(t)$ | Volumen normalizado — persistentes estabilizadas (reversibles) | $[0,\infty)$ |
| $v_R(t)$ | Volumen normalizado — células resistentes (irreversibles) | $[0,\infty)$ |
| $I(t)$ | Linfocitos CD8⁺ citotóxicos efectores (normalizado) | $[0,1]$ |
| $M(t)$ | Macrófagos / microglía activados (normalizado) | $[0,1]$ |
| $E(t)$ | Efecto/concentración normalizada de TMZ | $[0,1]$ |

> **C1** — La normalización $v_i = V_i/V_0$ resuelve la inconsistencia dimensional de v1:
> ahora todos los términos de $dM/dt$ tienen unidades de día⁻¹.

**Variable derivada:**
$$v_T(t) = v_S + v_D + v_{PI} + v_P + v_R \quad \text{(volumen tumoral total normalizado)}$$

---

## 2. Sistema de Ecuaciones Diferenciales — v2.0

### 2.1 Células sensibles

$$\frac{dv_S}{dt} = \underbrace{\rho_1 v_S}_{\text{(A) proliferación}} - \underbrace{(\psi + \alpha_1) v_S E}_{\text{(B) daño + persistencia TMZ}} - \underbrace{\frac{\kappa_S v_S I}{K_h + v_S}}_{\text{(C) killing CD8}^+\text{ [C2]}} + \underbrace{\beta v_P}_{\text{(D) reversión}}$$

- **(A)** Crecimiento exponencial puro — Delobel et al. (2023) descarta logístico para LGG.
- **(B)** $\psi$: daño alquilante → catástrofe mitótica; $\alpha_1$: inducción epigenética de persistencia.
- **(C)** **[C2]** Killing por contacto CD8⁺–tumor con saturación Michaelis-Menten ($K_h=1$). Previene divergencia cuando $v_T \gtrsim 6.7$.
- **(D)** Reversión espontánea de persistentes cuando $E \to 0$.

### 2.2 Células dañadas

$$\frac{dv_D}{dt} = \psi v_S E - \tau v_D$$

Sin cambios respecto a v1. Clearance por catástrofe mitótica; genera señales DAMP para $dM/dt$.

### 2.3 Persistentes intermedias

$$\frac{dv_{PI}}{dt} = \alpha_1 v_S E - v_{PI} f(E) - \underbrace{\mu_{PI} v_{PI}}_{\text{[C5] degradación basal}}$$

- **[C5]** $\mu_{PI} = 10^{-4}$ día⁻¹: apoptosis basal en quiescencia. Previene acumulación espuria bajo dosificación continua.

### 2.4 Persistentes estabilizadas

$$\frac{dv_P}{dt} = v_{PI} f(E) - \alpha_2 v_P E - \beta v_P - \underbrace{\frac{\kappa_P v_P I}{K_h + v_P}}_{\text{[C2] killing saturado}}$$

### 2.5 Células resistentes

$$\frac{dv_R}{dt} = \rho_2 v_R + \alpha_2 v_P E - \underbrace{\frac{\kappa_R v_R I}{K_h + v_R}}_{\text{[C2] killing saturado}}$$

### 2.6 Linfocitos CD8⁺ citotóxicos

$$\frac{dI}{dt} = s_I + \underbrace{\eta_0 e^{-\gamma E} M}_{\text{activación [C4]}} + \underbrace{\frac{\rho_I v_T I}{K_T + v_T}}_{\text{expansión clonal [C6]}} - \underbrace{\frac{\sigma v_T I}{K_\sigma + v_T}}_{\text{inmunosup. tumoral [C3]}} - \delta_I I$$

- **[C4]** $e^{-\gamma E}$ reemplaza $(1-\gamma E)$: siempre positivo, sin discontinuidades.
- **[C6]** Expansión clonal por reconocimiento antigénico. En gliomas ("tumores fríos"), $\rho_I = 0.01$ día⁻¹ es pequeño pero necesario.
- **[C3]** Inmunosupresión tumoral (TGF-β, PD-L1, IDO implícitos). Sin este término el modelo sobrestima la eficacia inmune.

### 2.7 Macrófagos / microglía

$$\frac{dM}{dt} = s_M + \xi\!\left[\tau v_D + \frac{\kappa_S v_S I}{K_h+v_S} + \frac{\kappa_P v_P I}{K_h+v_P} + \frac{\kappa_R v_R I}{K_h+v_R}\right] - \delta_M M$$

- **[C1]** Dimensionalmente consistente: todos los términos en día⁻¹.
- **[C2]** Términos de killing saturados, consistentes con ecuaciones tumorales.

### 2.8 Efecto normalizado de TMZ

$$\frac{dE}{dt} = -\lambda E, \qquad E(t_{T,i}) = E(t_{T,i}^-) + E_0$$

Sin cambios. $\lambda = 8.32$ día⁻¹ ($t_{1/2} \approx 2$ h). $E_0 = 1.0$ (dosis plena) o $E_0 = 0.5$ (Stupp).

---

## 3. Función de Activación $f(E)$

$$\boxed{f(E) = 7.5\left(1 - \tanh\!\left(\frac{E - 0.01}{0.01}\right)\right)}$$

| $E$ | $f(E)$ | Efecto biológico |
|---|---|---|
| $E \gg 0.01$ | $\approx 0$ | Bloqueo total: $v_{PI}$ no puede estabilizarse durante la dosis |
| $E \ll 0.01$ | $\approx 15$ | Tránsito máximo: $v_{PI} \to v_P$ tras el período de descanso |

---

## 4. Parámetros — Tabla Completa

### 4.1 Parámetros tumorales — Delobel et al. (2023), Tabla 1

> **Corrección bibliográfica:** La fuente correcta es **Delobel et al. (2023)**, no "Valero et al. (2024)" (publicación no indexada).

| Símbolo | Valor | Rango (7 pac.) | Descripción |
|---|---|---|---|
| $\rho_1$ | $8.26 \times 10^{-4}$ día⁻¹ | $[5.7, 12.6] \times 10^{-4}$ | Proliferación de células sensibles |
| $\rho_2$ | $4.35 \times 10^{-3}$ día⁻¹ | $[1.73, 10.2] \times 10^{-3}$ | Proliferación de resistentes ($\rho_2>\rho_1$) |
| $\psi$ | $3.90 \times 10^{-1}$ día⁻¹ | $[0.190, 0.979]$ | Daño alquilante de TMZ |
| $\alpha_1$ | $3.50 \times 10^{-1}$ día⁻¹ | $[0.220, 0.513]$ | Inducción de persistencia por TMZ |
| $\alpha_2$ | $7.20 \times 10^{-2}$ día⁻¹ | $[0.040, 0.099]$ | Conversión a resistentes ($\alpha_2<\alpha_1$) |
| $\tau$ | $2.89 \times 10^{-3}$ día⁻¹ | $[1.69, 9.64] \times 10^{-3}$ | Clearance de células dañadas |
| $\beta$ | $1.0 \times 10^{-1}$ día⁻¹ | Fijo (universal) | Reversión $v_P \to v_S$ (~7 días) |
| $\lambda$ | $8.32$ día⁻¹ | $24\ln2/2$ | Decaimiento de TMZ ($t_{1/2} \approx 2$ h) |

### 4.2 Función de activación — Delobel et al. (2023)

| Símbolo | Valor | Descripción |
|---|---|---|
| $a$ | $7.5$ | Amplitud máxima de $f(E)$ |
| $E_c$ | $0.01$ | Punto de inflexión |
| $\sigma_E$ | $0.01$ | Anchura de la transición |

### 4.3 Parámetros inmunológicos — v2.0

| Símbolo | Valor | Rango | Fuente | Descripción |
|---|---|---|---|---|
| $\kappa_S$ | $0.09$ día⁻¹ | $[0.05, 0.15]$ | Robertson-Tessi 2012 | Killing de $v_S$ por CD8⁺ |
| $\kappa_P$ | $0.03$ día⁻¹ | $[0.01, 0.06]$ | Estimado | Killing de $v_P$ (quiescencia) |
| $\kappa_R$ | $0.01$ día⁻¹ | $[0.005, 0.02]$ | Estimado | Killing de $v_R$ (evasivo) |
| $K_h$ | $1.0$ (adim.) | $[0.5, 2.0]$ | **Nuevo — C2** | Saturación M-M del killing |
| $\eta_0$ | $0.10$ día⁻¹ | $[0.05, 0.20]$ | Robertson-Tessi 2012 | Activación CD8⁺ por $M$ |
| $\gamma$ | $0.50$ | $[0.30, 0.80]$ | Belcaid 2016 | Inmunosupresión de TMZ |
| $\delta_I$ | $0.03$ día⁻¹ | $[0.03, 0.10]$ | Kirschner 1998 | Muerte de efectores CD8⁺ |
| $\rho_I$ | $0.01$ día⁻¹ | $[0.005, 0.03]$ | **Nuevo — C6** | Expansión clonal |
| $K_T$ | $2.0$ (adim.) | $[1.0, 4.0]$ | **Nuevo — C6** | Saturación de expansión clonal |
| $\sigma$ | $0.04$ día⁻¹ | $[0.02, 0.08]$ | **Nuevo — C3** | Inmunosupresión tumoral |
| $K_\sigma$ | $0.5$ (adim.) | $[0.2, 1.0]$ | **Nuevo — C3** | Saturación de inmunosupresión |
| $\xi$ | $0.10$ (adim.) | $[0.05, 0.20]$ | Gong 2017 | Reclutamiento $M$ por DAMP |
| $\delta_M$ | $0.20$ día⁻¹ | $[0.14, 0.50]$ | Robertson-Tessi 2012 | Turnover de macrófagos |
| $\mu_{PI}$ | $10^{-4}$ día⁻¹ | $[5\times10^{-5}, 5\times10^{-4}]$ | **Nuevo — C5** | Degradación basal de $v_{PI}$ |
| $s_I$ | $10^{-3}$ día⁻¹ | — | Estimado | Fuente basal de CD8⁺ |
| $s_M$ | $10^{-3}$ día⁻¹ | — | Estimado | Microglía residente |

### 4.4 Condiciones iniciales

$$v_S(0) = 1, \quad v_D(0) = v_{PI}(0) = v_P(0) = v_R(0) = 0, \quad E(0) = 0, \quad I(0) = 0.05, \quad M(0) = 0.05$$

---

## 5. Análisis de Equilibrios

### Equilibrio libre de tumor

$$I^* = \frac{s_I}{\delta_I} = \frac{0.001}{0.03} \approx 0.033, \qquad M^* = \frac{s_M}{\delta_M} = \frac{0.001}{0.20} = 0.005$$

$I(0) = 0.05 > I^* = 0.033$: la condición inicial supera el equilibrio basal (microambiente ligeramente activado).

### Condición de eliminación tumoral

$$\frac{\kappa_S I^*}{K_h} > \rho_1 \implies \frac{0.09 \times 0.033}{1.0} = 0.003 \text{ día}^{-1} > 8.26\times10^{-4} \text{ día}^{-1} \checkmark$$

La condición se cumple marginalmente: el sistema inmune puede *retrasar* (no eliminar) el tumor, consistente con la historia natural del LGG y la necesidad de TMZ.

---

## 6. Correcciones v1 → v2

| Corrección | Problema en v1 | Solución en v2 |
|---|---|---|
| **C1** — Normalización | $dM/dt$ mezclaba unidades cm³/día con día⁻¹ | $v_i = V_i/V_0$ → todo adimensional |
| **C2** — Saturación M-M | $\kappa v_i I$ produce blow-up para $v_T \gtrsim 6.7$ | $\kappa v_i I/(K_h + v_i)$, $K_h=1$ |
| **C3** — Inmunosup. tumoral | Sin supresión → eficacia inmune sobrestimada | $-\sigma v_T I/(K_\sigma + v_T)$ |
| **C4** — Robustez estructural | $(1-\gamma E)$ negativo si $E > 1/\gamma$ | $e^{-\gamma E}$ (siempre positivo) |
| **C5** — Degradación basal $v_{PI}$ | $v_{PI}$ acumulación espuria bajo dosis continua | $-\mu_{PI} v_{PI}$, $\mu_{PI}=10^{-4}$ día⁻¹ |
| **C6** — Expansión clonal | Respuesta inmune no escala con el tumor | $+\rho_I v_T I/(K_T + v_T)$ |
| **Ref** — Bibliografía | "Valero et al. 2024" no indexado | **Delobel et al. (2023)** |

---

## 7. Protocolos de Dosificación Implementados

### C28 (estándar clínico)
TMZ oral diaria durante 5 días consecutivos + 23 días de descanso.

$$\{t_{T,i}\} = \{0,1,2,3,4,\; 28,29,30,31,32,\; 56,\ldots\}$$

### ID (dosis individual espaciada)
Dosis únicas separadas uniformemente cada $\Delta t$ días.

$$\{t_{T,i}\} = \{0,\; \Delta t,\; 2\Delta t,\; \ldots,\; (N-1)\Delta t\}$$

| Protocolo | $\Delta t$ | Observación |
|---|---|---|
| ID7 | 7 días | Límite inferior ($= 1/\beta$) |
| ID14 | 14 días | Recomendado (Delobel et al. 2023) |
| ID21 | 21 días | Recomendado (Delobel et al. 2023) |
| ID28 | 28 días | Riesgo pérdida de control |
| ID35+ | >35 días | Descartado |

**Condición de seguridad:** $\Delta t > 1/\beta = 7$ días para permitir reversión de persistentes.

---

## 8. Notas de Implementación Numérica

El sistema es **extremadamente rígido** (ratio escala temporal ~10 000:1).
Usar solver implícito obligatoriamente:

- **Python:** `scipy.integrate.solve_ivp(method='BDF', rtol=1e-8, atol=1e-10)`
- **MATLAB:** `ode15s` o `ode23s` — evitar `ode45`

---

## 9. Referencias

| Cita | Contribución al modelo |
|---|---|
| **Delobel et al. (2023)** | Modelo base ODE, parámetros tumorales, 7 pacientes LGG, protocolo C28 e ID |
| **Kirschner & Panetta (1998)** | $\delta_I = 0.03$ día⁻¹, marco tumor–inmunidad, expansión clonal |
| **Robertson-Tessi et al. (2012)** | $\kappa_S$, $\eta_0$, $\delta_M$, saturación killing, supresión TGF-β |
| **Belcaid et al. (2016)** | Inmunosupresión TMZ sobre CD8⁺ ($\gamma$), inmunosupresión tumoral ($\sigma$) |
| **Diefenbach et al. (2023)** | Reducción CD8⁺ bajo TMZ en GBM — justifica $\gamma$ y $\sigma$ |
| **Gong et al. (2017)** | Reclutamiento macrófagos por DAMPs — justifica $\xi$ |
| **Finley et al. (2015)** | Señalización DAMP en microambiente tumoral |
| **Rabé et al. (2020)** | Apoptosis basal en células latentes — justifica $\mu_{PI}$ |
| **Oliver et al. (2020)** | Dinámica de células persistentes — justifica $\mu_{PI}$ |
