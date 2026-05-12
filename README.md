# LGG-ABM: Simulador Multiescala de Glioma de Bajo Grado bajo Tratamiento con Temozolomida

> **Simulador computacional multiescala** que integra un modelo compartimental ODE de dinámica
> tumor–inmune–fármaco, un modelo basado en agentes para generación de cohortes virtuales de
> pacientes, y simulación espacial con PhysiCell/BioFVM.
>
> Tesis de Licenciatura/Maestría — Mauricio Sunde Jiménez

---

## Tabla de Contenidos

1. [Origen y Contexto Científico](#1-origen-y-contexto-científico)
2. [Objetivos de la Tesis](#2-objetivos-de-la-tesis)
3. [Arquitectura General del Proyecto](#3-arquitectura-general-del-proyecto)
4. [Bloque 1 — Modelo Matemático (ODE)](#4-bloque-1--modelo-matemático-ode)
   - [parameters.py](#41-modelparameterspy--el-vector-de-parámetros-del-paciente)
   - [ode_system.py](#42-modelode_systempy--las-8-ecuaciones-diferenciales)
   - [main.py](#43-mainpy--simular-un-paciente-individual)
5. [Bloque 2 — Infraestructura ABM](#5-bloque-2--infraestructura-abm)
   - [agents.py](#51-modelagentspy)
   - [scheduler.py](#52-modelschedulerpy)
   - [environment.py](#53-modelenvironmentpy)
6. [Bloque 3 — Cohorte Virtual (ABM)](#6-bloque-3--cohorte-virtual-abm)
   - [generator.py](#61-cohortgeneratorpy--latin-hypercube-sampling)
   - [patient.py](#62-cohortpatientpy--el-agente-paciente)
   - [outcomes.py](#63-cohortoutcomespy--clasificación-clínica)
   - [analysis.py](#64-cohortanalysispy--las-5-figuras-de-análisis)
7. [Bloque 4 — Integración PhysiCell](#7-bloque-4--integración-physicell)
   - [mapper.py](#71-physicellmapperpy--puente-de-unidades)
   - [xml_writer.py](#72-physicellxml_writerpy--generador-de-xml)
   - [runner.py](#73-physicellrunnerpy--ejecución-y-lectura)
   - [comparator.py](#74-physicellcomparatorpy--validación-cruzada)
8. [Bloque 5 — Código C++ de PhysiCell](#8-bloque-5--código-c-de-physicell)
9. [Flujo Completo de una Ejecución](#9-flujo-completo-de-una-ejecución)
10. [Instalación y Requisitos](#10-instalación-y-requisitos)
11. [Comandos de Uso](#11-comandos-de-uso)
12. [Referencias Bibliográficas](#12-referencias-bibliográficas)

---

## 1. Origen y Contexto Científico

### El núcleo: Delobel et al. (2023)

El simulador está construido sobre un artículo científico específico:

> **Delobel, P. et al. (2023).** *"Individual dosing of temozolomide in low-grade glioma patients
> based on a mathematical model of drug resistance"*.
> Calibrado sobre **7 pacientes reales con LGG**, propone el sistema de 5+1+1+1 compartimentos
> (células sensibles, dañadas, persistentes, resistentes, TMZ) y los protocolos C28 e ID.

Lo que Delobel et al. aporta directamente al código:
- El mecanismo de **persistencia epigenética** (células que evaden el TMZ sin mutación permanente)
- La función sigmoidea `f(E)` para el switching entre persistencia y resistencia
- Los 8 parámetros tumorales calibrados con datos clínicos reales (Tabla 1)
- Los protocolos ID14 e ID21 como los más eficientes

### Las extensiones originales de esta tesis

Delobel et al. (2023) **no tiene módulo inmune ni resolución espacial**. Esta tesis lo extiende en 3 capas:

| Capa | Qué añade | Fuentes |
|------|-----------|---------|
| 1. Inmunología | CD8⁺, macrófagos, killing M-M, inmunosupresión tumoral | Robertson-Tessi (2012), Kirschner & Panetta (1998), Belcaid (2016) |
| 2. ABM cohorte | Latin Hypercube Sampling → N=500 pacientes virtuales | Farmacología cuantitativa de sistemas (QSP) |
| 3. PhysiCell | Difusión espacial de TMZ, quimiotaxis CD8⁺ | Ghaffarizadeh et al. (2018) |

### Árbol genealógico del modelo

```
Kirschner & Panetta (1998)          Robertson-Tessi et al. (2012)
  Tumor-inmune-drug ODE               CD8+, DCs, killing saturado
  δ_I = 0.03 día⁻¹                   κ_S, η_0, δ_M, saturación
         │                                      │
         └──────────────┬───────────────────────┘
                        │
              Belcaid et al. (2016)    Gong et al. (2017)
              TMZ → linfopenia CD8+    DAMPs → macrófagos
              γ, σ (inmunosupresión)   ξ (reclutamiento)
                        │
                        ├── Rabé et al. (2020) → μ_PI (apoptosis latentes)
                        │
                        ▼
             Delobel et al. (2023)   ← NÚCLEO
             5 compartimentos tumorales
             Calibrado: 7 pacientes LGG reales
             Parámetros ρ₁,ρ₂,ψ,α₁,α₂,τ,β,λ
                        │
                        ▼
            ┌───────────────────────────┐
            │  ESTA TESIS — LGG-ABM v2.0│
            │  + Módulo inmune completo  │
            │  + ABM: cohorte virtual    │
            │  + PhysiCell espacial      │
            │  + Optimización de dosis   │
            └───────────────────────────┘
```

---

## 2. Objetivos de la Tesis

### Objetivo General

> Desarrollar un simulador computacional multiescala del glioma de bajo grado bajo tratamiento
> con temozolomida que integre: (i) un modelo compartimental ODE de dinámica tumor–inmune–fármaco
> (*Delobel et al., 2023*), (ii) un modelo basado en agentes para la generación de cohortes
> virtuales de pacientes heterogéneos, y (iii) simulación espacial con PhysiCell para validación
> a nivel celular; con el fin de identificar estrategias de dosificación que minimicen la carga
> tumoral y maximicen el tiempo hasta progresión.

### Objetivos Específicos

**OE1 — Modelo base**
Implementar y extender el sistema de 8 EDOs de Delobel et al. (2023) añadiendo dinámica inmune
completa (CD8⁺, macrófagos) con saturación Michaelis-Menten e inmunosupresión tumoral.

**OE2 — Cohorte virtual (ABM)**
Diseñar un ABM donde cada agente representa un paciente virtual. Usar Latin Hypercube Sampling
sobre los rangos de Delobel et al. (2023) para generar cohortes de N=500 pacientes y cuantificar
la heterogeneidad interpaciente en la respuesta al TMZ.

**OE3 — Análisis poblacional**
Aplicar análisis de sensibilidad (índices de Sobol), clustering de fenotipos (k-means) y curvas
de Kaplan-Meier virtuales para identificar subgrupos de pacientes y parámetros biológicos dominantes.

**OE4 — Simulación espacial (PhysiCell)**
Para los fenotipos representativos, ejecutar simulaciones con PhysiCell/BioFVM que modelen la
difusión espacial del TMZ y la quimiotaxis CD8⁺, cuantificando con RMSE la convergencia con el
modelo ODE.

**OE5 — Optimización de esquema de dosis**
Formular y resolver el problema de optimización del protocolo TMZ minimizando la carga tumoral
final sujeto a restricciones de toxicidad acumulada.

---

## 3. Arquitectura General del Proyecto

```
LGG-ABM/src/
│
├── model/              ← El núcleo matemático (Delobel et al. 2023)
│   ├── parameters.py      Parámetros biológicos (25 params + rangos + citas)
│   ├── ode_system.py      Las 8 ecuaciones diferenciales
│   ├── agents.py          Protocolo base de agente (BaseAgent)
│   ├── scheduler.py       Planificador de activación de agentes
│   └── environment.py     Orquestador de la cohorte virtual
│
├── cohort/             ← ABM como generador de cohortes virtuales
│   ├── __init__.py
│   ├── patient.py         VirtualPatient: el agente-paciente
│   ├── generator.py       CohortGenerator: LHS + filtro fisiológico
│   ├── outcomes.py        Clasificación clínica + métricas
│   └── analysis.py        5 figuras de análisis poblacional
│
├── physicell/          ← Segundo nivel de resolución espacial
│   ├── __init__.py
│   ├── mapper.py          Conversión unidades ODE→PhysiCell (día⁻¹→min⁻¹)
│   ├── xml_writer.py      Genera PhysiCell_settings.xml por paciente
│   ├── runner.py          Compila, ejecuta PhysiCell, lee output CSV
│   └── comparator.py      Compara ODE vs PhysiCell (RMSE normalizado)
│
├── analysis/
│   └── metrics.py         Estadísticos básicos (mean, std, summary)
│
├── visualization/
│   └── plots.py           Gráficas de trayectorias ODE
│
├── utils/
│   └── config.py          Carga/guarda YAML de configuración
│
├── main.py             ← Entry point: simular UN paciente
├── main_cohort.py      ← Entry point: simular la COHORTE entera
└── main_physicell.py   ← Entry point: pipeline PhysiCell completo
```

```
PhysiCell/user_projects/lgg_tmz/
├── custom_modules/
│   ├── lgg_tmz.h          Declaraciones C++
│   └── lgg_tmz.cpp        Lógica celular: TMZ killing, S→R switching, CD8+
├── main.cpp               Bucle principal de simulación PhysiCell
├── main_lgg_tmz.cpp       Idem (copia de referencia)
└── Makefile               Compilación del proyecto
```

---

## 4. Bloque 1 — Modelo Matemático (ODE)

### 4.1 `model/parameters.py` — El vector de parámetros del paciente

Define **dos dataclasses** con toda la información necesaria para simular un paciente.

#### `ModelParameters` — 25 parámetros en 5 grupos

**Grupo 1: Crecimiento tumoral**

| Parámetro | Valor base | Rango | Significado biológico |
|-----------|-----------|-------|-----------------------|
| `rho_1` | 8.26e-4 día⁻¹ | [5.7e-4, 12.6e-4] | Proliferación de células sensibles |
| `rho_2` | 4.35e-3 día⁻¹ | [1.73e-3, 10.2e-3] | Proliferación de resistentes (siempre > rho_1) |

**Grupo 2: Farmacodinámica del TMZ**

| Parámetro | Valor base | Rango | Significado biológico |
|-----------|-----------|-------|-----------------------|
| `psi` | 0.390 día⁻¹ | [0.190, 0.979] | Daño al ADN por TMZ (S→D) |
| `alpha_1` | 0.350 día⁻¹ | [0.220, 0.513] | Inducción de persistencia (S→PI) |
| `alpha_2` | 0.072 día⁻¹ | [0.040, 0.099] | Conversión a resistencia (P→R) |
| `tau` | 2.89e-3 día⁻¹ | [1.69e-3, 9.64e-3] | Eliminación por catástrofe mitótica |
| `beta` | 0.1 día⁻¹ | Fijo | Reversión espontánea P→S (tiempo ~7 días) |
| `lam` | 8.32 día⁻¹ | Fijo | Decaimiento del TMZ (t₁/₂ = 2h) |

**Grupo 3: Función de activación f(E)**

`a`, `E_c`, `sigma_E` controlan la forma de la sigmoide que determina cuándo las células
persistentes se estabilizan. Cuando E es alto (durante la dosis) → f(E) ≈ 0 → bloqueo.
Cuando E es bajo (entre dosis) → f(E) ≈ 2a → estabilización máxima.

**Grupo 4: Inmunidad CD8⁺**

| Parámetro | Significado |
|-----------|-------------|
| `kappa_S`, `kappa_P`, `kappa_R` | Tasas de killing sobre sensibles, persistentes, resistentes |
| `K_h` | Saturación del killing (Michaelis-Menten): evita divergencia |
| `eta_0` | Activación de CD8⁺ por macrófagos |
| `gamma` | Supresión inmune por TMZ: factor e^{-γE} |
| `delta_I` | Muerte de linfocitos |
| `rho_I`, `K_T` | Expansión clonal por antigenicidad tumoral |
| `sigma`, `K_sigma` | Inmunosupresión tumoral (PD-L1, TGF-β, IDO implícitos) |

**Grupo 5: Macrófagos / microglía**

| Parámetro | Significado |
|-----------|-------------|
| `xi` | Eficiencia de activación por DAMPs (señales de células dañadas) |
| `delta_M` | Desactivación de macrófagos |
| `s_I`, `s_M` | Fuentes basales (evitan extinción espuria) |

#### `InitialConditions` — Estado del sistema en t=0

```
v_S  = 1.0    → 100% células sensibles (v_S(0) = V_0, normalización C1)
v_D  = 0.0    → sin daño previo
v_PI = 0.0    → sin persistentes
v_P  = 0.0    → sin persistentes estabilizadas
v_R  = 0.0    → sin resistentes
I    = 0.05   → linfocitos CD8⁺ basales (por encima de I* = 0.033)
M    = 0.05   → macrófagos residentes
E    = 0.0    → sin TMZ al inicio del tratamiento
```

**Por qué dataclass**: Permite crear instancias con valores nominales (`ModelParameters()`)
o valores personalizados (`ModelParameters(rho_1=6e-4, kappa_S=0.12)`). Esencial para
el generador de cohortes.

---

### 4.2 `model/ode_system.py` — Las 8 ecuaciones diferenciales

Define `lgg_abm_ode(t, y, p)` que calcula `dy/dt` en cada instante.

#### Función de activación `f_activation(E, p)`

```
f(E) = a · (1 − tanh((E − E_c) / σ_E))
```

- **E alto** (durante la dosis): `f(E) ≈ 0` — bloquea estabilización v_PI→v_P
- **E bajo** (entre dosis): `f(E) ≈ 2a` — permite estabilización máxima

Esta función es la clave de por qué **espaciar las dosis funciona**: durante el descanso
las células persistentes se estabilizan y pueden revertir a sensibles (en ~7 días = 1/β).

#### Las 8 ecuaciones (descripción biológica)

```
dv_S/dt  = + ρ₁·vS              proliferación exponencial
           − (ψ+α₁)·vS·E        daño TMZ + inducción de persistencia
           − κS·vS·I/(Kh+vS)    killing CD8+ saturado [Michaelis-Menten]
           + β·vP                reversión espontánea desde persistentes

dv_D/dt  = + ψ·vS·E             entrada desde sensibles dañadas
           − τ·vD               eliminación por catástrofe mitótica

dv_PI/dt = + α₁·vS·E            inducción rápida de persistencia
           − vPI·f(E)           estabilización→vP (bloqueada con E alto)
           − μPI·vPI            degradación basal [previene acumulación]

dv_P/dt  = + vPI·f(E)           flujo desde persistentes intermedias
           − α₂·vP·E            conversión a resistentes (reexposición)
           − β·vP               reversión al fenotipo sensible
           − κP·vP·I/(Kh+vP)   killing inmune saturado

dv_R/dt  = + ρ₂·vR              proliferación acelerada (ρ₂ > ρ₁)
           + α₂·vP·E            ganancia desde persistentes re-expuestas
           − κR·vR·I/(Kh+vR)   killing inmune (reducido, evasión)

dI/dt    = + sI                  fuente basal de CD8+
           + η₀·e^{-γE}·M       activación por macrófagos, suprimida por TMZ
           + ρI·vT·I/(KT+vT)   expansión clonal por antigenicidad
           − σ·vT·I/(Kσ+vT)    inmunosupresión mediada por el tumor
           − δI·I               pérdida / agotamiento

dM/dt    = + sM                  fuente basal (microglía residente)
           + ξ·[τvD + kills]    señal DAMP + lisis celular
           − δM·M               desactivación

dE/dt    = − λ·E                decaimiento farmacológico puro
           [+ saltos discretos E(t_i) += E₀ en tiempos de dosis]
```

**Por qué solver BDF** (no RK45):
La razón temporal `λ=8.32 día⁻¹` vs `ρ₁=8.26e-4 día⁻¹` es ~10,000:1. Este sistema es
**stiff** — métodos explícitos requieren `dt < 0.001 día`, mientras BDF usa pasos
variables grandes con tolerancias `rtol=1e-8`, `atol=1e-10`.

**Correcciones v2.0** respecto a Delobel (2023) puro:

| Corrección | Descripción |
|-----------|-------------|
| C1 | Normalización dimensional: `v_i = V_i/V₀` |
| C2 | Killing Michaelis-Menten: `κ·v·I → κ·v·I/(Kh+v)` |
| C3 | Inmunosupresión tumoral: `-σ·vT·I/(Kσ+vT)` en dI/dt |
| C4 | `e^{-γE}` reemplaza `(1-γE)` para garantizar positividad |
| C5 | Degradación basal `-μPI·vPI` en dv_PI/dt |
| C6 | Expansión clonal `+ρI·vT·I/(KT+vT)` en dI/dt |

---

### 4.3 `main.py` — Simular un paciente individual

#### Protocolos de dosificación

**`build_c28_protocol(n_cycles=6, dose=1.0)`** — Protocolo estándar Delobel (2023):
```
6 ciclos × 28 días
Días 1–5 de cada ciclo: dosis diaria → 30 dosis totales
E += 1.0 en cada dosis (salto instantáneo)
```

**`build_id_protocol(n_doses=80, interval_days=14)`** — Dosis Individual:
```
N dosis espaciadas cada interval_days días
ID14 (cada 14 días) > 1/β = 10 días
→ las persistentes revierten a sensibles ANTES de la siguiente dosis
→ el ciclo de daño es más efectivo
```

#### `run_simulation(params, y0, t_end, protocol)` — El solver con dosis discretas

```python
# Flujo interno:
1. Convertir dosis en "breakpoints" de integración
2. Para cada intervalo [t_anterior, t_siguiente]:
   a. solve_ivp(BDF) → integra suavemente entre dosis
   b. Al llegar a t_dosis: salto E[7] += E₀ (min(E+E₀, 1.0))
   c. Reconstruir en puntos densos para graficar
3. Retorna: {t, y[8×N], names, dose_times}
```

El TMZ **no entra como término continuo** sino como saltos — fiel al mecanismo clínico
(pastilla oral con absorción rápida y vida media de 2h).

**Uso desde CLI:**
```bash
python src/main.py --protocol c28 --t_end 300 --cycles 6
python src/main.py --protocol id14 --t_end 300 --n_doses 80
python src/main.py --protocol none --t_end 200  # crecimiento natural
```

---

## 5. Bloque 2 — Infraestructura ABM

### 5.1 `model/agents.py`

`BaseAgent(agent_id, state)` con método abstracto `step()`. Establece el contrato que
`VirtualPatient` respeta: cada paciente es un agente con estado e historia.

### 5.2 `model/scheduler.py`

`Scheduler` mantiene una lista de agentes. En cada `step()` los activa en **orden aleatorio**
(random.shuffle), garantizando que el orden no crea artefactos deterministas. Existe para
flujos donde agentes interactúan entre sí; en la cohorte actual son independientes.

### 5.3 `model/environment.py`

Orquestador principal del ABM. Recibe un dict de configuración:

```python
env = Environment({
    'n_patients': 500,
    'seed': 42,
    't_end': 300.0,
    'n_workers': 4,
    'protocol': [(t0, E0), (t1, E0), ...]
})
env.run()   # genera + simula + clasifica toda la cohorte
```

**Métodos útiles:**
```python
env.get_patients_by_outcome('responder')       # filtrar por resultado
env.get_representative_patients(n_per_group=1) # seleccionar para PhysiCell
env.get_summary()                              # estadísticos poblacionales
```

---

## 6. Bloque 3 — Cohorte Virtual (ABM)

### La idea central

El ABM no simula células individuales. Cada "agente" es un **paciente virtual** caracterizado
por un vector de parámetros biológicos. Las "reglas de comportamiento" son los mecanismos
estadísticos que generan esos vectores preservando las propiedades de los datos reales
(heterogeneidad interpaciente de Delobel 2023).

---

### 6.1 `cohort/generator.py` — Latin Hypercube Sampling

#### Los 15 parámetros variables

| Parámetro | Mín | Base | Máx | Distribución |
|-----------|-----|------|-----|-------------|
| `rho_1` | 5.7e-4 | 8.26e-4 | 12.6e-4 | Log-normal |
| `rho_2` | 1.73e-3 | 4.35e-3 | 10.2e-3 | Log-normal |
| `psi` | 0.190 | 0.390 | 0.979 | Log-normal |
| `alpha_1` | 0.220 | 0.350 | 0.513 | Log-normal |
| `alpha_2` | 0.040 | 0.072 | 0.099 | Log-normal |
| `tau` | 1.69e-3 | 2.89e-3 | 9.64e-3 | Log-normal |
| `kappa_S` | 0.05 | 0.09 | 0.15 | Uniforme |
| `kappa_P` | 0.01 | 0.03 | 0.06 | Uniforme |
| `kappa_R` | 0.005 | 0.01 | 0.02 | Uniforme |
| `eta_0` | 0.05 | 0.10 | 0.20 | Uniforme |
| `gamma` | 0.3 | 0.5 | 0.8 | Uniforme |
| `delta_I` | 0.03 | 0.03 | 0.10 | Uniforme |
| `rho_I` | 0.005 | 0.01 | 0.03 | Uniforme |
| `sigma` | 0.02 | 0.04 | 0.08 | Uniforme |
| `xi` | 0.05 | 0.10 | 0.20 | Uniforme |

**Fijos** (sin variación): `beta=0.1`, `lam=8.32`, constantes de saturación.

**Por qué log-normal para parámetros tumorales**: usan escala logarítmica porque
biológicamente "el doble de tasa de crecimiento" es más significativo que "0.0001 más".

**Por qué LHS** (no Monte Carlo puro): LHS garantiza cobertura uniforme — divide cada
dimensión en N intervalos iguales y toma exactamente una muestra por intervalo. Con N=500
pacientes y 15 parámetros, da cobertura muy superior a Monte Carlo con el mismo costo.

#### Filtro de viabilidad fisiológica

Después del muestreo, se rechazan vectores que violen:
```python
rho_2    > rho_1     # resistentes más agresivos (siempre)
alpha_2  < alpha_1   # resistencia más difícil que persistencia
kappa_P  < kappa_S   # persistentes menos accesibles al sistema inmune
kappa_R  < kappa_P   # resistentes más evasivas que persistentes
```
~15-20% de muestras son rechazadas; el generador sobremplea para compensar.

#### Paralelismo

```python
with ProcessPoolExecutor(max_workers=4) as executor:
    futures = {executor.submit(_simulate_patient, (p, protocol, t_end)): p
               for p in patients}
```
Cada worker es un proceso Python independiente con su propio intérprete.
500 pacientes × ~1s cada uno → ~2 minutos con 4 workers.

---

### 6.2 `cohort/patient.py` — El agente-paciente

`VirtualPatient(patient_id, params)` encapsula la simulación y las métricas.

#### Método `simulate(protocol, t_end)`
Llama a `run_simulation()` de `main.py` y guarda el resultado en `self.trajectory`.

#### Métricas derivadas de la trayectoria

```python
tumor_volume()               → v_T(t) = v_S + v_D + v_PI + v_P + v_R
response_ratio()             → v_T(T_end) / v_T(0)       ← métrica principal
time_to_progression(th=2.0)  → primer t donde v_T > 2·v_T(0) [TTP]
resistant_fraction_final()   → v_R(T_end) / v_T(T_end)
immune_score_final()         → I(T_end)
min_tumor_volume()           → mínimo de v_T (profundidad de respuesta)
```

#### `to_record()` → serialización a CSV

Produce un dict con **35 columnas**: 28 parámetros + 6 métricas + outcome + fenotipo.
Compatible con `pd.DataFrame` directamente.

---

### 6.3 `cohort/outcomes.py` — Clasificación clínica

#### Umbrales de clasificación primaria

| Label | Criterio | Significado clínico |
|-------|----------|---------------------|
| `responder` | `response_ratio < 0.5` | Reducción tumoral ≥ 50% |
| `stable` | `0.5 ≤ ratio < 1.5` | Enfermedad estable |
| `non_responder` | `ratio ≥ 1.5` | Crecimiento ≥ 50% |

#### Fenotipos compuestos

Combina respuesta + estado inmune + resistencia:
```
"responder_immunehot"                   → respondió + buena inmunidad
"non_responder_immunecold_resistant"    → no respondió + poca inmunidad + mucha resistencia
```

#### `cohort_summary(patients)` → estadísticos poblacionales

Retorna media, mediana, std, p25, p75 de response_ratio, TTP,
resistant_fraction e immune_score para toda la cohorte.

---

### 6.4 `cohort/analysis.py` — Las 5 figuras de análisis

#### Figura 1 — Distribución de respuestas (`plot_response_distribution`)
Barra con % de respondedores/estables/no-respondedores. Verde/naranja/rojo.
Responde: *"¿Qué proporción de pacientes LGG responde al protocolo C28?"*

#### Figura 2 — Kaplan-Meier virtual (`plot_kaplan_meier`)
Implementado manualmente. El "evento" es progresión (v_T > 2·v_T(0)).
Pacientes sin progresión antes de T_end → censurados (marca `|`).
Responde: *"¿Cuánto tiempo mantiene el tratamiento a los pacientes libre de progresión?"*

#### Figura 3 — Heatmap de correlación (`plot_correlation_heatmap`)
Correlación de Spearman entre los 15 parámetros y las 4 métricas clínicas.
Spearman captura relaciones no lineales (mejor que Pearson para este sistema).
Responde: *"¿Qué parámetro biológico controla más la respuesta al TMZ?"*

#### Figura 4 — Índices de Sobol (`plot_sobol_indices`)
`S1 ≈ ρ²` (correlación de Spearman al cuadrado) como proxy del índice de primer orden.
`S1` = fracción de varianza total explicada por un parámetro solo.
Responde: *"Si sólo pudiera medir un parámetro en biopsia, ¿cuál elegiría?"*

#### Figura 5 — Clustering de fenotipos (`cluster_phenotypes`)
1. Normalizar parámetros (StandardScaler)
2. K-means (k=4) en el espacio de 15 dimensiones
3. PCA a 2D para visualización (scatter plot)
4. Boxplot de response_ratio por cluster

Responde: *"¿Existen subgrupos biológicamente distintos en la cohorte?"*

---

## 7. Bloque 4 — Integración PhysiCell

### Propósito

PhysiCell es el **segundo nivel de resolución**: para los 3-5 fenotipos representativos
identificados en la cohorte, simular la dinámica espacial que el ODE no puede capturar:
- Gradiente espacial de TMZ (difusión BioFVM)
- Quimiotaxis de CD8⁺ hacia señales DAMP
- Heterogeneidad intracelular posicional

---

### 7.1 `physicell/mapper.py` — Puente de unidades

`PhysiCellParams` — dataclass análogo a `ModelParameters` pero en unidades PhysiCell.

#### Tabla de conversión

| Parámetro ODE | Unidad ODE | → | Parámetro PhysiCell | Unidad PC |
|--------------|-----------|---|---------------------|-----------|
| `rho_1` | día⁻¹ | ÷1440 | `sensitive_cycle_rate` | min⁻¹ |
| `rho_2` | día⁻¹ | ÷1440 | `resistant_cycle_rate` | min⁻¹ |
| `lam` | día⁻¹ | ÷1440 | `tmz_decay_rate` | min⁻¹ |
| `psi` | día⁻¹ | ÷1440 | `tmz_uptake_sensitive` | min⁻¹ |
| `tau` | día⁻¹ | ÷1440 | `tmz_apoptosis_rate` | min⁻¹ |
| `alpha_2` | día⁻¹ | ÷1440 | `resistance_switch_rate` | min⁻¹ |
| `kappa_S` | día⁻¹ | ÷1440 | `cd8_kill_rate_sensitive` | min⁻¹ |
| `kappa_R` | día⁻¹ | ÷1440 | `cd8_kill_rate_resistant` | min⁻¹ |
| `delta_I` | día⁻¹ | ÷1440 | `cd8_death_rate` | min⁻¹ |
| `sigma` | adim | = | `immunosuppression_sigma` | adim |
| `gamma` | adim | = | `tmz_immune_suppression` | adim |
| `eta_0` | día⁻¹ | × factor | `n_immune_cells` | entero |

**Conversiones biológicas adicionales:**
```python
n_immune_cells = 500 * (eta_0 / 0.10)       # proporcional a activación basal
oncoprotein    = sigma / 0.04                # nivel de inmunosupresión tumoral
```

---

### 7.2 `physicell/xml_writer.py` — Generador de XML

Genera un `PhysiCell_settings.xml` completo usando `xml.etree.ElementTree`.

#### Estructura del XML generado

```xml
<PhysiCell_settings>
  <domain>           ← caja cúbica ±750 µm, resolución 20 µm
  <overall>          ← t_end, dt_diffusion=0.01, dt_mechanics=0.1, dt_phenotype=6
  <microenvironment_setup>
    <variable name="oxygen">                    ← estándar cerebral
    <variable name="TMZ">                       ← D=500 µm²/min, decay=lam/1440
    <variable name="immunostimulatory_factor">  ← señal DAMPs para quimiotaxis
  <cell_definitions>
    <cell_definition name="lgg_sensitive">
      cycle: rate = rho_1/1440
      death: apoptosis_rate = tau/1440 (amplificada por [TMZ] en C++)
      secretion: uptake TMZ = psi/1440, secreta factor inmuno
      custom_data: resistance_switch_rate, immunosuppression_level
    <cell_definition name="lgg_resistant" parent="lgg_sensitive">
      cycle: rate = rho_2/1440
      death: apoptosis ≈ 0 (MGMT activa)
    <cell_definition name="lgg_immune">
      motility: quimiotaxis hacia immunostimulatory_factor
      death: delta_I/1440
      custom_data: kill_rate_sensitive, kill_rate_resistant
  <user_parameters>   ← todos los parámetros ODE del paciente
```

Un XML = un paciente = una simulación PhysiCell independiente.

---

### 7.3 `physicell/runner.py` — Ejecución y lectura

**`compile_lgg_tmz(physicell_dir, force=False)`**
Ejecuta `make` en `user_projects/lgg_tmz/`. Omite si el ejecutable ya existe.

**`run_physicell(xml_path)`**
```python
subprocess.run(['./lgg_tmz', xml_path], timeout=3600)
```
PhysiCell escribe `output_NNNNNNNN_cells.csv` en el directorio especificado en el XML.

**`read_physicell_output(output_dir)`**
Lee todos los frames `output_*_cells.csv` y extrae por cada uno:
```
n_sensitive = celdas con cell_type == 0
n_resistant = celdas con cell_type == 1
n_immune    = celdas con cell_type == 2
```
Retorna DataFrame temporal con series de población celular.

---

### 7.4 `physicell/comparator.py` — Validación cruzada

#### Métrica de convergencia

```
RMSE_norm = RMSE(ODE, PhysiCell) / (max(ODE) - min(ODE))

< 0.10  → Convergencia   (ambos modelos describen el mismo comportamiento)
0.10–0.25 → Divergencia parcial
> 0.25  → Divergencia    (la estructura espacial importa para este fenotipo)
```

#### Panel comparativo (4 cuadrantes por fenotipo)

```
Panel A: Carga tumoral total
  ODE: v_T(t) = v_S + v_D + v_PI + v_P + v_R
  PC:  N_tumor(t) / N₀

Panel B: Fracción resistente
  ODE: v_R(t) / v_T(t)
  PC:  N_resistant(t) / N_total_tumor(t)

Panel C: Inmunidad CD8+
  ODE: I(t)
  PC:  N_immune(t) / N₀_immune × escala_ODE

Panel D: Barras de RMSE normalizado
  Verde  = RMSE < 0.10  (convergente)
  Naranja = 0.10–0.25
  Rojo   = RMSE > 0.25  (divergente)
```

**Argumento de tesis esperado**: El fenotipo `non_responder` (dominado por células
resistentes) mostrará mayor divergencia ODE↔PhysiCell porque la difusión espacial del
TMZ crea gradientes de resistencia que el ODE no puede capturar.

---

## 8. Bloque 5 — Código C++ de PhysiCell

### `lgg_tmz.h` — Declaraciones

Define constantes globales para índices de sustratos y tipos celulares:
```cpp
IDX_OXYGEN=0, IDX_TMZ=1, IDX_IMMUNO=2
TYPE_SENSITIVE=0, TYPE_RESISTANT=1, TYPE_IMMUNE=2
```

### `lgg_tmz.cpp` — Lógica celular

#### `setup_tissue()` — Inicializar geometría

```
Radio tumoral R=200µm → ~13,400 células sensibles (empaquetamiento 0.64)
Posición:  ( r, φ, θ ) uniforme en esfera
Inmunes: anillo exterior r = [R+30, R+105] µm
```

#### `lgg_sensitive_phenotype()` — Cada célula sensible, cada dt_phenotype

```
1. Leer [TMZ] del voxel BioFVM más cercano
2. apoptosis_rate *= (1 + 5·[TMZ])     ← mapea τ·vS·E del ODE
3. Con prob = switch_rate·[TMZ]·dt → convertir a lgg_resistant
                                        ← mapea α₂ del ODE, localmente
4. Secretar factor_inmuno ∝ daño·(1-σ) ← DAMPs, señal para CD8+
```

#### `lgg_immune_rule()` — Cada CD8⁺, cada dt_phenotype

```
1. Leer [TMZ] local
2. suppression = e^{-γ·[TMZ]}          ← Corrección C4 del ODE
3. death_rate *= (1 + 3·(1-suppression))
4. Por cada vecino tumoral:
   kill_rate_efectivo = kappa_X · suppression
   Con prob = kill_rate·dt → pTarget→start_death(apoptosis)
```

#### `apply_tmz_dose(magnitude)` — Dosis sistémica

```cpp
for each voxel:
    microenvironment[voxel][IDX_TMZ] = min(1.0, valor + magnitude)
// BioFVM decae y difunde automáticamente con decay_rate = lam/1440
```

#### `lgg_coloring_function()` — Colores SVG

```
Sensibles:  azul → rojo conforme aumenta [TMZ] local
Resistentes: rojo oscuro
CD8+:        verde
Muertas:     gris
```

### `main.cpp` — El bucle de simulación

```
1. Leer XML de configuración
2. create_cell_types() + setup_microenvironment() + setup_tissue()
3. BUCLE t=0 → t_max:
   a. is_dose_time(t)?  → apply_tmz_dose()
   b. BioFVM: microenvironment.simulate_diffusion_decay(dt_d)
   c. cada dt_ph: actualizar fenotipo de cada célula
   d. cada dt_m:  mecánica y motilidad
   e. cada save_interval: guardar _cells.csv + SVG
4. output final
```

Los 3 `dt` distintos:

| dt | Valor | Por qué |
|----|-------|---------|
| `dt_diffusion` | 0.01 min | BioFVM (rápido, estable) |
| `dt_mechanics` | 0.1 min | Empujar/mover células |
| `dt_phenotype` | 6.0 min | Evaluar muerte/división (costoso) |

---

## 9. Flujo Completo de una Ejecución

```
┌─────────────────────────────────────────────────────┐
│ PASO 1: Simular un paciente con parámetros nominales │
│                                                      │
│  python src/main.py --protocol c28 --t_end 300       │
│                                                      │
│  → 8 gráficas de trayectorias (una por variable)    │
│  → results/figures/simulation.png                   │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ PASO 2: Generar y simular la cohorte virtual         │
│                                                      │
│  python src/main_cohort.py                           │
│    --n_patients 500                                  │
│    --protocol c28                                    │
│    --t_end 300                                       │
│    --workers 6                                       │
│                                                      │
│  Internamente:                                       │
│  CohortGenerator.generate()    → 500 VirtualPatient  │
│  CohortGenerator.run_cohort()  → 500 × ODE parallelo │
│  classify_cohort()             → responder/stable/no │
│  full_analysis_report()        → 5 figuras + CSV     │
│                                                      │
│  → results/cohort/cohort.csv  (35 columnas)         │
│  → results/cohort/*.png       (5 figuras)           │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ PASO 3: Integración PhysiCell                        │
│                                                      │
│  python src/main_physicell.py                        │
│    --cohort_csv results/cohort/cohort.csv            │
│    --t_end_pc 21                                     │
│                                                      │
│  Internamente:                                       │
│  _load_cohort_from_csv()        → reconstruir 500 p  │
│  seleccionar representativos    → 1 por fenotipo     │
│  ode_to_physicell()             → convertir params   │
│  write_patient_xml()            → 3 XMLs             │
│  run_representative_patients()  → compilar + simular │
│  read_physicell_output()        → 3 DataFrames       │
│  compare_all_phenotypes()       → 3 figuras + CSV    │
│                                                      │
│  → results/physicell/configs/   (XMLs)              │
│  → results/physicell/comparison/*.png               │
│  → results/physicell/comparison/convergence_summary │
└─────────────────────────────────────────────────────┘
```

---

## 10. Instalación y Requisitos

### Python

```bash
cd LGG-ABM
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
pip install -r tools/requirements.txt
```

**Dependencias principales:**

| Librería | Versión | Uso |
|----------|---------|-----|
| `numpy` | ≥1.26 | Arrays numéricos |
| `scipy` | ≥1.11 | Solver ODE (BDF), LHS |
| `pandas` | ≥2.1 | DataFrames de cohorte |
| `matplotlib` | ≥3.8 | Todas las figuras |
| `seaborn` | ≥0.13 | Heatmaps |
| `scikit-learn` | ≥1.4 | K-means, PCA, StandardScaler |
| `pyyaml` | ≥6.0 | Configuración YAML |

### C++ (PhysiCell)

```bash
# Requisitos: g++14 con OpenMP
cd PhysiCell/user_projects/lgg_tmz
make

# Ejecutar una simulación
./lgg_tmz config/patient_0000_responder.xml
```

**Requisitos del sistema**: g++ ≥ 14, OpenMP, macOS o Linux.

---

## 11. Comandos de Uso

```bash
# ── Simulación individual ──────────────────────────────────────────────
# Un paciente, protocolo C28 estándar
python src/main.py --protocol c28 --t_end 300 --cycles 6

# Un paciente, protocolo ID14 (cada 14 días)
python src/main.py --protocol id14 --t_end 300 --n_doses 80

# Sin tratamiento (crecimiento natural)
python src/main.py --protocol none --t_end 200

# ── Cohorte virtual ────────────────────────────────────────────────────
# 500 pacientes, protocolo C28, análisis completo
python src/main_cohort.py --n_patients 500 --protocol c28 --t_end 300 --workers 6

# Comparar dos protocolos
python src/main_cohort.py --n_patients 500 --protocol c28  --output results/cohort_c28
python src/main_cohort.py --n_patients 500 --protocol id14 --output results/cohort_id14

# Solo generar CSV sin figuras
python src/main_cohort.py --n_patients 500 --no_analysis

# Ver espacio paramétrico
python src/main_cohort.py --param_space

# ── PhysiCell ──────────────────────────────────────────────────────────
# Pipeline completo desde CSV de cohorte
python src/main_physicell.py --cohort_csv results/cohort/cohort.csv --t_end_pc 21

# Solo generar XMLs (sin ejecutar PhysiCell)
python src/main_physicell.py --cohort_csv results/cohort/cohort.csv --xml_only

# ── PhysiCell — compilar y ejecutar manualmente ─────────────────────────
cd PhysiCell/user_projects/lgg_tmz
make
./lgg_tmz ../../results/physicell/configs/patient_0001_responder.xml
```

---

## 12. Referencias Bibliográficas

```
[1] Delobel, P. et al. (2023). Individual dosing of temozolomide in low-grade glioma
    patients based on a mathematical model of drug resistance.
    → NÚCLEO del modelo ODE. Tabla 1: rangos de parámetros. Protocolos C28 e ID.

[2] Kirschner, D. & Panetta, J.C. (1998). Modeling immunotherapy of the tumor-immune
    interaction. Journal of Mathematical Biology, 37(3), 235–252.
    → δ_I=0.03 día⁻¹, estructura base del módulo inmune.

[3] Robertson-Tessi, M. et al. (2012). A mathematical model of tumor-immune interactions.
    Journal of Theoretical Biology, 294, 56–73.
    → κ_S, η_0, δ_M, saturación Michaelis-Menten, cadena DC→CD8+.

[4] Belcaid, Z. et al. (2016). Evolving strategies for therapeutics targeting the
    immune microenvironment of glioblastoma.
    → Inmunosupresión TMZ (γ), linfopenia grado 3-4 en ~20% pacientes LGG.

[5] Diefenbach, C. et al. (2023). TMZ-induced lymphopenia and immune evasion in glioma.
    → Parámetros σ y γ de inmunosupresión tumoral.

[6] Rabé, M. et al. (2020). Identification of a transient state during the acquisition
    of temozolomide resistance in glioblastoma.
    → Mecanismo de persistencia epigenética, μ_PI.

[7] Oliver, L. et al. (2020). Drug resistance in glioblastoma: are persisters the key?
    → Soporte al modelo de células persistentes.

[8] Gong, C. et al. (2017). A computational model of neoadjuvant PD-1 inhibition in
    non-small cell lung cancer. iScience.
    → ξ: activación de macrófagos por DAMPs.

[9] Finley, S.D. et al. (2015). Computational modeling of tumor-immune dynamics.
    → Señalización DAMP y activación de células mieloides.

[10] Ghaffarizadeh, A. et al. (2018). PhysiCell: An open source physics-based cell
     simulator for 3-D multicellular systems. PLoS Comput. Biol. 14(2): e1005991.
     → Framework PhysiCell/BioFVM para simulación espacial.
```

---

*Mauricio Sunde Jiménez — LGG-ABM v2.0*
