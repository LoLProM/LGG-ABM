"""
LGG-ABM — Entry Point
=====================
Resuelve el sistema de 8 ODEs del modelo LGG-ABM v2.0 y genera gráficas.

Usage:
    python src/main.py                                    # parámetros por defecto
    python src/main.py --t_end 200 --dose 1.0            # 200 días, 1 ciclo de TMZ
    python src/main.py --no_immune                        # sin módulo inmune
"""

from __future__ import annotations

import argparse
import sys
import os

import numpy as np
from scipy.integrate import solve_ivp

# Permite importar desde src/ directamente
sys.path.insert(0, os.path.dirname(__file__))

from model.parameters import ModelParameters, InitialConditions
from model.ode_system import lgg_abm_ode, STATE_NAMES, STATE_LABELS


# ── Protocolos de dosificación ────────────────────────────────────────────────

def build_c28_protocol(
    n_cycles: int = 6,
    dose_magnitude: float = 1.0,
    days_on: int = 5,
    cycle_length: int = 28,
    start_day: float = 0.0,
) -> list[tuple[float, float]]:
    """
    Protocolo C28 estándar (Delobel et al. 2023): ciclos de 28 días con TMZ
    los días 1–5. Es el protocolo de referencia del paper.

    Dosificación: saltos instantáneos E(t_i) = E(t_i⁻) + E_0.
    (Delobel et al. 2023)

    Parameters
    ----------
    n_cycles       : número de ciclos (paper: varía por paciente, medio=19)
    dose_magnitude : E_0 normalizado — 1.0 dosis plena, 0.5 Stupp concomitante
    days_on        : días de dosificación por ciclo (default: 5)
    cycle_length   : duración del ciclo en días (default: 28)
    start_day      : día de inicio del primer ciclo

    Returns
    -------
    Lista de tuplas (t_dosis, E_0) ordenada cronológicamente.
    """
    protocol: list[tuple[float, float]] = []
    for cycle in range(n_cycles):
        cycle_start = start_day + cycle * cycle_length
        for day in range(days_on):
            protocol.append((cycle_start + float(day), dose_magnitude))
    return sorted(protocol)


def build_id_protocol(
    n_doses: int = 80,
    interval_days: int = 14,
    dose_magnitude: float = 1.0,
    start_day: float = 0.0,
) -> list[tuple[float, float]]:
    """
    Protocolo ID (Individual Dose) — Delobel et al. (2023).
    Dosis individuales espaciadas uniformemente cada `interval_days` días.

    Los protocolos ID14 e ID21 mostraron el mejor balance entre
    supervivencia global y control del volumen tumoral.

    Parameters
    ----------
    n_doses        : número total de dosis (paper: igual al C28 de referencia)
    interval_days  : días de descanso entre dosis (7, 14, 21, 28, 35, 42)
    dose_magnitude : E_0 normalizado
    start_day      : día de inicio

    Returns
    -------
    Lista de tuplas (t_dosis, E_0) ordenada cronológicamente.
    """
    return [
        (start_day + i * float(interval_days), dose_magnitude)
        for i in range(n_doses)
    ]


# ── Simulación ────────────────────────────────────────────────────────────────

def run_simulation(
    params: ModelParameters,
    y0: list[float],
    t_end: float,
    protocol: list[tuple[float, float]] | None,
) -> dict:
    """
    Resuelve el sistema ODE con integración por tramos y saltos discretos.

    Implementa los saltos de dosis de Delobel et al. (2023):
    - Entre dosis: integración continua con decaimiento E(t) = E_prev·e^(-λ·Δt)
    - En cada dosis: salto instantáneo E(t_i) = E(t_i⁻) + E_0

    Usa solver BDF (implícito, multistep) por stiffness extremo del sistema
    (ratio escala temporal ~10 000:1). Radau también es válido.

    Parameters
    ----------
    params   : parámetros del modelo
    y0       : condiciones iniciales [v_S, v_D, v_PI, v_P, v_R, I, M, E]
    t_end    : tiempo final de simulación [días]
    protocol : lista de dosis [(t_i, E_0)] — None para simulación sin TMZ

    Returns
    -------
    Diccionario con 't' (array), 'y' (array 8×N), 'names', 'dose_times'.
    """
    print(f"Simulando {t_end} días (saltos discretos de TMZ, solver BDF)...")

    # Construir lista de tiempos de corte: dosis + tiempo final
    dose_times: list[tuple[float, float]] = sorted(protocol) if protocol else []
    # Filtrar dosis fuera del horizonte de simulación
    dose_times = [(t, e0) for t, e0 in dose_times if 0.0 < t < t_end]

    # Puntos donde se divide la integración
    breakpoints = [t for t, _ in dose_times] + [t_end]

    # Acumuladores de resultados
    t_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []

    y_current = np.array(y0, dtype=float)
    t_current = 0.0
    total_steps = 0

    dose_lookup = {t: e0 for t, e0 in dose_times}

    for t_next in breakpoints:
        if t_next <= t_current:
            continue

        # ── Integrar hasta el próximo salto ───────────────────────────
        sol = solve_ivp(
            fun=lambda t, y: lgg_abm_ode(t, y, params),
            t_span=(t_current, t_next),
            y0=y_current,
            method="BDF",
            rtol=1e-8,
            atol=1e-10,
            dense_output=True,
        )

        if not sol.success:
            raise RuntimeError(
                f"Solver falló en [{t_current:.1f}, {t_next:.1f}]: {sol.message}"
            )

        # Guardar tramo en puntos densos
        n_pts = max(int((t_next - t_current) * 5), 10)
        t_segment = np.linspace(t_current, t_next, n_pts)
        t_all.append(t_segment)
        y_all.append(sol.sol(t_segment))
        total_steps += len(sol.t)

        # ── Aplicar salto de dosis si corresponde (Delobel et al. 2023) ──
        if t_next in dose_lookup:
            y_current = sol.sol(t_next).copy()
            E_0 = dose_lookup[t_next]
            y_current[7] = min(y_current[7] + E_0, 1.0)  # E ∈ [0,1]
        else:
            y_current = sol.sol(t_next).copy()

        # Garantizar no-negatividad tras el salto
        y_current[:5] = np.maximum(y_current[:5], 0.0)
        y_current[5:7] = np.maximum(y_current[5:7], 0.0)
        t_current = t_next

    t_plot = np.concatenate(t_all)
    y_plot = np.concatenate(y_all, axis=1)

    print(f"  ✓ Completado: {total_steps} pasos totales del solver, "
          f"{len(dose_times)} dosis aplicadas.")
    return {
        "t": t_plot,
        "y": y_plot,
        "names": STATE_NAMES,
        "dose_times": [t for t, _ in dose_times],
    }


# ── Graficación ───────────────────────────────────────────────────────────────

def plot_results(
    result: dict,
    save_path: str | None = None,
    title: str = "LGG-ABM v2.0: Dinámica del Sistema Compartimental",
) -> None:
    """Genera un panel de 8 subplots, uno por variable de estado."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no instalado. Instalar con: pip install matplotlib")
        return

    t = result["t"]
    y = result["y"]

    fig, axes = plt.subplots(4, 2, figsize=(14, 14), sharex=True)
    axes = axes.flatten()

    colors = ["#2196F3", "#FF5722", "#9C27B0", "#4CAF50",
              "#F44336", "#009688", "#FF9800", "#795548"]

    for idx, ax in enumerate(axes):
        ax.plot(t, y[idx], color=colors[idx], linewidth=1.8)
        ax.set_ylabel(STATE_LABELS[idx], fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

        # Marcar cada dosis de TMZ como línea vertical
        dose_times = result.get("dose_times", [])
        if dose_times:
            for t_dose in dose_times:
                ax.axvline(t_dose, color="gray", alpha=0.25, linewidth=0.6,
                           linestyle="--")

    axes[-1].set_xlabel("Tiempo [días]", fontsize=11)
    axes[-2].set_xlabel("Tiempo [días]", fontsize=11)

    # Leyenda de dosis
    if result.get("dose_times"):
        from matplotlib.lines import Line2D
        line = Line2D([0], [0], color="gray", alpha=0.6, linestyle="--",
                      linewidth=1.0, label="Dosis TMZ (salto E += E₀)")
        fig.legend(handles=[line], loc="upper right", fontsize=9)

    fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✓ Figura guardada en: {save_path}")

    plt.show()


# ── CLI y entrada principal ───────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LGG-ABM v2.0: Simulación del sistema compartimental tumor–TMZ–inmunidad"
    )
    parser.add_argument("--t_end",    type=float, default=300.0,
                        help="Tiempo final de simulación en días (default: 300)")
    parser.add_argument("--protocol", type=str,   default="c28",
                        choices=["c28", "id7", "id14", "id21", "id28", "none"],
                        help="Protocolo de TMZ: c28 (estándar), idN (dosis individual cada N días), none")
    parser.add_argument("--cycles",   type=int,   default=6,
                        help="Número de ciclos C28 (default: 6, paper: ~19 medio)")
    parser.add_argument("--n_doses",  type=int,   default=80,
                        help="Número de dosis individuales para protocolos ID (default: 80)")
    parser.add_argument("--dose",     type=float, default=1.0,
                        help="Magnitud E_0 de cada dosis normalizada [0-1] (default: 1.0)")
    parser.add_argument("--save",     type=str,   default="results/figures/simulation.png",
                        help="Ruta para guardar la figura resultante")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Parámetros e iniciales por defecto
    params = ModelParameters()
    ic     = InitialConditions()
    y0     = ic.to_list()

    # ── Selección de protocolo ────────────────────────────────────────────
    protocol_map = {
        "c28":  lambda: build_c28_protocol(n_cycles=args.cycles,
                                           dose_magnitude=args.dose),
        "id7":  lambda: build_id_protocol(n_doses=args.n_doses,
                                          interval_days=7,
                                          dose_magnitude=args.dose),
        "id14": lambda: build_id_protocol(n_doses=args.n_doses,
                                          interval_days=14,
                                          dose_magnitude=args.dose),
        "id21": lambda: build_id_protocol(n_doses=args.n_doses,
                                          interval_days=21,
                                          dose_magnitude=args.dose),
        "id28": lambda: build_id_protocol(n_doses=args.n_doses,
                                          interval_days=28,
                                          dose_magnitude=args.dose),
        "none": lambda: None,
    }
    protocol = protocol_map[args.protocol]()

    if protocol:
        print(f"Protocolo: {args.protocol.upper()} | "
              f"{len(protocol)} dosis | E₀={args.dose}")
    else:
        print("Sin dosificación de TMZ (crecimiento natural).")

    # Resolver el ODE
    result = run_simulation(params, y0, args.t_end, protocol)

    # Graficar
    proto_label = args.protocol.upper()
    plot_results(
        result,
        save_path=args.save,
        title=f"LGG-ABM v2.0 — Protocolo {proto_label} │ "
              f"{args.t_end:.0f} días",
    )


if __name__ == "__main__":
    main()
