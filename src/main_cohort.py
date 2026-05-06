"""
LGG-ABM — Entry Point de Cohorte Virtual
=========================================
Genera una cohorte de pacientes virtuales, la simula con el modelo ODE
y produce el análisis poblacional completo.

Uso:
    python src/main_cohort.py
    python src/main_cohort.py --n_patients 200 --protocol id14 --t_end 400
    python src/main_cohort.py --n_patients 500 --protocol c28 --workers 6 --no_analysis
    python src/main_cohort.py --param_space          # solo muestra el espacio paramétrico
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from main import build_c28_protocol, build_id_protocol
from cohort.generator import CohortGenerator
from cohort.outcomes import classify_cohort, cohort_summary
from cohort.analysis import full_analysis_report


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LGG-ABM: Generación y análisis de cohorte virtual de pacientes"
    )
    parser.add_argument(
        "--n_patients", type=int, default=200,
        help="Número de pacientes virtuales (default: 200)",
    )
    parser.add_argument(
        "--protocol", type=str, default="c28",
        choices=["c28", "id7", "id14", "id21", "id28", "none"],
        help="Protocolo de TMZ para la cohorte (default: c28)",
    )
    parser.add_argument(
        "--t_end", type=float, default=300.0,
        help="Horizonte de simulación en días (default: 300)",
    )
    parser.add_argument(
        "--cycles", type=int, default=6,
        help="Ciclos para protocolo c28 (default: 6)",
    )
    parser.add_argument(
        "--n_doses", type=int, default=80,
        help="Dosis para protocolos id* (default: 80)",
    )
    parser.add_argument(
        "--dose", type=float, default=1.0,
        help="Magnitud E_0 de cada dosis (default: 1.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Procesos paralelos para la simulación (default: 4)",
    )
    parser.add_argument(
        "--n_clusters", type=int, default=4,
        help="Número de fenotipos a identificar por clustering (default: 4)",
    )
    parser.add_argument(
        "--output", type=str, default="results/cohort",
        help="Directorio de salida para CSV y figuras (default: results/cohort)",
    )
    parser.add_argument(
        "--no_analysis", action="store_true",
        help="Omitir el análisis gráfico (solo CSV)",
    )
    parser.add_argument(
        "--param_space", action="store_true",
        help="Mostrar el espacio paramétrico y salir",
    )
    return parser.parse_args()


# ── Construcción del protocolo ────────────────────────────────────────────────

def build_protocol(
    name: str,
    cycles: int,
    n_doses: int,
    dose: float,
) -> list[tuple[float, float]] | None:
    """Construye la lista de dosis para el protocolo seleccionado."""
    if name == "none":
        return None
    if name == "c28":
        return build_c28_protocol(n_cycles=cycles, dose_magnitude=dose)
    interval = int(name[2:])   # "id14" → 14
    return build_id_protocol(n_doses=n_doses, interval_days=interval, dose_magnitude=dose)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Solo mostrar espacio paramétrico
    if args.param_space:
        CohortGenerator.param_space_summary()
        return

    print("=" * 60)
    print("  LGG-ABM — Generación de Cohorte Virtual")
    print("=" * 60)
    print(f"  Pacientes   : {args.n_patients}")
    print(f"  Protocolo   : {args.protocol.upper()}")
    print(f"  Horizonte   : {args.t_end} días")
    print(f"  Semilla     : {args.seed}")
    print(f"  Workers     : {args.workers}")
    print(f"  Salida      : {args.output}/")
    print("=" * 60)

    t0 = time.time()

    # ── 1. Generar cohorte ────────────────────────────────────────────────
    print("\n[1/4] Generando parámetros (LHS)...")
    gen      = CohortGenerator(n_patients=args.n_patients, seed=args.seed)
    patients = gen.generate()

    # ── 2. Construir protocolo ────────────────────────────────────────────
    protocol = build_protocol(args.protocol, args.cycles, args.n_doses, args.dose)
    n_doses_str = len(protocol) if protocol else 0
    print(f"\n[2/4] Protocolo {args.protocol.upper()}: {n_doses_str} dosis | "
          f"E₀={args.dose}")

    # ── 3. Simular cohorte ────────────────────────────────────────────────
    print(f"\n[3/4] Simulando {len(patients)} pacientes en paralelo...")
    gen.run_cohort(protocol=protocol, t_end=args.t_end, n_workers=args.workers)

    # ── 4. Clasificar outcomes ────────────────────────────────────────────
    print("\n[4/4] Clasificando outcomes clínicos...")
    groups = classify_cohort(patients)

    summary = cohort_summary(patients)
    if summary:
        print("\n  Métricas poblacionales (mediana [IQR]):")
        rr  = summary["response_ratio"]
        ttp = summary["time_to_progression"]
        print(f"    Ratio respuesta  : {rr['median']:.3f}  "
              f"[{rr['p25']:.3f} – {rr['p75']:.3f}]")
        print(f"    TTP (días)       : {ttp['median']:.1f}  "
              f"[{ttp['p25']:.1f} – {ttp['p75']:.1f}]")

    elapsed = time.time() - t0
    print(f"\n  Tiempo total de simulación: {elapsed:.1f} s "
          f"({elapsed/len(patients)*1000:.1f} ms/paciente)")

    # ── 5. Análisis y exportación ─────────────────────────────────────────
    if not args.no_analysis:
        print("\n[5/5] Generando análisis poblacional...")
        full_analysis_report(
            patients,
            output_dir=args.output,
            t_end=args.t_end,
            n_clusters=args.n_clusters,
        )
    else:
        # Solo exportar CSV sin figuras
        from cohort.analysis import export_cohort_csv
        export_cohort_csv(patients, path=f"{args.output}/cohort.csv")

    print(f"\nListo. Resultados en: {args.output}/")


if __name__ == "__main__":
    main()
