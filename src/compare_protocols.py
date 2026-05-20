"""
Compara el protocolo SA optimo con C28, ID14, ID21 sobre 500 pacientes virtuales.

Metricas calculadas por protocolo y paciente:
  1. v_T(730)      — volumen tumoral normalizado al dia 730
  2. TTP           — tiempo libre de progresion (dias hasta v_T > 2*v_T(0))
  3. min_immune    — minimo nivel de linfocitos CD8+ durante el tratamiento
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from optimization.result import OptimizationResult
from optimization.objective import _eval_trajectory_metrics
from model.parameters import ModelParameters, InitialConditions
from dataclasses import fields
from main import build_id_protocol, build_c28_protocol

T_END   = 730.0
WORKERS = 6
RTOL    = 1e-6
ATOL    = 1e-8


def load_patients(csv_path):
    df = pd.read_csv(csv_path)
    ic = InitialConditions()
    y0_base = ic.to_list()
    pnames = [f.name for f in fields(ModelParameters)]
    patients = []
    for _, row in df.iterrows():
        kwargs = {k: float(row[k]) for k in pnames if k in row.index}
        patients.append((ModelParameters(**kwargs), y0_base[:]))
    return patients


def simulate_all_metrics(patients, protocol, workers=WORKERS):
    """Simula la cohorte completa y devuelve dict de arrays (vT, ttp, min_immune)."""
    args = [(p, y0, T_END, protocol, RTOL, ATOL) for p, y0 in patients]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(_eval_trajectory_metrics, args))
    return {
        "vT":         np.array([r["vT_final"]    for r in raw]),
        "ttp":        np.array([r["ttp"]          for r in raw]),
        "min_immune": np.array([r["min_immune"]   for r in raw]),
    }


def print_metric_table(results, protocols, df):
    c28 = results["C28 (6 ciclos)"]
    print()
    print("=" * 80)
    print(f"  COMPARACION DE PROTOCOLOS  |  n=500 pacientes  |  T=730 dias")
    print("=" * 80)

    # --- Metrica 1: Volumen tumoral final ---
    print()
    print(f"  METRICA 1: Volumen tumoral final v_T(730)  [v_T(0)=1.000]")
    print(f"  {'Protocolo':<18} {'Media':>8} {'Mediana':>9} {'std':>7} {'vs C28':>9}")
    print("  " + "-" * 55)
    for name in protocols:
        arr = results[name]["vT"]
        vs_c28 = (c28["vT"].mean() - arr.mean()) / c28["vT"].mean() * 100
        tag = "  (ref)" if name == "C28 (6 ciclos)" else ""
        print(f"  {name:<18} {arr.mean():>8.4f} {np.median(arr):>9.4f} "
              f"{arr.std():>7.4f} {vs_c28:>+8.1f}%{tag}")

    # --- Metrica 2: Tiempo libre de progresion ---
    print()
    print(f"  METRICA 2: Tiempo libre de progresion TTP (dias) [umbral: v_T > 2.0]")
    print(f"  {'Protocolo':<18} {'Media':>8} {'Mediana':>9} {'% sin prog':>12}")
    print("  " + "-" * 55)
    for name in protocols:
        arr = results[name]["ttp"]
        sin_prog = (arr >= T_END).mean() * 100
        tag = "  (ref)" if name == "C28 (6 ciclos)" else ""
        print(f"  {name:<18} {arr.mean():>8.1f} {np.median(arr):>9.1f} "
              f"{sin_prog:>11.1f}%{tag}")

    # --- Metrica 3: Minimo de linfocitos ---
    print()
    print(f"  METRICA 3: Minimo nivel CD8+ I(t) durante tratamiento  [I(0)=0.05]")
    print(f"  {'Protocolo':<18} {'Media':>8} {'Mediana':>9} {'Min(pop)':>10}")
    print("  " + "-" * 55)
    for name in protocols:
        arr = results[name]["min_immune"]
        tag = "  (ref)" if name == "C28 (6 ciclos)" else ""
        print(f"  {name:<18} {arr.mean():>8.5f} {np.median(arr):>9.5f} "
              f"{arr.min():>10.5f}{tag}")

    # --- Por grupo ---
    print()
    print("  POR GRUPO DE RESPUESTA (vT final | TTP medio | min CD8+)")
    print("  " + "-" * 75)
    for grp in ["responder", "stable", "non_responder"]:
        mask = (df["outcome"] == grp).values
        n = mask.sum()
        print(f"  {grp} (n={n}):")
        for name in protocols:
            vt  = results[name]["vT"][mask].mean()
            ttp = results[name]["ttp"][mask].mean()
            mi  = results[name]["min_immune"][mask].mean()
            print(f"    {name:<18}  vT={vt:.4f}  TTP={ttp:.1f}d  minI={mi:.5f}")
        print()


if __name__ == "__main__":
    print("Cargando datos...")
    df       = pd.read_csv("results/cohort/cohort.csv")
    patients = load_patients("results/cohort/cohort.csv")

    best_sa      = OptimizationResult.load(Path("results/optimization/sa/best_result.json"))
    sa_protocol  = best_sa.optimal_protocol
    c28_protocol = build_c28_protocol(n_cycles=6)
    id14_protocol = build_id_protocol(n_doses=30, interval_days=14)
    id21_protocol = build_id_protocol(n_doses=30, interval_days=21)

    protocols = {
        "C28 (6 ciclos)": c28_protocol,
        "ID14 (30 dosis)": id14_protocol,
        "ID21 (30 dosis)": id21_protocol,
        "SA optimo":       sa_protocol,
    }

    results = {}
    for name, proto in protocols.items():
        last_t = max(t for t, _ in proto)
        print(f"Simulando {name}  ({len(proto)} dosis, hasta dia {last_t:.0f})...")
        results[name] = simulate_all_metrics(patients, proto)

    print_metric_table(results, protocols, df)

    # Guardar CSV completo
    out = df[["patient_id", "outcome", "phenotype"]].copy()
    for name, key in [("C28", "C28 (6 ciclos)"), ("ID14", "ID14 (30 dosis)"),
                      ("ID21", "ID21 (30 dosis)"), ("SA", "SA optimo")]:
        out[f"vT_{name}"]         = results[key]["vT"]
        out[f"ttp_{name}"]        = results[key]["ttp"]
        out[f"min_immune_{name}"] = results[key]["min_immune"]
    out.to_csv("results/cohort/protocol_comparison.csv", index=False)
    print("\nGuardado: results/cohort/protocol_comparison.csv")
