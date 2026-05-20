"""
validate_proxy.py — Valida representatividad estadística del proxy cohort.

Verifica que la submuestra de N_PROXY pacientes usada en optimización
NO es estadísticamente diferente de los 500 pacientes completos.

Test usado: Mann-Whitney U (no paramétrico, no asume normalidad).
Criterio: p > 0.05 en todas las métricas clave → proxy es representativo.

Uso:
    python src/validate_proxy.py
    python src/validate_proxy.py --cohort_csv results/cohort/cohort.csv --n_proxy 25 --n_seeds 20
"""

from __future__ import annotations

import argparse
import sys
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, shapiro

sys.path.insert(0, os.path.dirname(__file__))

# ── Métricas a comparar ───────────────────────────────────────────────────────

METRICS = [
    "response_ratio",
    "tumor_burden_final",
    "resistant_fraction",
    "immune_score_final",
    "time_to_progression",
]

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valida representatividad estadística del proxy cohort"
    )
    parser.add_argument(
        "--cohort_csv", type=str, default="results/cohort/cohort.csv",
        help="CSV con la cohorte completa (default: results/cohort/cohort.csv)",
    )
    parser.add_argument(
        "--n_proxy", type=int, default=25,
        help="Tamaño del proxy cohort (default: 25)",
    )
    parser.add_argument(
        "--n_seeds", type=int, default=20,
        help="Número de semillas distintas para muestrear el proxy (default: 20)",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="Nivel de significancia para los tests (default: 0.05)",
    )
    return parser.parse_args()


# ── Lógica de selección proxy (replica select_proxy_cohort sobre DataFrame) ──

def select_proxy_df(df: pd.DataFrame, n_proxy: int, seed: int) -> pd.DataFrame:
    """Selección estratificada por outcome sobre el DataFrame completo."""
    rng = np.random.default_rng(seed)

    responders = df[df["response_ratio"] < 0.5]
    stable     = df[(df["response_ratio"] >= 0.5) & (df["response_ratio"] < 1.5)]
    non_resp   = df[df["response_ratio"] >= 1.5]

    groups = [("responder", responders), ("stable", stable), ("non_responder", non_resp)]
    total = sum(len(g) for _, g in groups)

    selected = []
    for _, group_df in groups:
        if len(group_df) == 0:
            continue
        n_group = max(3, round(n_proxy * len(group_df) / total))
        n_group = min(n_group, len(group_df))
        sampled = group_df.sample(n=n_group, random_state=int(rng.integers(0, 2**31)))
        selected.append(sampled)

    df_proxy = pd.concat(selected)
    if len(df_proxy) > n_proxy:
        df_proxy = df_proxy.sample(n=n_proxy, random_state=seed)
    return df_proxy


# ── Test de normalidad Shapiro-Wilk ──────────────────────────────────────────

def check_normality(df: pd.DataFrame, metrics: list[str], alpha: float = 0.05) -> dict[str, bool]:
    """Retorna {métrica: True si es normal} para decidir qué test usar."""
    results = {}
    for m in metrics:
        if m not in df.columns:
            continue
        values = df[m].dropna().values
        if len(values) < 3:
            results[m] = False
            continue
        # Shapiro requiere n <= 5000; con n=500 es válido
        _, p = shapiro(values[:5000])
        results[m] = (p > alpha)
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    print("=" * 64)
    print("  LGG-ABM — Validación Estadística del Proxy Cohort")
    print("=" * 64)
    print(f"  Cohorte CSV : {args.cohort_csv}")
    print(f"  N proxy     : {args.n_proxy}")
    print(f"  Seeds       : {args.n_seeds}")
    print(f"  Alpha       : {args.alpha}")
    print("=" * 64)

    # Cargar cohorte completa
    df_full = pd.read_csv(args.cohort_csv)
    if "patient_id" in df_full.columns:
        df_full = df_full.set_index("patient_id")

    metrics = [m for m in METRICS if m in df_full.columns]
    n_full = len(df_full)
    print(f"\nCohorte completa: {n_full} pacientes")
    print(f"Métricas evaluadas: {metrics}\n")

    # Verificar normalidad en la cohorte completa
    print("── Shapiro-Wilk (normalidad en cohorte completa) ──────────────")
    normality = check_normality(df_full, metrics, args.alpha)
    for m, is_normal in normality.items():
        tag = "NORMAL" if is_normal else "NO NORMAL"
        print(f"  {m:<30s}: {tag}")
    all_normal = all(normality.values())
    test_name = "t-Student" if all_normal else "Mann-Whitney U"
    print(f"\n  → Test recomendado: {test_name}")

    # Distribución de outcomes en la cohorte completa
    print("\n── Distribución de outcomes (cohorte completa) ────────────────")
    outcome_counts = df_full["response_ratio"].apply(
        lambda r: "responder" if r < 0.5 else ("stable" if r < 1.5 else "non_responder")
    ).value_counts()
    for label, count in outcome_counts.items():
        print(f"  {label:<20s}: {count:>4d}  ({100*count/n_full:.1f}%)")

    # Correr Mann-Whitney U para N seeds distintas
    print(f"\n── Mann-Whitney U: proxy vs full ({args.n_seeds} semillas) ────────────")
    print(f"  {'Métrica':<30s} {'p_min':>8s} {'p_median':>10s} {'p_max':>8s}  {'Falla (p<α)':>12s}")
    print(f"  {'-'*70}")

    all_pass = True
    for m in metrics:
        full_vals = df_full[m].dropna().values
        p_values = []

        for seed in range(args.n_seeds):
            proxy_df = select_proxy_df(df_full, args.n_proxy, seed=seed + 1)
            proxy_vals = proxy_df[m].dropna().values

            if len(proxy_vals) < 3:
                continue

            _, p = mannwhitneyu(full_vals, proxy_vals, alternative="two-sided")
            p_values.append(p)

        if not p_values:
            continue

        p_arr = np.array(p_values)
        n_fail = int(np.sum(p_arr < args.alpha))
        pct_fail = 100 * n_fail / len(p_arr)
        status = f"{n_fail}/{len(p_arr)} ({pct_fail:.0f}%)"

        if n_fail > 0:
            all_pass = False

        print(f"  {m:<30s} {p_arr.min():>8.4f} {np.median(p_arr):>10.4f} {p_arr.max():>8.4f}  {status:>12s}")

    # Veredicto final
    print("\n" + "=" * 64)
    if all_pass:
        print("  RESULTADO: PROXY REPRESENTATIVO ✓")
        print(f"  Ninguna métrica rechaza H₀ (p > {args.alpha}) en ninguna semilla.")
        print(f"  El proxy de {args.n_proxy} pacientes es estadísticamente")
        print(f"  equivalente a la cohorte de {n_full}.")
    else:
        print("  RESULTADO: PROXY PUEDE NO SER REPRESENTATIVO ✗")
        print(f"  Algunas semillas produjeron p < {args.alpha}.")
        print(f"  Considera aumentar --n_proxy (prueba con {args.n_proxy * 2}).")
    print("=" * 64)


if __name__ == "__main__":
    main()
