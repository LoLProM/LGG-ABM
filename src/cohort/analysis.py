"""
Analysis — Análisis poblacional de cohortes virtuales LGG-ABM.

Funciones para:
  1. Distribución de respuestas (bar chart)
  2. Curva de Kaplan-Meier virtual (TTP como evento)
  3. Heatmap de correlación parámetros → outcome
  4. Análisis de sensibilidad de Sobol (índices de primer orden)
  5. Clustering de fenotipos (k-means en espacio paramétrico)
  6. Exportar cohorte a CSV

Requiere: matplotlib, seaborn, pandas, scikit-learn, SALib
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from cohort.patient import VirtualPatient


# ── Construcción del DataFrame de cohorte ────────────────────────────────────

def cohort_to_dataframe(patients: list["VirtualPatient"]) -> pd.DataFrame:
    """
    Convierte la lista de VirtualPatient en un DataFrame de pandas.

    Cada fila = un paciente.
    Columnas = parámetros + métricas de outcome.
    Solo incluye pacientes con trajectory simulada.
    """
    records = [p.to_record() for p in patients if p.trajectory is not None]
    if not records:
        raise ValueError("No hay pacientes simulados en la cohorte.")
    return pd.DataFrame(records).set_index("patient_id")


def export_cohort_csv(
    patients: list["VirtualPatient"],
    path: str | Path = "results/cohort/cohort.csv",
) -> pd.DataFrame:
    """Guarda el DataFrame de la cohorte en CSV y lo retorna."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = cohort_to_dataframe(patients)
    df.to_csv(path)
    print(f"Cohorte exportada: {path}  ({len(df)} pacientes, {len(df.columns)} columnas)")
    return df


# ── 1. Distribución de respuestas ─────────────────────────────────────────────

def plot_response_distribution(
    patients: list["VirtualPatient"],
    save_path: str | Path | None = None,
) -> None:
    """
    Bar chart con la distribución de respondedores / estables / no-respondedores.
    Incluye porcentaje sobre cada barra.
    """
    import matplotlib.pyplot as plt

    labels = ["responder", "stable", "non_responder"]
    colors = ["#4CAF50", "#FF9800", "#F44336"]
    es_labels = ["Respondedor", "Estable", "No respondedor"]

    counts = {l: 0 for l in labels}
    for p in patients:
        if p.outcome is not None:
            counts[p.outcome.label] = counts.get(p.outcome.label, 0) + 1

    total = sum(counts.values())
    values = [counts[l] for l in labels]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(es_labels, values, color=colors, edgecolor="white", linewidth=1.2)

    for bar, val in zip(bars, values):
        pct = 100 * val / total if total > 0 else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{val}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_ylabel("Número de pacientes virtuales", fontsize=11)
    ax.set_title("Distribución de respuesta al tratamiento TMZ\n(Cohorte virtual LGG-ABM)", fontsize=12)
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── 2. Kaplan-Meier virtual ───────────────────────────────────────────────────

def plot_kaplan_meier(
    patients: list["VirtualPatient"],
    t_end: float = 300.0,
    save_path: str | Path | None = None,
) -> None:
    """
    Curva de Kaplan-Meier virtual usando TTP (tiempo hasta progresión) como evento.

    La progresión se define como v_T(t) > 2 * v_T(0).
    Pacientes sin progresión antes de t_end se censuran.
    """
    import matplotlib.pyplot as plt

    simulated = [p for p in patients if p.trajectory is not None]
    if not simulated:
        return

    ttps = np.array([p.time_to_progression() for p in simulated])
    events = (ttps < t_end).astype(int)   # 1 = progresión, 0 = censurado

    # Estimador Kaplan-Meier manual (sin lifelines para reducir dependencias)
    t_sorted = np.sort(np.unique(ttps[events == 1]))
    survival = []
    s = 1.0
    at_risk = len(simulated)
    t_km = [0.0]
    s_km = [1.0]

    for t in t_sorted:
        n_events = np.sum((ttps == t) & (events == 1))
        s *= (1 - n_events / at_risk)
        at_risk -= np.sum(ttps <= t)
        t_km.append(t)
        s_km.append(s)

    t_km.append(t_end)
    s_km.append(s_km[-1])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(t_km, s_km, where="post", color="#1565C0", linewidth=2.2,
            label=f"Cohorte virtual (n={len(simulated)})")

    # Marcas de censura
    censored_t = ttps[events == 0]
    ax.scatter(censored_t, [s_km[-1]] * len(censored_t),
               marker="|", color="#1565C0", s=60, zorder=5, alpha=0.7)

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="S(t) = 0.5")
    ax.set_xlabel("Tiempo [días]", fontsize=11)
    ax.set_ylabel("Probabilidad de no-progresión", fontsize=11)
    ax.set_title("Curva de Kaplan-Meier virtual\n(Tiempo hasta progresión tumoral — TTP)", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, t_end)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── 3. Heatmap de correlación parámetros → outcomes ──────────────────────────

def plot_correlation_heatmap(
    patients: list["VirtualPatient"],
    save_path: str | Path | None = None,
) -> None:
    """
    Heatmap de correlación de Spearman entre parámetros biológicos y métricas clínicas.
    Usa correlación de Spearman (robusta a no-linealidades).
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from cohort.generator import PARAM_NAMES

    df = cohort_to_dataframe(patients)
    outcome_cols = ["response_ratio", "time_to_progression",
                    "resistant_fraction", "immune_score_final"]

    available_outcomes = [c for c in outcome_cols if c in df.columns]
    available_params   = [c for c in PARAM_NAMES if c in df.columns]

    if not available_outcomes or not available_params:
        warnings.warn("No hay columnas suficientes para el heatmap.", RuntimeWarning)
        return

    corr = df[available_params].corrwith(
        df[available_outcomes], method="spearman"
    )

    # Construir matriz param × outcome
    corr_matrix = pd.DataFrame(
        {oc: df[available_params].apply(
            lambda col: col.corr(df[oc], method="spearman")
        ) for oc in available_outcomes}
    )

    outcome_labels = {
        "response_ratio":        "Ratio respuesta\nv_T(T)/v_T(0)",
        "time_to_progression":   "TTP [días]",
        "resistant_fraction":    "Fracción\nresistente",
        "immune_score_final":    "Score\ninmune final",
    }
    corr_matrix.columns = [outcome_labels.get(c, c) for c in corr_matrix.columns]

    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        annot=True, fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Correlación de Spearman"},
    )
    ax.set_title("Correlación parámetros biológicos → outcomes clínicos\n(Cohorte virtual LGG-ABM)", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Parámetro", fontsize=11)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── 4. Análisis de sensibilidad (Sobol primer orden) ─────────────────────────

def compute_sobol_indices(
    patients: list["VirtualPatient"],
    target: str = "response_ratio",
) -> pd.Series:
    """
    Estima índices de sensibilidad de Sobol de primer orden mediante
    correlaciones de rango (aproximación de Saltelli para datos pre-generados).

    Para análisis Sobol exacto se necesita un diseño Saltelli; aquí usamos
    la correlación de Spearman al cuadrado como proxy del índice S1,
    válido cuando los efectos son aproximadamente aditivos.

    Parameters
    ----------
    target : columna de outcome sobre la que calcular sensibilidad

    Returns
    -------
    pd.Series con índices S1 aproximados, ordenados de mayor a menor.
    """
    from cohort.generator import PARAM_NAMES

    df = cohort_to_dataframe(patients)
    available = [c for c in PARAM_NAMES if c in df.columns]

    if target not in df.columns:
        raise ValueError(f"Target '{target}' no encontrado en el DataFrame.")

    s1 = {}
    for param in available:
        rho = df[param].corr(df[target], method="spearman")
        s1[param] = rho ** 2   # S1 ≈ ρ² (proxy aditivo)

    return pd.Series(s1).sort_values(ascending=False)


def plot_sobol_indices(
    patients: list["VirtualPatient"],
    target: str = "response_ratio",
    save_path: str | Path | None = None,
) -> None:
    """Bar chart horizontal de índices de sensibilidad S1 para `target`."""
    import matplotlib.pyplot as plt

    s1 = compute_sobol_indices(patients, target)

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = ["#1565C0" if v > 0.05 else "#90CAF9" for v in s1.values]
    ax.barh(s1.index[::-1], s1.values[::-1], color=colors[::-1], edgecolor="white")
    ax.axvline(0.05, color="red", linestyle="--", alpha=0.6, label="Umbral S1 = 0.05")
    ax.set_xlabel("Índice de sensibilidad S1 (aprox.)", fontsize=11)
    ax.set_title(f"Análisis de sensibilidad — {target}\n(Cohorte virtual LGG-ABM)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── 5. Clustering de fenotipos ────────────────────────────────────────────────

def cluster_phenotypes(
    patients: list["VirtualPatient"],
    n_clusters: int = 4,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Identifica subgrupos (fenotipos) en la cohorte mediante k-means
    sobre el espacio paramétrico normalizado.

    Añade la columna 'cluster' al DataFrame y genera un scatter plot
    de los dos primeros componentes principales (PCA).

    Returns
    -------
    DataFrame con columna 'cluster' añadida.
    """
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from cohort.generator import PARAM_NAMES

    df = cohort_to_dataframe(patients)
    available_params = [c for c in PARAM_NAMES if c in df.columns]

    X = df[available_params].values
    X_scaled = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X_scaled)

    # Asignar cluster de vuelta a los pacientes
    for p in patients:
        if p.patient_id in df.index:
            cluster_val = df.loc[p.patient_id, "cluster"]
            if p.outcome is not None:
                p.outcome.phenotype = f"cluster_{cluster_val}_{p.outcome.label}"

    # PCA para visualización 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel izquierdo: clustering en espacio PCA
    colors_cluster = ["#1565C0", "#E53935", "#2E7D32", "#F57F17",
                      "#6A1B9A", "#00838F", "#4E342E", "#37474F"]
    for k in range(n_clusters):
        mask = df["cluster"].values == k
        axes[0].scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colors_cluster[k % len(colors_cluster)],
            label=f"Fenotipo {k}", alpha=0.6, s=15,
        )
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=10)
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=10)
    axes[0].set_title("Clustering de fenotipos (PCA)", fontsize=11)
    axes[0].legend(fontsize=9, markerscale=2)
    axes[0].grid(alpha=0.3)

    # Panel derecho: distribución de outcomes por cluster
    if "response_ratio" in df.columns:
        cluster_order = sorted(df["cluster"].unique())
        data_by_cluster = [df.loc[df["cluster"] == k, "response_ratio"].values
                           for k in cluster_order]
        bp = axes[1].boxplot(
            data_by_cluster,
            labels=[f"F{k}" for k in cluster_order],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], colors_cluster):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[1].axhline(1.0, color="gray", linestyle="--", alpha=0.5,
                        label="Sin cambio (ratio=1)")
        axes[1].set_xlabel("Fenotipo (cluster)", fontsize=10)
        axes[1].set_ylabel("Ratio de respuesta v_T(T)/v_T(0)", fontsize=10)
        axes[1].set_title("Respuesta tumoral por fenotipo", fontsize=11)
        axes[1].legend(fontsize=9)
        axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Análisis de fenotipos — Cohorte virtual LGG-ABM", fontsize=13, y=1.01)
    plt.tight_layout()
    _save_or_show(fig, save_path)

    # Resumen por cluster
    print("\nResumen por fenotipo (cluster):")
    summary = df.groupby("cluster")[["response_ratio", "time_to_progression",
                                      "resistant_fraction", "immune_score_final"]].median()
    print(summary.to_string())
    return df


# ── 6. Panel completo de análisis ────────────────────────────────────────────

def full_analysis_report(
    patients: list["VirtualPatient"],
    output_dir: str | Path = "results/cohort",
    t_end: float = 300.0,
    n_clusters: int = 4,
) -> pd.DataFrame:
    """
    Genera todas las figuras de análisis y exporta el CSV de la cohorte.

    Parameters
    ----------
    patients   : cohorte simulada y clasificada
    output_dir : directorio de salida para figuras y CSV
    t_end      : horizonte de simulación (para KM)
    n_clusters : número de fenotipos para clustering

    Returns
    -------
    DataFrame completo de la cohorte con columna 'cluster'.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n=== Análisis de Cohorte Virtual ===")

    # 1. CSV
    df = export_cohort_csv(patients, path=out / "cohort.csv")

    # 2. Distribución de respuestas
    print("Generando distribución de respuestas...")
    plot_response_distribution(patients, save_path=out / "response_distribution.png")

    # 3. Kaplan-Meier
    print("Generando curva Kaplan-Meier virtual...")
    plot_kaplan_meier(patients, t_end=t_end, save_path=out / "kaplan_meier.png")

    # 4. Heatmap de correlación
    print("Generando heatmap de correlaciones...")
    plot_correlation_heatmap(patients, save_path=out / "correlation_heatmap.png")

    # 5. Sobol
    print("Calculando índices de sensibilidad...")
    plot_sobol_indices(patients, target="response_ratio",
                       save_path=out / "sobol_response_ratio.png")
    plot_sobol_indices(patients, target="time_to_progression",
                       save_path=out / "sobol_ttp.png")

    # 6. Clustering
    print("Identificando fenotipos por clustering...")
    df = cluster_phenotypes(patients, n_clusters=n_clusters,
                            save_path=out / "phenotype_clusters.png")

    # CSV final con cluster
    df.to_csv(out / "cohort_with_clusters.csv")
    print(f"\nReporte completo guardado en: {out}/")
    return df


# ── Utilidad interna ──────────────────────────────────────────────────────────

def _save_or_show(fig, save_path: str | Path | None) -> None:
    """Guarda la figura si se especifica ruta, siempre la muestra."""
    import matplotlib.pyplot as plt
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figura guardada: {path}")
    plt.show()
    plt.close(fig)
