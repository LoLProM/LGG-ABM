"""
Comparator — Validación cruzada ODE ↔ PhysiCell.

Superpone las trayectorias del solver ODE (variables de estado normalizadas)
con las series de población celular de PhysiCell para los mismos parámetros.

Métricas de convergencia:
  RMSE normalizado = RMSE(ODE, PC) / (max(ODE) - min(ODE) + ε)
  Si RMSE_norm < 0.10 → convergencia (≤10% divergencia)
  Si RMSE_norm > 0.25 → la estructura espacial importa (argumento de tesis)

Paneles de comparación por paciente:
  A: Carga tumoral total v_T(t) ODE vs N_tumor(t)/N0 PhysiCell
  B: Fracción resistente v_R/v_T ODE vs N_resistant/N_tumor PhysiCell
  C: Inmunidad I(t) ODE vs N_immune(t)/N0_immune PhysiCell
  D: Mínimo tumoral (profundidad de respuesta) — barras comparativas
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ── Métrica de convergencia ───────────────────────────────────────────────────

def normalized_rmse(ode_series: np.ndarray, pc_series: np.ndarray) -> float:
    """
    RMSE normalizado entre dos series temporales interpoladas a la misma grilla.

    Ambas series deben estar normalizadas (0–1 o misma escala).
    """
    # Interpolar a la longitud menor
    n = min(len(ode_series), len(pc_series))
    ode_r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ode_series)), ode_series)
    pc_r  = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(pc_series)),  pc_series)

    rmse  = float(np.sqrt(np.mean((ode_r - pc_r) ** 2)))
    denom = float(np.max(ode_r) - np.min(ode_r)) + 1e-10
    return rmse / denom


# ── Comparación principal ─────────────────────────────────────────────────────

def compare_ode_physicell(
    ode_result: dict,
    pc_df: pd.DataFrame,
    patient_label: str = "paciente",
    save_path: str | Path | None = None,
) -> dict:
    """
    Genera el panel de comparación ODE vs PhysiCell y calcula las métricas.

    Parameters
    ----------
    ode_result    : dict de run_simulation() con claves 't', 'y'
    pc_df         : DataFrame de read_physicell_output()
    patient_label : nombre del fenotipo para el título
    save_path     : ruta para guardar la figura (None = solo mostrar)

    Returns
    -------
    dict con métricas: rmse_tumor, rmse_resistant, rmse_immune, convergence
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    # ── Datos ODE ────────────────────────────────────────────────────────
    t_ode   = ode_result["t"]                               # días
    y       = ode_result["y"]
    vS, vD, vPI, vP, vR = y[0], y[1], y[2], y[3], y[4]
    I_ode   = y[5]
    vT_ode  = vS + vD + vPI + vP + vR                      # carga tumoral total
    vR_frac = vR / np.maximum(vT_ode, 1e-10)               # fracción resistente

    # ── Datos PhysiCell ───────────────────────────────────────────────────
    required_cols = {"time_days", "n_total_tumor", "n_resistant", "n_immune"}
    if pc_df.empty or not required_cols.issubset(pc_df.columns):
        print(f"  [{patient_label}] Sin datos PhysiCell válidos — omitiendo comparación.")
        return {
            "patient_label":   patient_label,
            "rmse_tumor":      float("nan"),
            "rmse_resistant":  float("nan"),
            "rmse_immune":     float("nan"),
            "rmse_mean":       float("nan"),
            "convergence":     "no_data",
            "has_physicell":   False,
            "min_tumor_ode":   float(np.min(vT_ode)),
            "min_tumor_pc":    float("nan"),
        }
    t_pc       = pc_df["time_days"].values
    N_tumor    = pc_df["n_total_tumor"].values.astype(float)
    N_res      = pc_df["n_resistant"].values.astype(float)
    N_imm      = pc_df["n_immune"].values.astype(float)
    N0_tumor   = max(N_tumor[0], 1.0)
    N0_imm     = max(N_imm[0], 1.0)

    # Normalizar PhysiCell a la misma escala que ODE (ambos =1 en t=0)
    vT_pc   = N_tumor / N0_tumor
    vR_frac_pc = N_res / np.maximum(N_tumor, 1)
    I_pc    = N_imm / N0_imm * float(I_ode[0])  # reescalar a escala ODE

    # ── Interpolación a grilla común ──────────────────────────────────────
    t_min = min(t_ode[0],  t_pc[0]  if len(t_pc) > 0 else t_ode[0])
    t_max = min(t_ode[-1], t_pc[-1] if len(t_pc) > 0 else t_ode[-1])
    t_common = np.linspace(t_min, t_max, 200)

    vT_ode_i   = np.interp(t_common, t_ode, vT_ode)
    vR_frac_i  = np.interp(t_common, t_ode, vR_frac)
    I_ode_i    = np.interp(t_common, t_ode, I_ode)

    vT_pc_i    = np.interp(t_common, t_pc, vT_pc)    if len(t_pc) > 1 else np.full_like(t_common, np.nan)
    vRf_pc_i   = np.interp(t_common, t_pc, vR_frac_pc) if len(t_pc) > 1 else np.full_like(t_common, np.nan)
    I_pc_i     = np.interp(t_common, t_pc, I_pc)     if len(t_pc) > 1 else np.full_like(t_common, np.nan)

    # ── Métricas ──────────────────────────────────────────────────────────
    has_pc = len(t_pc) > 1
    rmse_tumor    = normalized_rmse(vT_ode_i,  vT_pc_i)   if has_pc else float("nan")
    rmse_resistant= normalized_rmse(vR_frac_i, vRf_pc_i)  if has_pc else float("nan")
    rmse_immune   = normalized_rmse(I_ode_i,   I_pc_i)    if has_pc else float("nan")
    rmse_mean     = float(np.nanmean([rmse_tumor, rmse_resistant, rmse_immune]))
    convergence   = rmse_mean < 0.10 if has_pc else None

    # ── Figura ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32)

    colors = {"ode": "#1565C0", "pc": "#C62828"}
    lw     = 2.0

    # Panel A — Carga tumoral
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(t_ode,    vT_ode,  color=colors["ode"], lw=lw, label="ODE (poblacional)")
    if has_pc:
        ax_a.plot(t_pc, vT_pc,   color=colors["pc"],  lw=lw, ls="--", label="PhysiCell (espacial)")
    ax_a.set_ylabel(r"Carga tumoral $v_T = v_S+v_D+v_{PI}+v_P+v_R$", fontsize=9)
    ax_a.set_title(f"A — Carga tumoral total  (RMSE={rmse_tumor:.3f})", fontsize=10)
    _format_ax(ax_a)

    # Panel B — Fracción resistente
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(t_ode,    vR_frac,    color=colors["ode"], lw=lw, label="ODE")
    if has_pc:
        ax_b.plot(t_pc, vR_frac_pc, color=colors["pc"],  lw=lw, ls="--", label="PhysiCell")
    ax_b.set_ylabel(r"Fracción resistente $v_R / v_T$", fontsize=9)
    ax_b.set_title(f"B — Resistencia  (RMSE={rmse_resistant:.3f})", fontsize=10)
    _format_ax(ax_b)

    # Panel C — Inmunidad CD8+
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.plot(t_ode,    I_ode, color=colors["ode"], lw=lw, label="ODE")
    if has_pc:
        ax_c.plot(t_pc, I_pc,  color=colors["pc"],  lw=lw, ls="--", label="PhysiCell")
    ax_c.set_xlabel("Tiempo [días]", fontsize=9)
    ax_c.set_ylabel(r"Linfocitos CD8$^+$ ($I$)", fontsize=9)
    ax_c.set_title(f"C — Inmunidad CD8+  (RMSE={rmse_immune:.3f})", fontsize=10)
    _format_ax(ax_c)

    # Panel D — Métricas de convergencia
    ax_d = fig.add_subplot(gs[1, 1])
    metric_names  = ["Tumor\ntotal", "Fracción\nresistente", "Inmunidad\nCD8+"]
    metric_values = [rmse_tumor, rmse_resistant, rmse_immune]
    bar_colors    = [("#4CAF50" if v < 0.10 else ("#FF9800" if v < 0.25 else "#F44336"))
                     for v in metric_values]
    bars = ax_d.bar(metric_names, metric_values, color=bar_colors, edgecolor="white")
    for bar, val in zip(bars, metric_values):
        ax_d.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                  f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_d.axhline(0.10, color="#4CAF50", ls="--", lw=1.5, label="Convergencia (<0.10)")
    ax_d.axhline(0.25, color="#F44336", ls="--", lw=1.5, label="Divergencia (>0.25)")
    ax_d.set_ylabel("RMSE normalizado", fontsize=9)
    ax_d.set_title("D — Métricas de convergencia ODE↔PhysiCell", fontsize=10)
    ax_d.legend(fontsize=8)
    ax_d.set_ylim(0, max(0.5, max(v for v in metric_values if not np.isnan(v)) * 1.3))
    ax_d.grid(axis="y", alpha=0.3)
    ax_d.spines[["top", "right"]].set_visible(False)

    # Etiqueta de convergencia global
    if convergence is not None:
        conv_label = "CONVERGENTE" if convergence else "DIVERGENTE (estructura espacial importa)"
        conv_color = "#2E7D32"     if convergence else "#B71C1C"
        fig.text(0.5, 0.01, f"Veredicto: {conv_label}  (RMSE medio = {rmse_mean:.3f})",
                 ha="center", fontsize=11, fontweight="bold", color=conv_color)

    fig.suptitle(
        f"Validación cruzada ODE ↔ PhysiCell — {patient_label}\n"
        f"Protocolo TMZ, t_end = {t_ode[-1]:.0f} días",
        fontsize=13, y=1.01,
    )

    plt.tight_layout()
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"  Figura guardada: {p}")
    plt.show()
    plt.close(fig)

    return {
        "patient_label":   patient_label,
        "rmse_tumor":      rmse_tumor,
        "rmse_resistant":  rmse_resistant,
        "rmse_immune":     rmse_immune,
        "rmse_mean":       rmse_mean,
        "convergence":     convergence,
        "has_physicell":   has_pc,
    }


# ── Comparación de múltiples fenotipos ────────────────────────────────────────

def compare_all_phenotypes(
    ode_results: dict[str, dict],
    pc_results:  dict[str, pd.DataFrame],
    output_dir:  str | Path = "results/physicell/comparison",
) -> pd.DataFrame:
    """
    Ejecuta compare_ode_physicell para cada fenotipo y guarda un CSV resumen.

    Parameters
    ----------
    ode_results : {label: dict de run_simulation()}
    pc_results  : {label: DataFrame de read_physicell_output()}
    output_dir  : directorio de salida

    Returns
    -------
    DataFrame con métricas de convergencia por fenotipo.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for label in ode_results:
        pc_df = pc_results.get(label, pd.DataFrame())
        ode_r = ode_results[label]
        print(f"\nComparando fenotipo: {label}")
        metrics = compare_ode_physicell(
            ode_result    = ode_r,
            pc_df         = pc_df,
            patient_label = label,
            save_path     = out / f"comparison_{label}.png",
        )
        records.append(metrics)

    df_summary = pd.DataFrame(records)
    df_summary.to_csv(out / "convergence_summary.csv", index=False)
    print(f"\nResumen de convergencia guardado: {out}/convergence_summary.csv")
    print(df_summary[["patient_label", "rmse_tumor", "rmse_resistant",
                       "rmse_immune", "rmse_mean", "convergence"]].to_string(index=False))
    return df_summary


# ── Helper ────────────────────────────────────────────────────────────────────

def _format_ax(ax) -> None:
    ax.set_xlabel("Tiempo [días]", fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
