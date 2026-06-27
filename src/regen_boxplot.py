"""Regenera el boxplot comparativo: 3 imágenes separadas (una por método)."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimization.result import OptimizationResult

# ── Paleta ────────────────────────────────────────────────────────────────────
METHOD_COLOR = {"de": "#1565C0", "pso": "#2E7D32", "sa": "#B71C1C"}
METHOD_LABEL = {"de": "DE — Evolución Diferencial",
                "pso": "PSO — Enjambre de Partículas",
                "sa": "SA — Recocido Simulado"}
REF_PALETTE  = {
    "ID14":     ("#E65100", "ID14"),
    "ID21":     ("#F57F17", "ID21"),
    "ID7":      ("#9E9E9E", "ID7"),
    "ID28":     ("#BDBDBD", "ID28"),
}

# ── Cargar datos ───────────────────────────────────────────────────────────────
methods = ['de', 'pso', 'sa']
results = {}
for m in methods:
    runs = [OptimizationResult.load(f)
            for f in sorted(Path(f'results/optimization/{m}').glob('run_*.json'))]
    if runs:
        results[m] = runs
        print(f"{m.upper()}: {len(runs)} corridas → J = {[f'{r.J_optimal:.4f}' for r in runs]}")

ref_results = {'C28_6cyc': 0.9880, 'ID14': 0.3226, 'ID21': 0.3161}
print(f"Referencias: {ref_results}")

rng = np.random.default_rng(42)

# ── Una figura por método ──────────────────────────────────────────────────────
for m in methods:
    data = np.array([r.J_optimal for r in results[m]])
    color = METHOD_COLOR[m]

    # y-limits ajustados a los datos de ESTE método
    margin = (data.max() - data.min()) * 0.6 + 0.002
    y_min = data.min() - margin
    y_max = data.max() + margin

    fig, ax = plt.subplots(figsize=(5, 6))

    # Boxplot
    bp = ax.boxplot(
        [data], positions=[0], widths=0.35, patch_artist=True,
        medianprops=dict(color="black", linewidth=2.2),
        whiskerprops=dict(linewidth=1.4, color="#444"),
        capprops=dict(linewidth=1.4, color="#444"),
        showfliers=False,
    )
    bp["boxes"][0].set_facecolor(color)
    bp["boxes"][0].set_alpha(0.45)

    # Puntos individuales con jitter
    jitter = rng.uniform(-0.07, 0.07, size=len(data))
    ax.scatter(jitter, data, color=color, edgecolors="black",
               linewidths=0.7, s=70, zorder=5, alpha=0.95,
               label="Corridas individuales")

    # Bootstrap CI 95% para la media
    boots = np.array([
        rng.choice(data, size=len(data), replace=True).mean()
        for _ in range(10_000)
    ])
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    ax.errorbar(0, data.mean(),
                yerr=[[data.mean() - ci_lo], [ci_hi - data.mean()]],
                fmt="D", color="black", capsize=6, capthick=1.8,
                markersize=7, zorder=6, label=f"Media ± IC 95%\n({data.mean():.4f})")

    # Líneas de referencia (sin C28 para no comprimir escala)
    ref_lines_added = False
    for ref_key, ref_J in ref_results.items():
        if ref_key == 'C28_6cyc':
            if y_min <= ref_J <= y_max:
                ax.axhline(ref_J, color="#B71C1C", linestyle=":", linewidth=1.5,
                           alpha=0.8, label=f"C28: {ref_J:.4f}")
            else:
                ax.annotate(f"C28 = {ref_J:.4f} ↑ (fuera de escala)",
                            xy=(0.5, 0.98), xycoords='axes fraction',
                            ha='center', va='top', fontsize=8,
                            color='#B71C1C', style='italic')
            continue
        col, lbl = REF_PALETTE.get(ref_key, ("#9E9E9E", ref_key))
        if y_min <= ref_J <= y_max:
            ax.axhline(ref_J, color=col, linestyle="--", linewidth=1.4,
                       alpha=0.85, label=f"{lbl}: {ref_J:.4f}")
            ref_lines_added = True

    # Anotaciones min / mediana / max
    for val, txt in [(data.min(), f"mín={data.min():.4f}"),
                     (np.median(data), f"med={np.median(data):.4f}"),
                     (data.max(), f"máx={data.max():.4f}")]:
        ax.text(0.25, val, txt, va='center', ha='left',
                fontsize=8.5, color="#222",
                transform=ax.get_yaxis_transform())

    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([])
    ax.set_ylabel(r"$J^* = \overline{v_T}(730\,\text{d})$", fontsize=12)
    ax.set_title(METHOD_LABEL[m], fontsize=12, fontweight="bold", color=color, pad=10)
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.85)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right", "bottom"]].set_visible(False)

    plt.tight_layout()
    out = Path(f'results/optimization/boxplot_{m}.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Copiar a figures/
    dst = Path(f'docs/thesis/figures/boxplot_{m}.png')
    import shutil; shutil.copy(out, dst)
    print(f"Guardado: {out}  →  {dst}")
