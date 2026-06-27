"""
Analysis — Post-optimization visualization and comparison.

Generates (single-method):
  1. Convergence curve (J* vs generation)
  2. Protocol comparison bar chart
  3. Optimal dose schedule (stem plot)
  4. Gap distribution histogram
  5. Summary CSV table

Generates (multi-method):
  6. Convergence overlay (median + IQR band per method)
  7. Boxplot comparison of J* across methods
  8. Full multi-method report with statistical comparison
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from optimization.result import OptimizationResult


def plot_convergence(
    history: list[float],
    save_path: str | Path | None = None,
    title: str = "Convergencia del algoritmo DE",
) -> None:
    """Plot best J vs generation number."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(history) + 1), history, color="#1565C0", linewidth=2)
    ax.set_xlabel("Generacion", fontsize=11)
    ax.set_ylabel(r"$J^* = \overline{v_T}(T)$", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_protocol_comparison(
    opt_J: float,
    ref_results: dict[str, float],
    opt_label: str = "DE*",
    save_path: str | Path | None = None,
) -> None:
    """
    Bar chart comparing J(u*) vs J(u_ref) for all reference protocols.
    Sorted by performance (lower = better).
    """
    all_results = {opt_label: opt_J, **ref_results}
    sorted_items = sorted(all_results.items(), key=lambda x: x[1])
    names = [k for k, _ in sorted_items]
    values = [v for _, v in sorted_items]

    colors = ["#E53935" if n == opt_label else "#1565C0" for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, values, color=colors, edgecolor="white")
    ax.set_xlabel(r"$J(\mathbf{u}) = \overline{v_T}(T)$", fontsize=11)
    ax.set_title(
        "Comparacion: protocolo optimizado vs referencias", fontsize=12
    )

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(
            val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9,
        )

    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_dose_schedule(
    protocol: list[tuple[float, float]],
    title: str = "Esquema de dosificacion optimizado",
    save_path: str | Path | None = None,
) -> None:
    """Stem plot of dose times over the horizon."""
    times = [t for t, _ in protocol]
    magnitudes = [e for _, e in protocol]

    fig, ax = plt.subplots(figsize=(12, 3))
    markerline, stemlines, baseline = ax.stem(
        times, magnitudes, linefmt="C0-", markerfmt="C0o", basefmt="k-"
    )
    plt.setp(stemlines, linewidth=0.8)
    plt.setp(markerline, markersize=4)
    ax.set_xlabel("Tiempo [dias]", fontsize=11)
    ax.set_ylabel(r"$E_0$", fontsize=11)
    ax.set_title(f"{title} ({len(protocol)} dosis)", fontsize=12)
    ax.set_ylim(0, 1.3)
    ax.set_xlim(-10, max(times) + 30)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_gap_distribution(
    gaps: np.ndarray,
    save_path: str | Path | None = None,
) -> None:
    """Histogram of inter-dose gaps in the optimal schedule."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gaps[1:], bins=30, color="#1565C0", edgecolor="white", alpha=0.8)
    ax.axvline(
        7.0, color="red", linestyle="--", alpha=0.7,
        label="Ventana de reversion (7 dias)",
    )
    ax.axvline(
        1.0, color="orange", linestyle="--", alpha=0.7,
        label="Separacion minima (1 dia)",
    )
    ax.set_xlabel("Intervalo entre dosis [dias]", fontsize=11)
    ax.set_ylabel("Frecuencia", fontsize=11)
    ax.set_title("Distribucion de intervalos en protocolo optimizado", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def generate_optimization_report(
    opt_result,
    ref_results: dict[str, float],
    output_dir: str | Path = "results/optimization",
) -> None:
    """Generate full report: convergence, comparison, schedule, gaps."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save result JSON
    opt_result.save(out / "optimization_result.json")

    # 1. Convergence
    if opt_result.convergence_history:
        plot_convergence(
            opt_result.convergence_history,
            save_path=out / "convergence.png",
        )

    # 2. Protocol comparison
    plot_protocol_comparison(
        opt_result.J_optimal, ref_results,
        save_path=out / "protocol_comparison.png",
    )

    # 3. Dose schedule
    plot_dose_schedule(
        opt_result.optimal_protocol,
        save_path=out / "optimal_schedule.png",
    )

    # 4. Gap distribution
    plot_gap_distribution(
        np.array(opt_result.optimal_x),
        save_path=out / "gap_distribution.png",
    )

    # 5. Summary table
    summary = {"DE_optimal": opt_result.J_optimal}
    summary.update(ref_results)
    df = pd.DataFrame.from_dict(summary, orient="index", columns=["J"])
    df = df.sort_values("J")

    c28_key = "C28_6cyc"
    if c28_key in df.index:
        j_c28 = df.loc[c28_key, "J"]
        df["mejora_vs_C28_%"] = (j_c28 - df["J"]) / j_c28 * 100
    else:
        df["mejora_vs_C28_%"] = float("nan")

    df.to_csv(out / "comparison_table.csv")
    print(f"\nTabla de comparacion guardada en {out / 'comparison_table.csv'}")
    print(df.to_string())


# ── Multi-method visualizations ──────────────────────────────────────────────

METHOD_COLORS = {
    "DE": "#1565C0",
    "PSO": "#E53935",
    "SA": "#43A047",
    "ACO": "#FB8C00",
}


def _color_for(method: str) -> str:
    return METHOD_COLORS.get(method.upper(), "#757575")


def plot_convergence_overlay(
    results: dict[str, list[OptimizationResult]],
    save_path: str | Path | None = None,
    title: str = "Convergencia: comparacion de metodos",
    penalty_threshold: float = 10.0,
) -> None:
    """
    Overlay convergence curves for multiple methods.

    For each method plots the median convergence with IQR band
    across all runs. Values above penalty_threshold are treated as
    infeasible (penalized) and replaced by the previous best, so the
    y-axis stays in the biologically meaningful range (~0.3-1.2).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for method_name, runs in results.items():
        histories = [r.convergence_history for r in runs if r.convergence_history]
        if not histories:
            continue

        # Strip penalty-inflated values: clip each history to feasible range
        cleaned = []
        for h in histories:
            arr = np.array(h, dtype=float)
            # Replace penalized values (>threshold) with running minimum of
            # feasible values seen so far, or the first feasible value
            feasible_mask = arr <= penalty_threshold
            if not np.any(feasible_mask):
                continue  # entire run infeasible — skip
            first_feasible = arr[feasible_mask][0]
            clean = arr.copy()
            for i, v in enumerate(clean):
                if v > penalty_threshold:
                    clean[i] = clean[i - 1] if i > 0 else first_feasible
            # Enforce monotone decreasing (best-so-far)
            for i in range(1, len(clean)):
                if clean[i] > clean[i - 1]:
                    clean[i] = clean[i - 1]
            cleaned.append(clean)

        if not cleaned:
            continue

        # Align to the shortest history length
        min_len = min(len(h) for h in cleaned)
        aligned = np.array([h[:min_len] for h in cleaned])

        median = np.median(aligned, axis=0)
        q25 = np.percentile(aligned, 25, axis=0)
        q75 = np.percentile(aligned, 75, axis=0)
        iters = np.arange(1, min_len + 1)

        color = _color_for(method_name)
        label = f"{method_name.upper()} (mediana, n={len(cleaned)})"
        ax.plot(iters, median, color=color, linewidth=2, label=label)
        ax.fill_between(iters, q25, q75, color=color, alpha=0.15,
                        label=f"_{method_name}_IQR")

    ax.set_xlabel("Iteracion / Evaluacion", fontsize=11)
    ax.set_ylabel(r"Mejor $J^*$ acumulado $= \overline{v_T}(T)$", fontsize=11)
    ax.set_title(title, fontsize=12)

    # Y-axis: enforce biologically meaningful range
    ax.set_ylim(bottom=0.0)
    ymax = ax.get_ylim()[1]
    if ymax > 2.0:
        ax.set_ylim(top=2.0)

    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_boxplot_comparison(
    results: dict[str, list[OptimizationResult]],
    ref_results: dict[str, float] | None = None,
    save_path: str | Path | None = None,
    title: str = "Distribucion de J* por metodo",
) -> None:
    """
    One subplot per method: boxplot + jittered individual points + bootstrap CI
    + horizontal reference lines. Shared y-axis to allow direct comparison.
    """
    method_names = list(results.keys())
    n_methods = len(method_names)

    fig, axes = plt.subplots(
        1, n_methods,
        figsize=(4.5 * n_methods, 6),
        sharey=True,
    )
    if n_methods == 1:
        axes = [axes]

    # Pre-compute global y limits — exclude C28 to avoid axis compression
    all_J = [r.J_optimal for runs in results.values() for r in runs]
    ref_relevant = {k: v for k, v in (ref_results or {}).items() if k != 'C28_6cyc'}
    if ref_relevant:
        all_J += list(ref_relevant.values())
    y_min = min(all_J) * 0.97
    y_max = max(all_J) * 1.04

    rng = np.random.default_rng(42)

    for ax, method in zip(axes, method_names):
        data = np.array([r.J_optimal for r in results[method]])
        color = _color_for(method)

        # Boxplot
        bp = ax.boxplot(
            [data],
            positions=[0],
            widths=0.4,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
            whiskerprops=dict(linewidth=1.2, color="#555"),
            capprops=dict(linewidth=1.2, color="#555"),
            flierprops=dict(marker=""),
            showfliers=False,
        )
        bp["boxes"][0].set_facecolor(color)
        bp["boxes"][0].set_alpha(0.55)

        # Jittered individual points
        jitter = rng.uniform(-0.08, 0.08, size=len(data))
        ax.scatter(jitter, data, color=color, edgecolors="black",
                   linewidths=0.6, s=55, zorder=5, alpha=0.9)

        # Bootstrap 95% CI for the mean
        boots = np.array([
            rng.choice(data, size=len(data), replace=True).mean()
            for _ in range(10_000)
        ])
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        ax.errorbar(0, data.mean(), yerr=[[data.mean() - ci_lo],
                                           [ci_hi - data.mean()]],
                    fmt="D", color="black", capsize=5, capthick=1.5,
                    markersize=6, zorder=6, label=f"Media ± IC95%")

        # Reference protocol lines (skip C28 – out of range, shown as text)
        if ref_results:
            ref_palette = {
                'ID14': ("#E65100", "ID14"),
                'ID21': ("#F57F17", "ID21"),
                'ID7':  ("#9E9E9E", "ID7"),
                'ID28': ("#BDBDBD", "ID28"),
            }
            for ref_key, ref_J in ref_results.items():
                if ref_key == 'C28_6cyc':
                    # Annotate outside y range instead of drawing a line
                    ax.text(0, y_max * 0.995,
                            f"C28: {ref_J:.4f} ↑ (fuera de escala)",
                            ha='center', va='top', fontsize=7,
                            color='#B71C1C', style='italic')
                    continue
                col, lbl = ref_palette.get(ref_key, ("#9E9E9E", ref_key))
                ax.axhline(ref_J, color=col, linestyle="--",
                           linewidth=1.2, alpha=0.75, label=f"{lbl}: {ref_J:.4f}")

        # Annotations: best & median
        ax.text(0.52, data.min(), f"min={data.min():.4f}",
                transform=ax.get_yaxis_transform(), va="bottom",
                fontsize=7.5, color="#333")
        ax.text(0.52, np.median(data), f"med={np.median(data):.4f}",
                transform=ax.get_yaxis_transform(), va="bottom",
                fontsize=7.5, color="#333")

        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([])
        ax.set_title(method.upper(), fontsize=13, fontweight="bold", color=color)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right", "bottom"]].set_visible(False)

        if ax is axes[0]:
            ax.set_ylabel(r"$J^* = \overline{v_T}(730\,\text{d})$", fontsize=11)
            ax.legend(fontsize=7, loc="upper right", framealpha=0.8)

    fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def generate_multimethod_report(
    results: dict[str, list[OptimizationResult]],
    ref_results: dict[str, float],
    output_dir: str | Path = "results/optimization",
) -> None:
    """
    Generate full multi-method report:
      - Per-method best result JSON + dose schedule
      - Convergence overlay
      - Boxplot comparison
      - Statistical comparison (Kruskal-Wallis, Mann-Whitney, bootstrap CI)
    """
    from optimization.comparison import StatisticalComparison

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save individual best results per method + all runs
    for method_name, runs in results.items():
        best_run = min(runs, key=lambda r: r.J_optimal)
        method_dir = out / method_name.lower()
        method_dir.mkdir(parents=True, exist_ok=True)
        best_run.save(method_dir / "best_result.json")

        # Save all runs individually for later reloading with IQR bands
        for i, run in enumerate(runs):
            run.save(method_dir / f"run_{i:02d}.json")

        plot_dose_schedule(
            best_run.optimal_protocol,
            title=f"Esquema optimizado — {method_name.upper()}",
            save_path=method_dir / "optimal_schedule.png",
        )
        if best_run.optimal_x:
            plot_gap_distribution(
                np.array(best_run.optimal_x),
                save_path=method_dir / "gap_distribution.png",
            )

    # Convergence overlay
    plot_convergence_overlay(
        results, save_path=out / "convergence_overlay.png",
    )

    # Boxplot comparison
    plot_boxplot_comparison(
        results, ref_results=ref_results,
        save_path=out / "boxplot_comparison.png",
    )

    # Statistical comparison
    comparison = StatisticalComparison(results)
    comparison.save_report(out)

    # Summary: best J per method + refs
    summary = {}
    for method_name, runs in results.items():
        best = min(r.J_optimal for r in runs)
        summary[method_name.upper() + "_best"] = best
    summary.update(ref_results)
    df = pd.DataFrame.from_dict(summary, orient="index", columns=["J"])
    df = df.sort_values("J")

    c28_key = "C28_6cyc"
    if c28_key in df.index:
        j_c28 = df.loc[c28_key, "J"]
        df["mejora_vs_C28_%"] = (j_c28 - df["J"]) / j_c28 * 100
    else:
        df["mejora_vs_C28_%"] = float("nan")

    df.to_csv(out / "comparison_table.csv")
    print(f"\n  Tabla de comparacion guardada en {out / 'comparison_table.csv'}")
    print(df.to_string())

    # Print summary table from StatisticalComparison
    summary_df = comparison.summary_table()
    print(f"\n  Resumen estadistico por metodo:")
    print(summary_df.to_string(index=False))


def load_all_runs(
    output_dir: str | Path = "results/optimization",
    methods: list[str] | None = None,
) -> dict[str, list[OptimizationResult]]:
    """
    Load all saved runs from output_dir/<method>/run_XX.json.
    Falls back to best_result.json if individual runs are not found.

    Parameters
    ----------
    output_dir : directory where generate_multimethod_report saved results
    methods    : list of method names to load (e.g. ['de', 'pso', 'sa']).
                 If None, auto-detects from subdirectories.

    Returns
    -------
    dict mapping method name (uppercase) -> list of OptimizationResult
    """
    out = Path(output_dir)

    if methods is None:
        methods = [
            d.name for d in out.iterdir()
            if d.is_dir() and (d / "best_result.json").exists()
        ]

    results: dict[str, list[OptimizationResult]] = {}
    for method in methods:
        method_dir = out / method.lower()
        run_files = sorted(method_dir.glob("run_*.json"))

        if run_files:
            runs = [OptimizationResult.load(f) for f in run_files]
        elif (method_dir / "best_result.json").exists():
            runs = [OptimizationResult.load(method_dir / "best_result.json")]
        else:
            continue

        results[method.upper()] = runs
        print(f"  {method.upper()}: {len(runs)} run(s) cargados")

    return results


def _save_or_show(fig, save_path):
    """Save figure if path provided. Always close."""
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figura guardada: {path}")
    plt.close(fig)
