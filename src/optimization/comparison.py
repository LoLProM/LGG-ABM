"""
Statistical Comparison — Non-parametric testing of metaheuristic methods.

Protocol:
  1. Kruskal-Wallis H-test (global: are any methods different?)
  2. Pairwise Mann-Whitney U with Bonferroni correction
  3. Bootstrap confidence intervals for mean J*
  4. Summary table (median, IQR, mean, CI, evals, time)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path
from scipy.stats import kruskal, mannwhitneyu

from optimization.result import OptimizationResult


class StatisticalComparison:
    """Compute and report statistical comparisons between optimization methods."""

    def __init__(self, results: dict[str, list[OptimizationResult]]):
        self.results = results
        self.method_names = list(results.keys())
        self.J_values: dict[str, np.ndarray] = {
            name: np.array([r.J_optimal for r in runs])
            for name, runs in results.items()
        }

    def kruskal_wallis(self) -> tuple[float, float]:
        """
        Kruskal-Wallis H-test: are the distributions of J* different?

        Returns (H_statistic, p_value).
        """
        groups = [v for v in self.J_values.values() if len(v) >= 2]
        if len(groups) < 2:
            return 0.0, 1.0
        stat, p = kruskal(*groups)
        return float(stat), float(p)

    def pairwise_mann_whitney(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Pairwise Mann-Whitney U tests with Bonferroni correction.

        Returns DataFrame with columns:
            method_A, method_B, U_statistic, p_raw, p_corrected, significant
        """
        pairs = list(combinations(self.method_names, 2))
        n_comparisons = max(len(pairs), 1)

        rows = []
        for a, b in pairs:
            va, vb = self.J_values[a], self.J_values[b]
            if len(va) < 2 or len(vb) < 2:
                rows.append({
                    "method_A": a.upper(), "method_B": b.upper(),
                    "U_statistic": float("nan"),
                    "p_raw": float("nan"), "p_corrected": float("nan"),
                    "significant": False,
                })
                continue
            u_stat, p_raw = mannwhitneyu(va, vb, alternative="two-sided")
            p_corrected = min(p_raw * n_comparisons, 1.0)
            rows.append({
                "method_A": a.upper(),
                "method_B": b.upper(),
                "U_statistic": float(u_stat),
                "p_raw": float(p_raw),
                "p_corrected": float(p_corrected),
                "significant": p_corrected < alpha,
            })

        return pd.DataFrame(rows)

    def bootstrap_ci(
        self,
        method: str,
        n_bootstrap: int = 10_000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> tuple[float, float, float]:
        """
        Bootstrap 95% CI for mean J* of a method.

        Returns (mean, ci_lower, ci_upper).
        """
        rng = np.random.default_rng(seed)
        data = self.J_values[method]
        n = len(data)

        if n < 2:
            return float(data.mean()), float(data.min()), float(data.max())

        boot_means = np.array([
            rng.choice(data, size=n, replace=True).mean()
            for _ in range(n_bootstrap)
        ])

        ci_lo = float(np.percentile(boot_means, 100 * alpha / 2))
        ci_hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        return float(data.mean()), ci_lo, ci_hi

    def summary_table(self) -> pd.DataFrame:
        """
        Summary table with per-method statistics:
          method, n_runs, median, IQR_25, IQR_75, mean, CI_lo_95, CI_hi_95,
          best_J, worst_J, mean_evals, mean_time_s
        """
        rows = []
        for name in self.method_names:
            J = self.J_values[name]
            runs = self.results[name]
            mean_val, ci_lo, ci_hi = self.bootstrap_ci(name)
            rows.append({
                "method": name.upper(),
                "n_runs": len(J),
                "median": float(np.median(J)),
                "IQR_25": float(np.percentile(J, 25)),
                "IQR_75": float(np.percentile(J, 75)),
                "mean": mean_val,
                "CI_lo_95": ci_lo,
                "CI_hi_95": ci_hi,
                "best_J": float(J.min()),
                "worst_J": float(J.max()),
                "mean_evals": float(np.mean([r.n_function_evals for r in runs])),
                "mean_time_s": float(np.mean([r.wall_time_seconds for r in runs])),
            })

        return pd.DataFrame(rows).sort_values("median").reset_index(drop=True)

    def save_report(self, output_dir: str | Path) -> None:
        """Save all statistical outputs to the output directory."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Summary table
        summary = self.summary_table()
        summary.to_csv(out / "method_summary.csv", index=False)

        # Kruskal-Wallis
        H, p = self.kruskal_wallis()

        # Pairwise tests
        pairwise = self.pairwise_mann_whitney()
        pairwise.to_csv(out / "pairwise_mann_whitney.csv", index=False)

        # Full report JSON
        report = {
            "kruskal_wallis": {
                "H_statistic": H,
                "p_value": p,
                "significant_0.05": p < 0.05,
            },
            "n_methods": len(self.method_names),
            "methods": [m.upper() for m in self.method_names],
        }
        with open(out / "statistical_report.json", "w") as f:
            json.dump(report, f, indent=2)

        print(f"\n  Reportes estadisticos guardados en {out}/")
