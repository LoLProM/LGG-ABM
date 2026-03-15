"""
Plots Module
============
Funciones para generar y guardar gráficas de resultados.
"""

from __future__ import annotations
from pathlib import Path
from typing import Sequence

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore


FIGURES_DIR = Path("results/figures")


def plot_time_series(
    values: Sequence[float],
    title: str = "Time Series",
    xlabel: str = "Step",
    ylabel: str = "Value",
    filename: str | None = None,
) -> None:
    """Grafica una serie de tiempo y la guarda en results/figures/."""
    if plt is None:
        raise ImportError("matplotlib is required: pip install matplotlib")

    fig, ax = plt.subplots()
    ax.plot(values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)

    if filename:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")

    plt.show()
