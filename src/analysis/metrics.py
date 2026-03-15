"""
Metrics Module
==============
Funciones para calcular métricas y estadísticas de los resultados de simulación.
"""

from __future__ import annotations
import statistics
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    return statistics.mean(values)


def std_dev(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "std": std_dev(values),
        "min": min(values),
        "max": max(values),
    }
