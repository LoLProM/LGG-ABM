"""
Encoding — Gap-based representation for TMZ dose schedules.

The decision variable x is a vector of length N:
  x[0] = t_1     (time of first dose)
  x[k] = g_k     (gap between dose k and k+1, for k >= 1)

Dose times are recovered by cumulative sum:
  t_k = x[0] + sum(x[1:k])

This encoding naturally enforces:
  C1 (ordering):        gaps > 0 → cumulative sums are increasing
  C2 (min separation):  lower bounds x[k] >= min_gap
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint


def decode_gaps_to_protocol(
    x: np.ndarray,
    E_0: float = 1.0,
) -> list[tuple[float, float]]:
    """
    Convert gap vector to protocol format [(t_dose, E_0), ...].

    Parameters
    ----------
    x   : gap vector [t_1, g_1, g_2, ..., g_{N-1}]
    E_0 : fixed dose magnitude

    Returns
    -------
    Sorted list of (dose_time, magnitude) tuples.
    """
    N = len(x)
    times = np.empty(N)
    times[0] = x[0]
    for k in range(1, N):
        times[k] = times[k - 1] + x[k]
    return [(float(t), E_0) for t in times]


def protocol_to_gaps(protocol: list[tuple[float, float]]) -> np.ndarray:
    """
    Convert an existing protocol to gap encoding.
    Useful for seeding DE with reference protocols.
    """
    times = sorted(t for t, _ in protocol)
    gaps = np.empty(len(times))
    gaps[0] = times[0]
    for i in range(1, len(times)):
        gaps[i] = times[i] - times[i - 1]
    return gaps


def get_bounds(
    N: int,
    T: float = 730.0,
    min_gap: float = 1.0,
) -> list[tuple[float, float]]:
    """Return per-variable bounds for scipy DE."""
    bounds = [(0.0, T)]                       # x[0] = t_1
    bounds += [(min_gap, T)] * (N - 1)        # x[k] = gaps
    return bounds


def build_constraints(
    N: int,
    T: float = 730.0,
    min_reversal: float = 7.0,
) -> list:
    """
    Build scipy constraint objects for:
      - Horizon: sum(x) <= T   (i.e. t_N <= T)
      - C3 reversal: max(x[1:]) >= min_reversal

    Parameters
    ----------
    N             : number of doses
    T             : time horizon [days]
    min_reversal  : minimum gap required for at least one pair (C3)

    Returns
    -------
    List of scipy constraint objects.
    """
    # Horizon: t_N = sum(x) <= T
    horizon = LinearConstraint(np.ones(N), -np.inf, T)

    # C3: at least one inter-dose gap >= 7 days
    def max_gap(x):
        if len(x) <= 1:
            return 0.0
        return float(np.max(x[1:]))

    reversal = NonlinearConstraint(max_gap, min_reversal, np.inf)

    return [horizon, reversal]
