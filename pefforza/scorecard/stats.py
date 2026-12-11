"""Small, dependency-free statistics for scorecard metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

# Two-sided 95% normal quantile.
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes out of ``n`` trials.

    Unlike the normal approximation it stays inside [0, 1] and behaves at
    k = 0 and k = n, which is exactly where a near-perfect engine lives.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The endpoints are exact at k = 0 and k = n; avoid 0.9999999999999999.
    lower = 0.0 if k == 0 else max(0.0, centre - half)
    upper = 1.0 if k == n else min(1.0, centre + half)
    return lower, upper


def zero_failure_bound(n: int) -> float:
    """Upper 95% bound on the failure rate after ``n`` trials with no failure.

    The exact one-sided bound 1 - 0.05^(1/n), close to the "rule of three"
    3/n for large n.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    return 1 - 0.05 ** (1 / n)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in [0, 100]) of non-empty ``values``."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


__all__ = ["Z95", "percentile", "wilson", "zero_failure_bound"]
