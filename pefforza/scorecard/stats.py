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


def _binomial_cdf(n: int, p: float) -> list[float]:
    """``cdf[k] = P(B <= k)`` for ``B ~ Binomial(n, p)``, 0 < p < 1, in log space."""
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n = math.lgamma(n + 1)
    total, cdf = 0.0, []
    for k in range(n + 1):
        total += math.exp(
            log_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
        )
        cdf.append(min(total, 1.0))
    return cdf


def percentile_ci(
    values: Sequence[float], q: float, confidence: float = 0.95
) -> tuple[float | None, float | None]:
    """Distribution-free confidence interval for the ``q``-th percentile.

    The exact order-statistic interval: the number of samples below the true
    percentile is Binomial(n, q/100), so the interval runs from the l-th to
    the u-th smallest value, with l and u its two-sided quantiles. No shape
    is assumed, which suits heavy-tailed timings. A bound is None when the
    sample is too small to give one (a p99 from 183 moves has no upper bound).
    """
    if not values:
        raise ValueError("no values")
    if not 0 < q < 100:
        raise ValueError("q must be in (0, 100)")
    ordered = sorted(values)
    n = len(ordered)
    tail = (1 - confidence) / 2
    cdf = _binomial_cdf(n, q / 100)
    # P(x_(j) <= true percentile) = P(B >= j) = 1 - cdf[j - 1].
    lower = max((j for j in range(1, n + 1) if cdf[j - 1] <= tail), default=None)
    upper = next((j for j in range(1, n + 1) if cdf[j - 1] >= 1 - tail), None)
    return (
        None if lower is None else ordered[lower - 1],
        None if upper is None else ordered[upper - 1],
    )


__all__ = ["Z95", "percentile", "percentile_ci", "wilson", "zero_failure_bound"]
