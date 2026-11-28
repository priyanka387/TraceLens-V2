"""Small statistics helpers. Everything is seeded so results are reproducible."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence


def mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Sequence[Optional[float]], q: float) -> Optional[float]:
    """Linear-interpolation percentile, q in [0, 100]. None entries are skipped."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def bootstrap_ci(values: Sequence[Optional[float]], n_resamples: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> Optional[list[float]]:
    """Percentile bootstrap CI of the mean. None when fewer than 2 values."""
    vals = [v for v in values if v is not None]
    n = len(vals)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(alpha / 2 * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return [lo, hi]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval for a proportion. Unlike a bootstrap it stays honest at 0/n and n/n:
    0 breaches in 12 cases bounds the true rate below ~24%, it does not prove the rate is zero."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate_ci(values: Sequence[Optional[float]], n_resamples: int = 1000, seed: int = 0) -> Optional[list[float]]:
    """CI for a metric mean: Wilson when every value is 0 or 1 (a rate), bootstrap otherwise."""
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    if all(v in (0.0, 1.0) for v in vals):
        return wilson_ci(int(sum(vals)), len(vals))
    return bootstrap_ci(vals, n_resamples, seed=seed)


def paired_delta_ci(base: Sequence[Optional[float]], cand: Sequence[Optional[float]],
                    n_resamples: int = 1000, seed: int = 0) -> Optional[dict]:
    """Mean per-case change (cand - base) over cases present in both, with a bootstrap CI.

    `significant` is True when the CI excludes zero. Pairing removes case-difficulty
    variance, so it is far more sensitive than comparing two independent CIs.
    """
    deltas = [c - b for b, c in zip(base, cand) if b is not None and c is not None]
    if len(deltas) < 2:
        return None
    ci = bootstrap_ci(deltas, n_resamples, seed=seed)
    mu = sum(deltas) / len(deltas)
    return {"mean_delta": mu, "ci95": ci, "n": len(deltas),
            "significant": bool(ci and (ci[0] > 0 or ci[1] < 0))}
