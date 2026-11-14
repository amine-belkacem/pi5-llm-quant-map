"""Small statistics helpers used everywhere results are reported.

Kept dependency-free on purpose: these functions decide what gets published, so I want
them short enough to check by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# Two-sided 95 % quantile of the standard normal distribution.
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    std: float  # sample standard deviation (ddof = 1)

    @property
    def cv(self) -> float:
        """Coefficient of variation, std / mean. The repeatability criterion is cv < 0.03."""
        if self.mean == 0:
            raise ValueError("coefficient of variation is undefined for a zero mean")
        return self.std / self.mean


def summarize(samples: Sequence[float]) -> Summary:
    """Mean and sample standard deviation of repeated measurements.

    I use ddof = 1 because the 5 repetitions are a sample of what the board could do,
    not the whole population. With so few runs the difference with ddof = 0 is about 12 %.
    """
    n = len(samples)
    if n < 2:
        raise ValueError(f"need at least 2 samples to estimate a spread, got {n}")
    mean = math.fsum(samples) / n
    var = math.fsum((x - mean) ** 2 for x in samples) / (n - 1)
    return Summary(n=n, mean=mean, std=math.sqrt(var))


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (accuracy on the MCQ set).

    The textbook p +/- z*sqrt(p(1-p)/n) interval breaks down near 0 % and 100 % and can even
    leave [0, 1]. Wilson's interval stays inside and behaves well for a few hundred questions.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    # Clamp only the floating-point noise at the edges (k = 0 or k = n).
    return max(0.0, centre - half), min(1.0, centre + half)
