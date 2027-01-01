"""Uncertainty estimates for evaluation results."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class Estimate:
    """A value with its 95% confidence interval."""

    value: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """Whether the whole interval lies on one side of zero."""
        return self.low > 0 or self.high < 0


def bootstrap_mean(values: Sequence[float], *, resamples: int = 5_000, seed: int = 0) -> Estimate:
    """Estimate a mean by resampling users.

    To compare two systems, pass their per-user differences. That makes the test paired, which
    removes the variation between users and gives a tighter interval.
    """
    if not values:
        raise ValueError("values must not be empty")
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(resamples, len(data)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Estimate(float(data.mean()), float(low), float(high))


def wilson_interval(successes: int, total: int) -> Estimate:
    """Estimate a proportion. Unlike the normal approximation, this works for small samples."""
    if not 0 <= successes <= total or total == 0:
        raise ValueError("Need 0 <= successes <= total and total > 0")
    share = successes / total
    spread = _Z_95**2 / total
    centre = (share + spread / 2) / (1 + spread)
    margin = _Z_95 * math.sqrt(share * (1 - share) / total + spread / (4 * total)) / (1 + spread)
    return Estimate(share, max(0.0, centre - margin), min(1.0, centre + margin))
