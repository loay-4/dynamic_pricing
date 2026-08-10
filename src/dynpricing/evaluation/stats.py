"""Summarising and comparing results across runs.

The unit of analysis is a training run, not an episode. Episodes within a run share
one trained policy, so treating them as independent would understate the
uncertainty that actually matters here: how much the outcome depends on the seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Summary:
    """Mean and confidence interval of a metric across runs."""

    mean: float
    low: float
    high: float
    sd: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.1f} [{self.low:.1f}, {self.high:.1f}]"


def summarise(values: Sequence[float], confidence: float = 0.95) -> Summary:
    """Mean with a Student-t confidence interval.

    The t distribution rather than a normal quantile because run counts here are
    small enough for the difference to matter. A single run yields a point estimate
    with an undefined interval, reported as a zero-width one.
    """
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if array.size < 2:
        return Summary(mean=mean, low=mean, high=mean, sd=0.0, n=array.size)

    sd = float(array.std(ddof=1))
    half = stats.t.ppf(0.5 + confidence / 2, df=array.size - 1) * sd / np.sqrt(array.size)
    return Summary(mean=mean, low=mean - half, high=mean + half, sd=sd, n=array.size)


@dataclass(frozen=True)
class Comparison:
    """Outcome of comparing two methods' per-run results."""

    left: str
    right: str
    difference: float
    p_value: float
    cohens_d: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def compare(left: str, right: str, a: Sequence[float], b: Sequence[float]) -> Comparison:
    """Welch's t-test on two independent sets of run outcomes.

    Welch rather than Student because the methods have no reason to share a
    variance -- a converged learner is far more consistent across seeds than one
    still exploring. Unpaired because runs of different algorithms share only a
    seed index, which does not make them comparable observations.
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    result = stats.ttest_ind(x, y, equal_var=False)
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2) if min(x.size, y.size) > 1 else 0.0
    return Comparison(
        left=left,
        right=right,
        difference=float(x.mean() - y.mean()),
        p_value=float(result.pvalue),
        cohens_d=float((x.mean() - y.mean()) / pooled) if pooled > 0 else float("nan"),
    )
