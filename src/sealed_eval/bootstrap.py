"""Bootstrap confidence intervals: per case, per group (cluster), paired, and across repeats.

All intervals are percentile intervals: resample with replacement, recompute
the statistic, take the (1 - level)/2 and (1 + level)/2 quantiles. The
generator is always a seeded `np.random.Generator`, so the same call gives the
same interval.

Why a cluster bootstrap? Cases from the same anatomy are not independent:
they share the anatomy's difficulty. Resampling cases treats 20 cases from one
anatomy as 20 independent pieces of evidence, and the interval comes out too
narrow. Resampling whole groups keeps that correlation and gives an honest
width. For the mean, groups of different size are weighted by their number of
cases (sum of errors / number of cases over the resampled groups).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as _scipy_stats

Statistic = str | Callable[..., np.ndarray]
_NAMED = {"mean": np.mean, "median": np.median}
_MAX_ELEMENTS = 4_000_000  # cap on one (resamples x n) index block, about 32 MB


@dataclass(frozen=True)
class BootstrapResult:
    """A point estimate with its percentile confidence interval."""

    estimate: float
    low: float
    high: float
    level: float
    n_resamples: int
    n_units: int  # number of independent units resampled (cases or groups)
    method: str

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        pct = round(100 * self.level)
        return f"{self.estimate:.3f} [{pct}% CI {self.low:.3f}, {self.high:.3f}]"


@dataclass(frozen=True)
class RepeatSummary:
    """Spread of one metric across repeated trainings (different seeds)."""

    n: int
    mean: float
    sd: float
    low: float
    high: float
    level: float

    def to_dict(self) -> dict:
        return asdict(self)


def _as_1d(values: ArrayLike, name: str = "values") -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError(f"{name} must be a 1-D array with at least two entries")
    if not np.all(np.isfinite(x)):
        raise ValueError(
            f"{name} contain NaN or infinity; decide how missing cases count "
            "in the protocol, before evaluation"
        )
    return x


def _statistic(statistic: Statistic) -> Callable[..., np.ndarray]:
    if callable(statistic):
        return statistic  # must accept an `axis` keyword, like np.mean
    if statistic not in _NAMED:
        raise ValueError(
            f"unknown statistic {statistic!r}; use one of {list(_NAMED)} or a callable"
        )
    return _NAMED[statistic]


def _value(stat: Callable, columns: Sequence[np.ndarray], axis: int | None = None) -> np.ndarray:
    """stat(a) for one column; stat(a) - stat(b) for a paired comparison."""
    if len(columns) == 1:
        return stat(columns[0], axis=axis)
    return stat(columns[0], axis=axis) - stat(columns[1], axis=axis)


def _replicates(n_units: int, n_resamples: int, rng: np.random.Generator, fn: Callable):
    """Draw (resamples x n_units) indices in memory-bounded blocks and apply fn to each block."""
    block = max(1, _MAX_ELEMENTS // n_units)
    out = []
    for start in range(0, n_resamples, block):
        rows = min(block, n_resamples - start)
        out.append(fn(rng.integers(0, n_units, size=(rows, n_units))))
    return np.concatenate(out)


def _interval(replicates: np.ndarray, level: float) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    alpha = 1 - level
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _bootstrap(
    columns: Sequence[np.ndarray],
    groups: ArrayLike | None,
    statistic: Statistic,
    n_resamples: int,
    level: float,
    seed: int | np.random.Generator,
    label: str,
) -> BootstrapResult:
    stat = _statistic(statistic)
    rng = np.random.default_rng(seed)
    n = len(columns[0])
    estimate = float(_value(stat, columns))

    if groups is None:
        # Case bootstrap, fully vectorised: one row of indices per resample.
        reps = _replicates(
            n, n_resamples, rng, lambda idx: _value(stat, [c[idx] for c in columns], 1)
        )
        return BootstrapResult(
            estimate, *_interval(reps, level), level, n_resamples, n, f"{label}/case"
        )

    groups = np.asarray(groups)
    if groups.shape != (n,):
        raise ValueError("groups must have one label per case")
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    if n_groups < 2:
        raise ValueError("a cluster bootstrap needs at least two groups")

    if statistic == "mean":
        # Fast path: the mean of resampled groups is (sum of their sums) / (sum of their sizes).
        diff = columns[0] if len(columns) == 1 else columns[0] - columns[1]
        sums = np.bincount(inverse, weights=diff, minlength=n_groups)
        sizes = np.bincount(inverse, minlength=n_groups)

        def fn(idx: np.ndarray) -> np.ndarray:
            return sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)

    else:
        # General statistic: rebuild each resampled data set from its groups (slower, any stat).
        members = [np.flatnonzero(inverse == g) for g in range(n_groups)]

        def fn(idx: np.ndarray) -> np.ndarray:
            out = np.empty(len(idx))
            for r, row in enumerate(idx):
                cases = np.concatenate([members[g] for g in row])
                out[r] = _value(stat, [c[cases] for c in columns])
            return out

    reps = _replicates(n_groups, n_resamples, rng, fn)
    return BootstrapResult(
        estimate, *_interval(reps, level), level, n_resamples, n_groups, f"{label}/cluster"
    )


def percentile_ci(
    values: ArrayLike,
    statistic: Statistic = "mean",
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int | np.random.Generator = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI that resamples individual cases (assumes they are independent)."""
    return _bootstrap([_as_1d(values)], None, statistic, n_resamples, level, seed, "percentile")


def cluster_bootstrap_ci(
    values: ArrayLike,
    groups: ArrayLike,
    statistic: Statistic = "mean",
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int | np.random.Generator = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI that resamples whole groups (anatomies, subjects)."""
    return _bootstrap([_as_1d(values)], groups, statistic, n_resamples, level, seed, "percentile")


def paired_bootstrap(
    a: ArrayLike,
    b: ArrayLike,
    groups: ArrayLike | None = None,
    statistic: Statistic = "mean",
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int | np.random.Generator = 0,
) -> BootstrapResult:
    """CI for statistic(a) - statistic(b), where a[i] and b[i] are two models on the same case i.

    Both models are resampled with the same indices, so case difficulty cancels
    out and the interval reflects only how the models differ. Pass `groups` to
    resample whole groups instead of cases.
    """
    x, y = _as_1d(a, "a"), _as_1d(b, "b")
    if x.shape != y.shape:
        raise ValueError("a and b must hold the same cases in the same order")
    return _bootstrap([x, y], groups, statistic, n_resamples, level, seed, "paired")


def summarize_repeats(values: ArrayLike, level: float = 0.95) -> RepeatSummary:
    """Mean, SD and a t-based CI of the mean of one metric over repeated trainings.

    With few repeats (three seeds is common) the t interval is wide, and it
    should be: it describes how much the result moves when only the seed changes.
    """
    x = _as_1d(values)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    half = float(_scipy_stats.t.ppf((1 + level) / 2, df=n - 1)) * sd / np.sqrt(n)
    return RepeatSummary(n, mean, sd, mean - half, mean + half, level)
