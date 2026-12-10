"""Leakage-safe splits: related cases always land in the same split.

In simulated or clinical imaging data, many cases share one source: the same
anatomy, subject or phantom imaged with different tumours or positions. If
those siblings are spread over train and test, a model can score well by
recognising the anatomy instead of solving the task. Every function here
assigns whole groups, never single cases, and `check_no_leakage` proves it.

All functions take `groups`, an array with one group label per case, and
return integer case indices into that array.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .errors import LeakageError

DEFAULT_FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _strata_of_groups(
    groups: np.ndarray, strata: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (unique groups, cases per group, stratum per group).

    A group must belong to exactly one stratum (for example, an anatomy has
    one breast-density class); otherwise stratifying by group is ill-defined.
    """
    unique, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if strata is None:
        return unique, sizes, np.zeros(len(unique), dtype=int)
    strata = np.asarray(strata)
    if strata.shape != groups.shape:
        raise ValueError("strata must have one label per case")
    group_stratum = np.empty(len(unique), dtype=strata.dtype)
    group_stratum[inverse] = strata  # last write wins; checked just below
    if np.any(group_stratum[inverse] != strata):
        raise ValueError("every case of a group must share the same stratum label")
    return unique, sizes, group_stratum


def grouped_split(
    groups: ArrayLike,
    fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
    seed: int = 0,
    strata: ArrayLike | None = None,
) -> dict[str, np.ndarray]:
    """Split cases into named parts (default train/val/test) by whole groups.

    Groups are shuffled with `seed`, then laid end to end; each group goes to
    the part where its midpoint falls, so the case fractions are approximately
    `fractions`. With `strata`, this is done separately inside each stratum,
    so every part gets a similar mix (for example, of breast-density classes).
    """
    groups = np.asarray(groups)
    names = list(fractions)
    weights = np.array([fractions[n] for n in names], dtype=float)
    if np.any(weights <= 0):
        raise ValueError("every fraction must be positive")
    bounds = np.cumsum(weights / weights.sum())[:-1]
    unique, sizes, group_stratum = _strata_of_groups(groups, strata)
    rng = np.random.default_rng(seed)

    part_of_group = np.empty(len(unique), dtype=int)
    for stratum in np.unique(group_stratum):
        members = rng.permutation(np.flatnonzero(group_stratum == stratum))
        ends = np.cumsum(sizes[members])
        midpoints = (ends - sizes[members] / 2) / ends[-1]
        part_of_group[members] = np.searchsorted(bounds, midpoints, side="right")

    part_of_case = part_of_group[np.searchsorted(unique, groups)]
    out = {name: np.flatnonzero(part_of_case == i) for i, name in enumerate(names)}
    empty = [name for name, idx in out.items() if len(idx) == 0]
    if empty:
        raise ValueError(f"no group was assigned to {empty}; use more groups or other fractions")
    return out


def group_kfold(
    groups: ArrayLike, n_splits: int = 5, seed: int = 0, strata: ArrayLike | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold cross-validation by group; returns a list of (train_idx, test_idx).

    Groups are shuffled, then placed largest first into the fold that has the
    fewest cases so far (of the same stratum, if `strata` is given), which
    keeps folds balanced in size and in stratum mix.
    """
    groups = np.asarray(groups)
    unique, sizes, group_stratum = _strata_of_groups(groups, strata)
    if n_splits < 2 or n_splits > len(unique):
        raise ValueError(f"need 2 <= n_splits <= number of groups ({len(unique)})")
    rng = np.random.default_rng(seed)

    fold_of_group = np.empty(len(unique), dtype=int)
    total = np.zeros(n_splits)
    for stratum in np.unique(group_stratum):
        members = rng.permutation(np.flatnonzero(group_stratum == stratum))
        members = members[np.argsort(-sizes[members], kind="stable")]  # largest first
        load = np.zeros(n_splits)
        for g in members:
            fold = min(range(n_splits), key=lambda f: (load[f], total[f], f))
            fold_of_group[g] = fold
            load[fold] += sizes[g]
            total[fold] += sizes[g]

    fold_of_case = fold_of_group[np.searchsorted(unique, groups)]
    return [
        (np.flatnonzero(fold_of_case != k), np.flatnonzero(fold_of_case == k))
        for k in range(n_splits)
    ]


def check_no_leakage(
    splits: Mapping[str, ArrayLike] | Sequence[ArrayLike],
    groups: ArrayLike,
    require_all: bool = True,
) -> None:
    """Raise `LeakageError` unless every group lives in exactly one split.

    `splits` maps split names to case indices (a plain list of index arrays
    also works, for example one (train, test) pair from `group_kfold`).
    With `require_all=False`, groups that appear in no split are allowed.
    """
    groups = np.asarray(groups)
    if not isinstance(splits, Mapping):
        splits = {f"part{i}": idx for i, idx in enumerate(splits)}

    seen_case: dict[int, str] = {}
    home: dict[object, str] = {}
    shared: dict[object, set[str]] = {}
    for name, idx in splits.items():
        for i in np.asarray(idx, dtype=int).tolist():
            if i in seen_case and seen_case[i] != name:
                raise LeakageError(f"case {i} is in both {seen_case[i]!r} and {name!r}")
            seen_case[i] = name
        for g in np.unique(groups[np.asarray(idx, dtype=int)]).tolist():
            if g in home and home[g] != name:
                shared.setdefault(g, {home[g]}).add(name)
            home.setdefault(g, name)

    if shared:
        examples = ", ".join(f"{g!r} in {sorted(s)}" for g, s in list(shared.items())[:5])
        raise LeakageError(f"{len(shared)} group(s) appear in more than one split: {examples}")
    if require_all:
        missing = set(np.unique(groups).tolist()) - set(home)
        if missing:
            raise LeakageError(
                f"{len(missing)} group(s) are in no split, e.g. {sorted(missing)[:5]}"
            )
