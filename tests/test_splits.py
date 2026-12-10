import numpy as np
import pytest

from sealed_eval import LeakageError
from sealed_eval.splits import check_no_leakage, group_kfold, grouped_split


def make_groups(seed: int, n_groups: int = 40) -> np.ndarray:
    """Groups of uneven size (5 to 30 cases), like anatomies with different case counts."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 31, size=n_groups)
    return np.repeat([f"anatomy_{g:03d}" for g in range(n_groups)], sizes)


@pytest.mark.parametrize("seed", range(25))
def test_grouped_split_never_shares_a_group(seed):
    groups = make_groups(seed)
    parts = grouped_split(groups, seed=seed)
    check_no_leakage(parts, groups)
    assert sorted(np.concatenate(list(parts.values())).tolist()) == list(range(len(groups)))
    shares = {k: len(v) / len(groups) for k, v in parts.items()}
    assert abs(shares["train"] - 0.70) < 0.15
    assert abs(shares["test"] - 0.15) < 0.12


def test_grouped_split_is_reproducible_and_seed_dependent():
    groups = make_groups(0)
    a, b, c = (
        grouped_split(groups, seed=1),
        grouped_split(groups, seed=1),
        grouped_split(groups, seed=2),
    )
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not all(np.array_equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("seed", range(10))
def test_stratified_grouped_split_puts_every_stratum_in_every_part(seed):
    groups = make_groups(seed, n_groups=60)
    unique = np.unique(groups)
    density = dict(zip(unique, np.arange(len(unique)) % 4, strict=True))  # four density classes
    strata = np.array([density[g] for g in groups])
    parts = grouped_split(groups, seed=seed, strata=strata)
    check_no_leakage(parts, groups)
    for idx in parts.values():
        assert set(strata[idx]) == {0, 1, 2, 3}


def test_strata_must_be_constant_within_a_group():
    groups = np.array(["a", "a", "b", "b"])
    with pytest.raises(ValueError, match="same stratum"):
        grouped_split(groups, strata=[0, 1, 0, 0])


def test_too_few_groups_is_an_error_not_an_empty_split():
    with pytest.raises(ValueError, match="no group"):
        grouped_split(["a", "a", "b"], seed=0)


@pytest.mark.parametrize("seed", range(10))
def test_group_kfold_each_group_tested_exactly_once(seed):
    groups = make_groups(seed)
    folds = group_kfold(groups, n_splits=5, seed=seed)
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested.tolist()) == list(range(len(groups)))
    for train, test in folds:
        check_no_leakage({"train": train, "test": test}, groups)
    sizes = [len(test) for _, test in folds]
    assert max(sizes) - min(sizes) <= 30  # at most about one large group apart


def test_check_no_leakage_catches_a_case_level_split():
    groups = make_groups(0)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(groups))
    naive = {"train": perm[: len(perm) // 2], "test": perm[len(perm) // 2 :]}
    with pytest.raises(LeakageError, match="more than one split"):
        check_no_leakage(naive, groups)


def test_check_no_leakage_catches_missing_groups_and_shared_cases():
    groups = np.array(["a", "a", "b", "c"])
    with pytest.raises(LeakageError, match="no split"):
        check_no_leakage({"train": [0, 1], "test": [2]}, groups)
    check_no_leakage({"train": [0, 1], "test": [2]}, groups, require_all=False)
    with pytest.raises(LeakageError, match="case 0"):
        check_no_leakage({"train": [0, 1], "test": [0, 2, 3]}, groups)
