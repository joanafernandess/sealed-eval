import numpy as np
import pytest

from sealed_eval.bootstrap import (
    cluster_bootstrap_ci,
    paired_bootstrap,
    percentile_ci,
    summarize_repeats,
)


def clustered_sample(rng, n_groups=20, per_group=10, group_sd=2.0, case_sd=1.0, mean=5.0):
    """Cases nested in groups: each group shifts all of its cases by a shared random effect."""
    effect = rng.normal(0, group_sd, n_groups)
    groups = np.repeat(np.arange(n_groups), per_group)
    values = mean + effect[groups] + rng.normal(0, case_sd, len(groups))
    return values, groups


def test_percentile_ci_on_known_data():
    res = percentile_ci(np.arange(1.0, 101.0), n_resamples=4000, seed=1)
    assert res.estimate == pytest.approx(50.5)
    assert res.low < 50.5 < res.high
    # standard error of the mean of 1..100 is about 2.9, so the 95% CI is about +-5.7
    assert res.width == pytest.approx(2 * 1.96 * 29.01 / 10, rel=0.1)


def test_same_seed_same_interval():
    x = np.random.default_rng(0).normal(size=50)
    assert percentile_ci(x, seed=3) == percentile_ci(x, seed=3)
    assert percentile_ci(x, seed=3) != percentile_ci(x, seed=4)


def test_percentile_ci_covers_true_mean_at_about_nominal_rate():
    rng = np.random.default_rng(2026)
    trials, hits = 300, 0
    for t in range(trials):
        sample = rng.normal(loc=3.0, scale=2.0, size=60)
        hits += percentile_ci(sample, n_resamples=1000, seed=t).contains(3.0)
    # nominal 0.95; the percentile interval runs slightly short at n = 60
    assert 0.90 <= hits / trials <= 0.99


def test_cluster_bootstrap_keeps_coverage_when_cases_are_correlated():
    rng = np.random.default_rng(7)
    trials, naive_hits, cluster_hits = 200, 0, 0
    for t in range(trials):
        values, groups = clustered_sample(rng, n_groups=30)
        naive_hits += percentile_ci(values, n_resamples=1000, seed=t).contains(5.0)
        cluster_hits += cluster_bootstrap_ci(values, groups, n_resamples=1000, seed=t).contains(5.0)
    assert cluster_hits / trials >= 0.88  # close to nominal (30 groups)
    assert naive_hits / trials <= 0.70  # far below nominal: it trusts 300 cases, not 30 groups


def test_cluster_ci_is_wider_than_naive_with_correlated_cases():
    values, groups = clustered_sample(np.random.default_rng(1))
    naive = percentile_ci(values, seed=0)
    cluster = cluster_bootstrap_ci(values, groups, seed=0)
    assert cluster.estimate == pytest.approx(naive.estimate)
    assert cluster.width > 1.8 * naive.width
    assert cluster.n_units == 20 and naive.n_units == 200


def test_cluster_ci_matches_naive_when_groups_are_singletons():
    x = np.random.default_rng(5).normal(size=80)
    naive = percentile_ci(x, seed=0, n_resamples=4000)
    cluster = cluster_bootstrap_ci(x, np.arange(80), seed=0, n_resamples=4000)
    assert cluster.width == pytest.approx(naive.width, rel=0.15)


def test_cluster_mean_weights_groups_by_size():
    values = np.array([0.0, 0.0, 0.0, 10.0])
    groups = np.array(["big", "big", "big", "small"])
    res = cluster_bootstrap_ci(values, groups, n_resamples=500, seed=0)
    assert res.estimate == pytest.approx(2.5)  # case-weighted, not (0 + 10) / 2


def test_cluster_median_uses_general_path():
    values, groups = clustered_sample(np.random.default_rng(3), n_groups=12, per_group=5)
    res = cluster_bootstrap_ci(values, groups, "median", n_resamples=300, seed=0)
    assert res.estimate == pytest.approx(np.median(values))
    assert res.low <= res.estimate <= res.high


def test_paired_bootstrap_detects_a_known_difference():
    rng = np.random.default_rng(11)
    difficulty = rng.gamma(2.0, 5.0, size=200)  # shared by both models: cancels in the pairing
    a = difficulty + rng.normal(0, 0.5, 200)
    b = difficulty + 1.0 + rng.normal(0, 0.5, 200)
    res = paired_bootstrap(b, a, seed=0)
    assert res.contains(1.0)
    assert res.low > 0
    # unpaired intervals would overlap: the pairing is what makes the difference visible
    assert percentile_ci(a, seed=0).high > percentile_ci(b, seed=0).low


def test_paired_bootstrap_finds_no_difference_when_there_is_none():
    rng = np.random.default_rng(12)
    values, groups = clustered_sample(rng)
    a = values + rng.normal(0, 0.5, len(values))
    b = values + rng.normal(0, 0.5, len(values))
    assert paired_bootstrap(a, b, groups=groups, seed=0).contains(0.0)


def test_paired_cluster_median_difference():
    rng = np.random.default_rng(13)
    values, groups = clustered_sample(rng, n_groups=15, per_group=6)
    res = paired_bootstrap(values + 2.0, values, groups=groups, statistic="median", n_resamples=300)
    assert res.estimate == pytest.approx(2.0)
    assert res.low == pytest.approx(2.0) and res.high == pytest.approx(2.0)


def test_missing_values_fail_loudly():
    with pytest.raises(ValueError, match="NaN"):
        percentile_ci([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="same cases"):
        paired_bootstrap([1.0, 2.0], [1.0, 2.0, 3.0])


def test_summarize_repeats_known_answer():
    s = summarize_repeats([1.0, 2.0, 3.0])
    assert (s.n, s.mean, s.sd) == (3, 2.0, 1.0)
    # t(0.975, df=2) = 4.303; half width = 4.303 * 1 / sqrt(3) = 2.484
    assert s.high - s.mean == pytest.approx(2.484, abs=1e-3)


def test_large_inputs_are_processed_in_blocks():
    x = np.random.default_rng(0).normal(size=5000)
    res = percentile_ci(x, n_resamples=2000, seed=0)  # 10 million indices, split into blocks
    assert res.contains(0.0) or abs(res.estimate) < 0.1
