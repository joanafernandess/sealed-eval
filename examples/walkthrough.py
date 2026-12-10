"""End-to-end synthetic walkthrough of sealed_eval.

The story mirrors a small medical-imaging study. Cases are nested in
"anatomies" (think: one simulated breast imaged with many tumour positions).
Every anatomy shifts all of its cases by a shared offset, so siblings are
correlated. A k-nearest-neighbour regressor predicts a tumour coordinate (mm);
the error is |true - predicted|.

Steps
  1. simulate cases nested in anatomies
  2. split by anatomy, freeze the protocol, seal the test set (before any training)
  3. develop on train/val only; show that a naive case-level split leaks
  4. open the test set once, train with the protocol's seeds, compute
     cluster-bootstrap CIs and the paired difference to a second model
  5. evaluate the pre-specified gates; show that a second opening is refused

All data are synthetic. Run with:  python examples/walkthrough.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from sealed_eval import (
    Criterion,
    LeakageError,
    Protocol,
    TestAlreadyOpenedError,
    check_no_leakage,
    cluster_bootstrap_ci,
    evaluate,
    freeze,
    grouped_split,
    open_test,
    paired_bootstrap,
    percentile_ci,
    seal,
    summarize_repeats,
)

N_ANATOMIES, CASES_PER_ANATOMY = 120, 10
K_CHOICES = (1, 3, 5, 10, 20)
TRUE_PENALTY_B = 1.0  # model B is built to be 1 mm worse on average


def simulate(rng: np.random.Generator):
    """Features = anatomy fingerprint (4 values) + case signal (2 values); target in mm."""
    fingerprint = rng.normal(0, 1, (N_ANATOMIES, 4))
    offset = rng.normal(0, 3, N_ANATOMIES)  # shared by all cases of an anatomy
    groups = np.repeat(np.arange(N_ANATOMIES), CASES_PER_ANATOMY)
    n = len(groups)
    signal = rng.normal(0, 1, (n, 2))
    X = np.hstack([fingerprint[groups] + rng.normal(0, 0.05, (n, 4)), signal])
    y = 4 * signal[:, 0] + 2 * signal[:, 1] + offset[groups] + rng.normal(0, 0.5, n)
    case_ids = np.array([f"anat{g:02d}_case{i:04d}" for i, g in enumerate(groups)])
    return X, y, groups, case_ids


def knn_predict(X_train, y_train, X_query, k):
    """The simplest model there is: average the targets of the k nearest training cases."""
    d2 = ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=-1)
    nearest = np.argsort(d2, axis=1)[:, :k]
    return y_train[nearest].mean(axis=1)


def errors(X, y, train, query, k):
    return np.abs(y[query] - knn_predict(X[train], y[train], X[query], k))


def choose_k(X, y, train, val):
    """Model selection on validation only. Returns (k, validation mean error)."""
    scores = {k: errors(X, y, train, val, k).mean() for k in K_CHOICES}
    best = min(scores, key=scores.get)
    return best, scores[best]


def main() -> None:
    rng = np.random.default_rng(2)
    X, y, groups, case_ids = simulate(rng)
    work = Path(tempfile.mkdtemp(prefix="sealed_eval_walkthrough_"))
    print(f"1. Simulated {len(y)} cases in {N_ANATOMIES} anatomies\n")

    # -- 2. Split, freeze, seal: all before any model sees any data -------------------------
    parts = grouped_split(groups, seed=0)
    check_no_leakage(parts, groups)
    train, val, test = parts["train"], parts["val"], parts["test"]

    protocol = Protocol(
        name="walkthrough: kNN localisation on synthetic anatomies",
        metrics=("mean_error_A_mm", "median_error_A_mm", "diff_B_minus_A_mm"),
        primary_endpoint="mean_error_A_mm",
        criteria=(
            Criterion("A median accurate", "median_error_A_mm", "high", "<", 6.0),
            Criterion("A mean below 3 mm", "mean_error_A_mm", "high", "<", 3.0),
            Criterion("A and B differ", "diff_B_minus_A_mm", "high", "excludes", 0.0),
        ),
        seeds=(1, 2, 3),
        bootstrap={"n_resamples": 10_000, "level": 0.95, "seed": 28092026, "unit": "group"},
        notes="k chosen on validation; per-case errors averaged over seeds; anatomy = cluster.",
    )
    protocol_path, manifest_path = work / "protocol.json", work / "manifest.json"
    log_path = work / "access.jsonl"
    print("2. Grouped split by anatomy:", {k: len(v) for k, v in parts.items()}, "cases")
    print(f"   protocol frozen, sha256 {freeze(protocol, protocol_path)[:16]}...")
    print(f"   test set sealed, sha256 {seal(case_ids[test]).save(manifest_path)[:16]}...\n")

    # -- 3. Development: grouped validation versus a naive case-level split -----------------
    k_grouped, val_grouped = choose_k(X, y, train, val)

    development = np.concatenate([train, val])
    shuffled = np.random.default_rng(1).permutation(development)
    naive_train, naive_val = shuffled[: len(train)], shuffled[len(train) :]
    k_naive, val_naive = choose_k(X, y, naive_train, naive_val)
    try:
        check_no_leakage({"train": naive_train, "val": naive_val}, groups)
        leak_msg = "no leakage found"
    except LeakageError as e:
        leak_msg = str(e).split(":")[0]

    print("3. Development (test set untouched)")
    print(f"   grouped split: best k = {k_grouped:2d}, validation mean error {val_grouped:.2f} mm")
    print(f"   naive split:   best k = {k_naive:2d}, validation mean error {val_naive:.2f} mm")
    naive_k_honest = errors(X, y, train, val, k_naive).mean()
    print(
        f"   naive choice k = {k_naive} scored on the grouped validation: {naive_k_honest:.2f} mm"
    )
    print(f"   check_no_leakage on the naive split: {leak_msg}")
    print("   The naive score is optimistic: siblings of each validation case sit in training.\n")

    # -- 4. One test opening ----------------------------------------------------------------
    frozen, manifest, entry = open_test(
        protocol_path, manifest_path, log_path, purpose="final evaluation, models A and B"
    )
    assert list(manifest.case_ids) == sorted(case_ids[test])
    print(f"4. Test set opened at {entry['timestamp_utc']} (opening #{entry['seq']})")

    per_seed = []
    train_anatomies = np.unique(groups[train])
    for seed in frozen.seeds:
        # Each seed trains on a random 80% of training anatomies, so seeds really differ.
        keep = np.random.default_rng(seed).choice(
            train_anatomies, int(0.8 * len(train_anatomies)), replace=False
        )
        seed_train = train[np.isin(groups[train], keep)]
        k, _ = choose_k(X, y, seed_train, val)
        per_seed.append(errors(X, y, seed_train, test, k))
    per_seed = np.array(per_seed)  # seeds x test cases
    error_A = per_seed.mean(axis=0)  # average each case over seeds first, then summarise

    # Model B: A plus a known penalty that varies by anatomy and by case.
    sim = np.random.default_rng(7)
    by_anatomy = sim.normal(0, 0.5, N_ANATOMIES)[groups[test]]
    error_B = np.maximum(error_A + TRUE_PENALTY_B + by_anatomy + sim.normal(0, 0.3, len(test)), 0)

    b = dict(frozen.bootstrap)
    opts = dict(n_resamples=b["n_resamples"], level=b["level"], seed=b["seed"])
    g = groups[test]
    results = {
        "mean_error_A_mm": cluster_bootstrap_ci(error_A, g, "mean", **opts),
        "median_error_A_mm": cluster_bootstrap_ci(error_A, g, "median", **opts),
        "diff_B_minus_A_mm": paired_bootstrap(error_B, error_A, groups=g, **opts),
    }
    naive_ci = percentile_ci(error_A, "mean", **opts)
    repeats = summarize_repeats(per_seed.mean(axis=1))

    print(f"   {len(test)} cases in {len(np.unique(g))} anatomies")
    for name, res in results.items():
        print(f"   {name:<20} {res}  ({res.method}, {res.n_units} units)")
    print(f"   case-level CI for the mean, for comparison: {naive_ci}")
    print(
        f"   -> the cluster CI is {results['mean_error_A_mm'].width / naive_ci.width:.1f}x wider: "
        f"{len(test)} cases are really {len(np.unique(g))} independent anatomies"
    )
    print(
        f"   across seeds {frozen.seeds}: mean {repeats.mean:.2f} mm, SD {repeats.sd:.2f}, "
        f"95% t-CI [{repeats.low:.2f}, {repeats.high:.2f}]"
    )
    print(f"   true built-in difference B - A: {TRUE_PENALTY_B:.1f} mm on average\n")

    # -- 5. Gates, then a second attempt ----------------------------------------------------
    print("5. Pre-specified gates")
    print(evaluate(frozen, results))
    try:
        open_test(protocol_path, manifest_path, log_path, purpose="maybe try k = 7 as well")
    except TestAlreadyOpenedError as e:
        print(f"\nSecond opening refused: {e}")
    print(f"Frozen files and access log kept in {work}")


if __name__ == "__main__":
    main()
