# sealed-eval

[![CI](https://github.com/joanafernandess/sealed-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/joanafernandess/sealed-eval/actions/workflows/ci.yml)

Evaluation that cannot be bent after the fact.

## The problem

In small medical-imaging datasets, results are easy to bend after the fact,
usually without anyone meaning to. The test set gets opened "just once more"
after a fix. Cases from the same patient or anatomy end up on both sides of a
split, so the model is rewarded for recognising the anatomy rather than for
solving the task. Confidence intervals treat 200 cases from 20 anatomies as 200
independent observations and come out too narrow. Pass criteria are chosen
after the numbers are known. Each of these makes a result look better than it
is, and none of them shows in the final table.

## What the library does

- **`protocol`**: write the analysis plan (metrics, primary endpoint, seeds,
  bootstrap settings, pass criteria) before testing, and freeze it as canonical
  JSON with a SHA-256 hash. Any later edit changes the hash, and `verify`
  refuses to load the file.
- **`sealed`**: seal the test set by hashing its case IDs (and optionally the
  files). Each opening goes into an append-only, hash-chained access log. By
  default only one opening is allowed; a second one raises an error and is
  logged anyway.
- **`splits`**: grouped train/val/test splits and grouped K-fold, optionally
  stratified, so every anatomy or subject sits in exactly one split.
  `check_no_leakage` proves it.
- **`bootstrap`**: percentile bootstrap CIs over cases, over groups (cluster
  bootstrap) and for paired model differences, plus summaries across repeated
  trainings. All of them are vectorised and use a seeded `np.random.Generator`.
- **`gates`**: apply the frozen pass criteria to the bootstrap results and
  return a pass/fail report that shows the exact value each criterion was
  checked against.

Dependencies: NumPy and SciPy. Python 3.10 or later.

## Quick start

```bash
git clone https://github.com/joanafernandess/sealed-eval.git
cd sealed-eval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/walkthrough.py
```

In Python:

```python
import numpy as np
from sealed_eval import (
    Criterion,
    Protocol,
    freeze,
    seal,
    open_test,
    grouped_split,
    check_no_leakage,
    cluster_bootstrap_ci,
    paired_bootstrap,
    evaluate,
)

# 1. Split by anatomy, write the plan and seal the test set: all before training.
parts = grouped_split(anatomy_ids, seed=0)  # {"train": idx, "val": idx, "test": idx}
check_no_leakage(parts, anatomy_ids)

protocol = Protocol(
    name="localisation study",
    metrics=("mean_error_mm", "diff_B_minus_A_mm"),
    primary_endpoint="mean_error_mm",
    criteria=(
        Criterion("accurate", "mean_error_mm", "high", "<", 6.0),  # upper CI < 6 mm
        Criterion("B differs", "diff_B_minus_A_mm", "high", "excludes", 0.0),
    ),
    seeds=(1, 2, 3),
)
freeze(protocol, "protocol.json")  # writes protocol.json + protocol.json.sha256
seal(case_ids[parts["test"]]).save("manifest.json")

# 2. Develop on train/val only. Then open the test set, once.
protocol, manifest, entry = open_test(
    "protocol.json", "manifest.json", "access.jsonl", purpose="final evaluation"
)

# 3. Uncertainty by anatomy, the paired comparison, and the gates.
g = anatomy_ids[parts["test"]]
results = {
    "mean_error_mm": cluster_bootstrap_ci(error_a, g, seed=0),
    "diff_B_minus_A_mm": paired_bootstrap(error_b, error_a, groups=g, seed=0),
}
print(evaluate(protocol, results))
```

The same steps from the shell:

```bash
sealed-eval freeze protocol.json                     # -> protocol.frozen.json (+ .sha256)
sealed-eval seal test_ids.txt --out manifest.json
sealed-eval open-test --protocol protocol.frozen.json --manifest manifest.json \
                      --log access.jsonl --purpose "final evaluation"
sealed-eval verify protocol.frozen.json --log access.jsonl
```

A second `open-test` exits with code 2 and leaves a `granted: false` line in
the log, unless `--override-reason` is given, in which case the reason is
recorded.

### The walkthrough

`examples/walkthrough.py` simulates 1,200 cases nested in 120 anatomies, with
a shared offset per anatomy. It then splits by anatomy, freezes a protocol,
seals the test set, picks `k` for a k-nearest-neighbour model on validation and
opens the test set once. It compares the model with a second model built to be
1 mm worse and evaluates three pre-registered gates. Along the way it shows:

- a naive case-level split gives a validation error of about 2.0 mm, while the
  grouped split gives about 2.7 mm and the test gives about 3.1 mm. The naive
  number is optimistic because each validation case has siblings in training;
- the cluster-bootstrap CI for the mean is about twice as wide as the
  case-level CI, because 180 test cases are really 18 independent anatomies;
- the paired cluster bootstrap recovers the built-in 1 mm difference
  (0.98 mm, CI 0.79 to 1.19);
- one gate fails (upper CI of the mean error 3.8 mm, criterion < 3 mm). Nothing
  in the workflow lets that be changed afterwards, and a second opening is
  refused.

These numbers come from one simulated draw and say nothing about any real
model.

## How the tests prove it

`pytest` runs over 100 tests in about a second. Among them:

- **Hashing**: the hash does not depend on key order, `0.1 + 0.2` and
  `0.30000000000000004`, `6` and `6.0`, or NumPy and Python floats. It changes
  when any single field changes, and NaN is refused.
- **Tampering**: `verify` fails when a threshold is edited, when the file is
  re-frozen under a hash recorded elsewhere, and when a hand edit only changes
  formatting.
- **Sealed test**: the second opening raises `TestAlreadyOpenedError` and is
  logged as refused. An override needs a non-empty reason. Deleting or editing
  a log line breaks the hash chain, and a tampered protocol never reaches the
  log.
- **Splits**: over 25 seeds, groups of uneven size never share a split, every
  case is assigned once, and every stratum reaches every split. A case-level
  split is caught by `check_no_leakage`.
- **Bootstrap**: over 300 simulated datasets, the 95% percentile CI covers the
  true mean 90 to 99% of the time. With correlated cases, the naive CI covers
  only about half the time while the cluster CI stays near 95%, and the cluster
  CI is more than 1.8 times wider. The paired bootstrap recovers a known 1.0
  difference that unpaired intervals cannot separate.
- **Gates**: every operator, including boundary cases. A missing endpoint
  raises an error instead of passing silently.
- **End to end**: the CLI covers the full freeze, seal, open, refuse and
  override cycle, and the walkthrough runs as a test.

CI runs ruff and pytest on Python 3.10, 3.11 and 3.12.

## Limitations

- **Tamper-evident, not tamper-proof.** Someone with write access can delete
  the whole access log or re-freeze a protocol. The hashes make that visible
  only if the original hash is also recorded somewhere they cannot rewrite: a
  git commit, a preregistration or the thesis text. `verify --expect` is for
  that case.
- **Percentile intervals.** They are simple and transformation-respecting, but
  they can under-cover with few units or skewed statistics. BCa or studentised
  intervals would be more accurate, and SciPy's `scipy.stats.bootstrap` offers
  BCa for the case-level setting. With fewer than about 15 to 20 groups, a
  cluster bootstrap interval should be read as rough.
- **One level of clustering.** Nested structures (cases within anatomies
  within acquisition sites) need a multi-level resampling scheme.
- **The general cluster path is a Python loop.** It is fast for the mean and
  slower, though fine for thousands of resamples, for medians and other
  statistics.
- **No file locking.** Two processes opening the test set at the same moment
  are not serialised.
- **Seeds are summarised, not resampled.** `summarize_repeats` gives a t
  interval across a handful of trainings and does not claim to represent the
  population of all possible seeds.

## Origin

Extracted and generalised from the evaluation code of my MSc thesis on deep
learning for microwave breast imaging (Instituto Superior Técnico / Instituto
de Telecomunicações, 2026). In the thesis, the analysis protocol was frozen by
SHA-256 before a sealed test set was opened, splits kept every simulated
anatomy in a single partition, and uncertainty came from resampling anatomies
rather than cases. This repository contains none of the thesis data, models or
results. Everything here runs on synthetic data.

Developed with AI assistance (Claude Code), with every function reviewed and
tested.

## Licence

MIT. See [LICENSE](LICENSE).
