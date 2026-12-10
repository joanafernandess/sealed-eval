import pytest

from sealed_eval import Criterion, Protocol


@pytest.fixture
def protocol() -> Protocol:
    return Protocol(
        name="synthetic localisation study",
        metrics=("mean_error_A", "diff_B_minus_A"),
        primary_endpoint="mean_error_A",
        criteria=(
            Criterion("A is accurate", "mean_error_A", "high", "<", 6.0),
            Criterion("A and B differ", "diff_B_minus_A", "high", "excludes", 0.0),
        ),
        seeds=(1, 2, 3),
        bootstrap={"n_resamples": 2000, "level": 0.95, "seed": 7, "unit": "group"},
    )
