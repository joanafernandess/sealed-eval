import pytest

from sealed_eval import Criterion, ProtocolError
from sealed_eval.bootstrap import BootstrapResult
from sealed_eval.gates import check, evaluate


def result(estimate, low, high):
    return BootstrapResult(estimate, low, high, 0.95, 1000, 30, "percentile/cluster")


@pytest.mark.parametrize(
    "criterion, res, expected",
    [
        (Criterion("c", "m", "high", "<", 6.0), result(4.0, 3.0, 5.9), True),
        (Criterion("c", "m", "high", "<", 6.0), result(4.0, 3.0, 6.0), False),
        (Criterion("c", "m", "high", "<=", 6.0), result(4.0, 3.0, 6.0), True),
        (Criterion("c", "m", "low", ">", 0.5), result(0.7, 0.6, 0.8), True),
        (Criterion("c", "m", "estimate", ">=", 0.8), result(0.79, 0.7, 0.9), False),
        (Criterion("c", "m", "high", "excludes", 0.0), result(1.0, 0.2, 1.8), True),
        (Criterion("c", "m", "high", "excludes", 0.0), result(-1.0, -1.8, -0.2), True),
        (Criterion("c", "m", "high", "excludes", 0.0), result(0.5, -0.1, 1.1), False),
    ],
)
def test_single_criterion(criterion, res, expected):
    assert check(criterion, res) is expected


def test_report_from_protocol(protocol):
    results = {
        "mean_error_A": result(4.2, 3.6, 4.9),
        "diff_B_minus_A": result(0.9, -0.1, 1.9),  # CI contains 0: must fail
    }
    report = evaluate(protocol, results)
    assert report.protocol_sha256 == protocol.sha256
    assert not report.passed
    assert report.failed() == ["A and B differ"]
    text = str(report)
    assert "PASS  A is accurate" in text and "FAIL  A and B differ" in text
    assert "overall: FAIL" in text
    assert report.to_dict()["criteria"][1]["passed"] is False


def test_all_pass(protocol):
    results = {"mean_error_A": result(4.2, 3.6, 4.9), "diff_B_minus_A": result(0.9, 0.3, 1.6)}
    assert evaluate(protocol, results).passed


def test_missing_endpoint_fails_loudly(protocol):
    with pytest.raises(ProtocolError, match="diff_B_minus_A"):
        evaluate(protocol, {"mean_error_A": result(4.2, 3.6, 4.9)})


def test_empty_report_does_not_pass():
    assert not evaluate([], {}).passed
