"""Evaluate pass criteria that were fixed in the protocol before the test was opened.

A gate only reads numbers; it never chooses them. The criteria come from the
frozen protocol, the numbers from the bootstrap, and the report lists every
criterion with the exact value it was compared against, passed or not.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .bootstrap import BootstrapResult
from .errors import ProtocolError
from .protocol import Criterion, Protocol

_COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


@dataclass(frozen=True)
class GateOutcome:
    criterion: Criterion
    result: BootstrapResult
    passed: bool

    @property
    def compared_value(self) -> str:
        """The number(s) the threshold was compared with, as text for the report."""
        if self.criterion.op == "excludes":
            return f"[{self.result.low:.3f}, {self.result.high:.3f}]"
        return f"{getattr(self.result, self.criterion.bound):.3f}"


@dataclass(frozen=True)
class GateReport:
    outcomes: tuple[GateOutcome, ...]
    protocol_sha256: str | None = None

    @property
    def passed(self) -> bool:
        """True only if every criterion passed (and there was at least one)."""
        return bool(self.outcomes) and all(o.passed for o in self.outcomes)

    def failed(self) -> list[str]:
        return [o.criterion.name for o in self.outcomes if not o.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_sha256": self.protocol_sha256,
            "passed": self.passed,
            "criteria": [
                {
                    **o.criterion.to_dict(),
                    "description": o.criterion.describe(),
                    "compared_value": o.compared_value,
                    "result": o.result.to_dict(),
                    "passed": o.passed,
                }
                for o in self.outcomes
            ],
        }

    def __str__(self) -> str:
        lines = []
        if self.protocol_sha256:
            lines.append(f"protocol sha256 {self.protocol_sha256}")
        width = max((len(o.criterion.name) for o in self.outcomes), default=4)
        for o in self.outcomes:
            mark = "PASS" if o.passed else "FAIL"
            lines.append(
                f"  {mark}  {o.criterion.name:<{width}}  {o.criterion.describe()}"
                f"  (observed {o.compared_value})"
            )
        lines.append(f"overall: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


def check(criterion: Criterion, result: BootstrapResult) -> bool:
    """Apply one criterion to one bootstrap result."""
    if criterion.op == "excludes":
        return not result.contains(criterion.threshold)
    value = getattr(result, criterion.bound)
    return bool(_COMPARE[criterion.op](value, criterion.threshold))


def evaluate(
    criteria: Protocol | Iterable[Criterion],
    results: Mapping[str, BootstrapResult],
    protocol_sha256: str | None = None,
) -> GateReport:
    """Check every pre-specified criterion against the results; return a report.

    Pass a `Protocol` to take its criteria and hash directly. A criterion whose
    endpoint has no result raises `ProtocolError` instead of silently passing
    or being skipped.
    """
    if isinstance(criteria, Protocol):
        protocol_sha256 = protocol_sha256 or criteria.sha256
        criteria = criteria.criteria
    outcomes = []
    for c in criteria:
        if c.endpoint not in results:
            raise ProtocolError(f"no result for endpoint {c.endpoint!r} (criterion {c.name!r})")
        outcomes.append(GateOutcome(c, results[c.endpoint], check(c, results[c.endpoint])))
    return GateReport(tuple(outcomes), protocol_sha256)
