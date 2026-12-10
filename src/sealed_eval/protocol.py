"""Pre-registered analysis protocols, frozen by SHA-256 before the test set is opened.

The protocol says, before any test result exists, which metrics will be
reported, which one is primary, which seeds are used, how uncertainty is
computed and which pass criteria decide success. `freeze` writes it as
canonical JSON next to a `.sha256` sidecar; `verify` reloads it and refuses to
continue if a single byte has changed. Changing a criterion after seeing the
results therefore changes the hash, and the change is visible.

Example
-------
>>> p = Protocol(
...     name="demo",
...     metrics=("mean_error_mm",),
...     primary_endpoint="mean_error_mm",
...     criteria=(Criterion("accurate", "mean_error_mm", "high", "<", 6.0),),
...     seeds=(1, 2, 3),
... )
>>> p.sha256 == Protocol.from_dict(p.to_dict()).sha256
True
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._canonical import canonical_json, read_frozen, sha256_hex, write_frozen
from .errors import ProtocolError

SCHEMA = "sealed_eval.protocol/1"

#: Which number of a `BootstrapResult` a criterion looks at.
BOUNDS = ("estimate", "low", "high")
#: Comparison operators. "excludes" asks whether the whole interval [low, high]
#: lies on one side of the threshold (used for "the CI of the difference excludes 0").
OPS = ("<", "<=", ">", ">=", "excludes")


@dataclass(frozen=True)
class Criterion:
    """One pass criterion, fixed in advance.

    `Criterion("A accurate", "mean_error_A", "high", "<", 6.0)` reads:
    the upper end of the CI of `mean_error_A` must be below 6.0.
    `Criterion("B differs", "diff_B_minus_A", "high", "excludes", 0.0)`
    reads: the CI of the difference must not contain 0 (`bound` is ignored).
    """

    name: str
    endpoint: str
    bound: str
    op: str
    threshold: float

    def __post_init__(self) -> None:
        if self.bound not in BOUNDS:
            raise ProtocolError(f"criterion {self.name!r}: bound must be one of {BOUNDS}")
        if self.op not in OPS:
            raise ProtocolError(f"criterion {self.name!r}: op must be one of {OPS}")

    def describe(self) -> str:
        if self.op == "excludes":
            return f"CI of {self.endpoint} excludes {self.threshold:g}"
        return f"{self.bound} of {self.endpoint} {self.op} {self.threshold:g}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "bound": self.bound,
            "op": self.op,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Criterion:
        return cls(d["name"], d["endpoint"], d["bound"], d["op"], float(d["threshold"]))


@dataclass(frozen=True)
class Protocol:
    """An analysis plan. All fields are part of the hash."""

    name: str
    metrics: tuple[str, ...]
    primary_endpoint: str
    criteria: tuple[Criterion, ...]
    seeds: tuple[int, ...]
    bootstrap: Mapping[str, Any] = field(
        default_factory=lambda: {"n_resamples": 10_000, "level": 0.95, "seed": 0, "unit": "group"}
    )
    notes: str = ""

    def __post_init__(self) -> None:
        # Accept lists from JSON and store tuples, so the object is hashable-safe and immutable.
        object.__setattr__(self, "metrics", tuple(self.metrics))
        object.__setattr__(self, "criteria", tuple(self.criteria))
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        object.__setattr__(self, "bootstrap", dict(self.bootstrap))
        self.validate()

    def validate(self) -> None:
        """Reject plans that could not be evaluated unambiguously."""
        if not self.name:
            raise ProtocolError("protocol needs a name")
        if len(set(self.metrics)) != len(self.metrics) or not self.metrics:
            raise ProtocolError("metrics must be a non-empty list without repeats")
        if self.primary_endpoint not in self.metrics:
            raise ProtocolError(f"primary endpoint {self.primary_endpoint!r} is not a metric")
        if not self.seeds:
            raise ProtocolError("at least one seed is required")
        names = [c.name for c in self.criteria]
        if len(set(names)) != len(names):
            raise ProtocolError("criterion names must be unique")
        for c in self.criteria:
            if c.endpoint not in self.metrics:
                raise ProtocolError(f"criterion {c.name!r} uses unknown metric {c.endpoint!r}")
        level = self.bootstrap.get("level", 0.95)
        if not 0 < level < 1:
            raise ProtocolError("bootstrap level must be between 0 and 1")
        if self.bootstrap.get("unit", "group") not in ("group", "case"):
            raise ProtocolError("bootstrap unit must be 'group' or 'case'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "metrics": list(self.metrics),
            "primary_endpoint": self.primary_endpoint,
            "criteria": [c.to_dict() for c in self.criteria],
            "seeds": list(self.seeds),
            "bootstrap": dict(self.bootstrap),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Protocol:
        if d.get("schema", SCHEMA) != SCHEMA:
            raise ProtocolError(f"unknown protocol schema {d.get('schema')!r}")
        optional = {k: d[k] for k in ("bootstrap", "notes") if k in d}
        return cls(
            name=d["name"],
            metrics=tuple(d["metrics"]),
            primary_endpoint=d["primary_endpoint"],
            criteria=tuple(Criterion.from_dict(c) for c in d.get("criteria", ())),
            seeds=tuple(d["seeds"]),
            **optional,
        )

    @property
    def sha256(self) -> str:
        """Hash of the canonical form; equal to the hash `freeze` writes to disk."""
        return sha256_hex((canonical_json(self.to_dict()) + "\n").encode("utf-8"))


def freeze(protocol: Protocol | Mapping[str, Any], path: str | os.PathLike) -> str:
    """Validate and write the protocol as canonical JSON plus `<path>.sha256`; return the hash.

    A plain dict is accepted but goes through `Protocol.from_dict` first, so an
    invalid plan can never be frozen.
    """
    if not isinstance(protocol, Protocol):
        protocol = Protocol.from_dict(protocol)
    return write_frozen(protocol.to_dict(), path)


def verify(path: str | os.PathLike, expected_sha256: str | None = None) -> Protocol:
    """Load a frozen protocol, raising `TamperedError` if it changed since `freeze`."""
    data, _ = read_frozen(path, expected_sha256)
    return Protocol.from_dict(data)
