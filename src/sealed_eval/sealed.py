"""Sealed test sets and the access log that limits how often they are opened.

Sealing records *which* cases form the test set (and, optionally, a hash of
each case's file) before any model is trained. Opening the test set is a
logged event: each opening appends one line to a JSONL access log with the
time, the protocol hash, the manifest hash and the purpose. By default only
one opening is allowed. A second attempt raises `TestAlreadyOpenedError` and
the refused attempt is itself written to the log; it only goes through with
an explicit, recorded reason.

Each log line stores the SHA-256 of the previous line, so deleting or editing
an earlier entry breaks the chain and is detected the next time the log is read.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._canonical import canonical_json, read_frozen, sha256_file, sha256_hex, write_frozen
from .errors import TamperedError, TestAlreadyOpenedError
from .protocol import Protocol, verify

MANIFEST_SCHEMA = "sealed_eval.manifest/1"
GENESIS = "0" * 64  # "previous line hash" of the first entry


# --------------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class SealedManifest:
    """The identity of a test set: sorted case IDs and, optionally, per-case file hashes."""

    case_ids: tuple[str, ...]
    file_sha256: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MANIFEST_SCHEMA,
            "n_cases": len(self.case_ids),
            "case_ids": list(self.case_ids),
            "file_sha256": dict(self.file_sha256),
        }

    @property
    def sha256(self) -> str:
        return sha256_hex((canonical_json(self.to_dict()) + "\n").encode("utf-8"))

    def save(self, path: str | os.PathLike) -> str:
        """Write the manifest as canonical JSON plus a `.sha256` sidecar; return the hash."""
        return write_frozen(self.to_dict(), path)

    def verify_files(self, files: Mapping[str, str | os.PathLike]) -> None:
        """Check that the files given now are exactly the files hashed at sealing time."""
        if set(files) != set(self.file_sha256):
            raise TamperedError("the set of test files differs from the sealed set")
        for case_id, path in files.items():
            if sha256_file(path) != self.file_sha256[case_id]:
                raise TamperedError(f"test file for case {case_id!r} changed after sealing")


def seal(
    case_ids: Iterable[str], files: Mapping[str, str | os.PathLike] | None = None
) -> SealedManifest:
    """Build a manifest from test case IDs (order does not matter; duplicates are refused).

    `files` optionally maps each case ID to its data file; only the hash of
    the content is stored, never the path, so the manifest is portable.
    """
    ids = [str(c) for c in case_ids]
    if not ids:
        raise ValueError("cannot seal an empty test set")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case IDs in the test set")
    hashes: dict[str, str] = {}
    if files is not None:
        if set(files) != set(ids):
            raise ValueError("files must contain exactly one entry per test case")
        hashes = {str(c): sha256_file(p) for c, p in files.items()}
    return SealedManifest(tuple(sorted(ids)), hashes)


def load_manifest(path: str | os.PathLike, expected_sha256: str | None = None) -> SealedManifest:
    """Reload a saved manifest, raising `TamperedError` if it changed."""
    data, _ = read_frozen(path, expected_sha256)
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"not a sealed_eval manifest: {path}")
    return SealedManifest(tuple(data["case_ids"]), data["file_sha256"])


# --------------------------------------------------------------------------- access log


class AccessLog:
    """Append-only JSONL log of test-set openings, with a limit on how many are allowed."""

    def __init__(self, path: str | os.PathLike, max_openings: int = 1) -> None:
        if max_openings < 1:
            raise ValueError("max_openings must be at least 1")
        self.path = Path(path)
        self.max_openings = max_openings

    def entries(self) -> list[dict[str, Any]]:
        """Read every entry, checking the hash chain; raises `TamperedError` if it is broken."""
        if not self.path.exists():
            return []
        out, previous = [], GENESIS
        lines = self.path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            entry = json.loads(line)
            if entry.get("prev_sha256") != previous or entry.get("seq") != number:
                raise TamperedError(
                    f"access log broken at line {number}: an entry was edited or removed"
                )
            out.append(entry)
            previous = sha256_hex(line.encode("utf-8"))
        return out

    def openings(self) -> int:
        """Number of granted openings so far (refused attempts are logged but not counted)."""
        return sum(e["granted"] for e in self.entries())

    def open_test(
        self,
        protocol_sha256: str,
        manifest_sha256: str,
        purpose: str,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        """Record an opening and return its entry; raise if the limit is reached.

        Past the limit, the attempt is still written to the log (granted=false)
        before `TestAlreadyOpenedError` is raised, so a refused peek leaves a trace.
        A non-empty `override_reason` lets the opening through and stores the reason.
        """
        if not purpose.strip():
            raise ValueError("an opening needs a stated purpose")
        if override_reason is not None and not override_reason.strip():
            raise ValueError("an override needs a non-empty reason")
        entries = self.entries()
        used = sum(e["granted"] for e in entries)
        granted = used < self.max_openings or override_reason is not None
        entry = self._append(
            entries,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "protocol_sha256": protocol_sha256,
                "manifest_sha256": manifest_sha256,
                "purpose": purpose,
                "granted": granted,
                "override_reason": override_reason,
                "openings_before": used,
                "max_openings": self.max_openings,
            },
        )
        if not granted:
            raise TestAlreadyOpenedError(
                f"test set already opened {used} time(s) (limit {self.max_openings}); "
                "this attempt was logged. Pass an override reason to open it anyway."
            )
        return entry

    def _append(self, entries: list[dict[str, Any]], fields: dict[str, Any]) -> dict[str, Any]:
        if entries:
            last_line = self.path.read_text(encoding="utf-8").splitlines()[-1]
            previous = sha256_hex(last_line.encode("utf-8"))
        else:
            previous = GENESIS
        entry = {"seq": len(entries) + 1, "prev_sha256": previous, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:  # "a": never rewrite earlier lines
            f.write(canonical_json(entry) + "\n")
        return entry


def open_test(
    protocol_path: str | os.PathLike,
    manifest_path: str | os.PathLike,
    log_path: str | os.PathLike,
    purpose: str,
    *,
    max_openings: int = 1,
    override_reason: str | None = None,
    files: Mapping[str, str | os.PathLike] | None = None,
) -> tuple[Protocol, SealedManifest, dict[str, Any]]:
    """Verify protocol and manifest, then log the opening. Returns (protocol, manifest, entry).

    Nothing is logged if the protocol or manifest fail verification: a
    tampered plan cannot even reach the test set.
    """
    protocol = verify(protocol_path)
    manifest = load_manifest(manifest_path)
    if files is not None:
        manifest.verify_files(files)
    log = AccessLog(log_path, max_openings=max_openings)
    entry = log.open_test(protocol.sha256, manifest.sha256, purpose, override_reason)
    return protocol, manifest, entry
