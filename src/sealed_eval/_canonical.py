"""Canonical JSON and SHA-256 sidecar files, shared by `protocol` and `sealed`.

A hash is only useful if the same content always produces the same bytes.
Python's `json.dumps` does not guarantee that on its own: key order follows
insertion order, NumPy scalars are rejected, and NaN is written as a
non-standard token. `canonical_json` fixes all of this:

* keys are sorted, separators carry no spaces, the output is UTF-8;
* NumPy scalars and arrays become plain Python numbers and lists, tuples become lists;
* a float with an integral value is written as an integer (6.0 -> 6),
  so "6 mm" hashes the same whether it was typed as 6 or 6.0; -0.0 becomes 0;
* other floats use Python's shortest round-trip repr, which is stable across
  platforms (0.1 + 0.2 and 0.30000000000000004 are the same float, same text);
* NaN and infinity are refused, because they have no portable JSON form.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .errors import TamperedError


def normalise(obj: Any) -> Any:
    """Return a JSON-ready copy of `obj` with the conversions listed in the module docstring."""
    if isinstance(obj, Mapping):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON keys must be strings, got {key!r}")
            out[key] = normalise(value)
        return out
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [normalise(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"NaN and infinity cannot be frozen: {obj!r}")
        return int(obj) if obj.is_integer() else obj
    raise TypeError(f"Cannot write {type(obj).__name__} to canonical JSON: {obj!r}")


def canonical_json(obj: Any) -> str:
    """Serialise `obj` to one canonical JSON string (no trailing newline)."""
    return json.dumps(
        normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    """Hash a file in 1 MiB chunks, so large data files do not need to fit in memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sidecar_path(path: str | os.PathLike) -> Path:
    """`protocol.json` -> `protocol.json.sha256` (same format as the `sha256sum` tool)."""
    path = Path(path)
    return path.with_name(path.name + ".sha256")


def write_frozen(obj: Any, path: str | os.PathLike) -> str:
    """Write canonical JSON plus its sidecar hash; return the hash.

    Refuses to replace an existing file with different content: a frozen file
    is changed by freezing a new file under a new name, never in place.
    Writing the same content again is allowed and returns the same hash.
    """
    path = Path(path)
    data = (canonical_json(obj) + "\n").encode("utf-8")
    digest = sha256_hex(data)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} is already frozen with different content")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic on POSIX: readers never see a half-written file
    sidecar_path(path).write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def read_frozen(path: str | os.PathLike, expected_sha256: str | None = None) -> tuple[Any, str]:
    """Load a frozen JSON file after checking it; return (object, hash).

    Three checks, each raising `TamperedError`:
    1. the file hash equals the hash in the sidecar;
    2. if given, the file hash equals `expected_sha256` (a hash recorded elsewhere,
       for example in a thesis, a commit message or the access log);
    3. the file is still in canonical form, so a hand edit that also rewrote
       the sidecar is caught when it changed formatting.
    """
    path = Path(path)
    data = path.read_bytes()
    digest = sha256_hex(data)
    side = sidecar_path(path)
    if not side.exists():
        raise TamperedError(f"{side} is missing; {path.name} was never frozen")
    recorded = side.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise TamperedError(
            f"{path.name} changed after freezing: sha256 {digest[:12]}... "
            f"but the sidecar records {recorded[:12]}..."
        )
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise TamperedError(
            f"{path.name} has sha256 {digest[:12]}..., expected {expected_sha256[:12]}..."
        )
    obj = json.loads(data.decode("utf-8"))
    if (canonical_json(obj) + "\n").encode("utf-8") != data:
        raise TamperedError(f"{path.name} is not in canonical form; it was edited by hand")
    return obj, digest
