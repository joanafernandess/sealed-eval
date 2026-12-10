import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from sealed_eval import Criterion, Protocol, ProtocolError, TamperedError, freeze, verify
from sealed_eval._canonical import canonical_json, sidecar_path


def test_canonical_json_ignores_key_order():
    a = {"b": 1, "a": {"y": [1, 2], "x": "s"}}
    b = {"a": {"x": "s", "y": [1, 2]}, "b": 1}
    assert canonical_json(a) == canonical_json(b)


def test_canonical_json_identical_floats_give_identical_text():
    assert canonical_json({"t": 0.1 + 0.2}) == canonical_json({"t": 0.30000000000000004})
    assert canonical_json({"t": np.float64(2.5)}) == canonical_json({"t": 2.5})
    assert canonical_json({"t": 6.0}) == canonical_json({"t": 6})
    assert canonical_json({"t": -0.0}) == canonical_json({"t": 0})
    assert canonical_json({"s": (1, 2)}) == canonical_json({"s": np.array([1, 2])})


def test_canonical_json_keeps_bools_distinct_from_ints():
    assert canonical_json({"x": True}) != canonical_json({"x": 1})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.nan])
def test_canonical_json_refuses_nan_and_inf(bad):
    with pytest.raises(ValueError):
        canonical_json({"x": bad})


def test_protocol_hash_is_stable_through_dict_round_trip(protocol):
    shuffled = dict(reversed(list(protocol.to_dict().items())))
    assert Protocol.from_dict(shuffled).sha256 == protocol.sha256


@pytest.mark.parametrize(
    "change",
    [
        {"name": "another study"},
        {"seeds": (1, 2, 4)},
        {"notes": "added later"},
        {"primary_endpoint": "diff_B_minus_A"},
        {"bootstrap": {"n_resamples": 2000, "level": 0.90, "seed": 7, "unit": "group"}},
        {"criteria": (Criterion("A is accurate", "mean_error_A", "high", "<", 6.5),)},
    ],
)
def test_protocol_hash_changes_when_any_field_changes(protocol, change):
    assert replace(protocol, **change).sha256 != protocol.sha256


def test_freeze_then_verify_round_trip(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    digest = freeze(protocol, path)
    assert digest == protocol.sha256
    assert sidecar_path(path).read_text().split() == [digest, "protocol.json"]
    assert verify(path) == protocol
    assert verify(path, expected_sha256=digest) == protocol


def test_freeze_is_idempotent_but_refuses_to_overwrite(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    first = freeze(protocol, path)
    assert freeze(protocol, path) == first
    with pytest.raises(FileExistsError):
        freeze(replace(protocol, notes="moved the goalposts"), path)


def test_verify_fails_when_a_threshold_is_edited(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    freeze(protocol, path)
    path.write_text(path.read_text().replace('"threshold":6', '"threshold":7'))
    with pytest.raises(TamperedError, match="changed after freezing"):
        verify(path)


def test_verify_fails_even_if_sidecar_is_rewritten_when_expected_hash_is_known(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    original = freeze(protocol, path)
    edited = replace(protocol, seeds=(1, 2))
    path.unlink()
    freeze(edited, path)  # the attacker re-freezes; the sidecar is now consistent
    with pytest.raises(TamperedError, match="expected"):
        verify(path, expected_sha256=original)


def test_verify_detects_hand_edit_that_keeps_meaning(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    freeze(protocol, path)
    pretty = json.dumps(json.loads(path.read_text()), indent=2) + "\n"
    path.write_text(pretty)
    sidecar_path(path).write_text(hashlib.sha256(pretty.encode()).hexdigest() + "  protocol.json\n")
    with pytest.raises(TamperedError, match="canonical"):
        verify(path)


def test_verify_requires_a_sidecar(protocol, tmp_path):
    path = tmp_path / "protocol.json"
    freeze(protocol, path)
    sidecar_path(path).unlink()
    with pytest.raises(TamperedError, match="never frozen"):
        verify(path)


def test_invalid_protocols_are_rejected(protocol):
    with pytest.raises(ProtocolError):
        replace(protocol, primary_endpoint="not_a_metric")
    with pytest.raises(ProtocolError):
        replace(protocol, seeds=())
    with pytest.raises(ProtocolError):
        Criterion("x", "mean_error_A", "middle", "<", 1.0)
    with pytest.raises(ProtocolError):
        replace(protocol, criteria=(Criterion("x", "unknown", "high", "<", 1.0),))


def test_freeze_validates_plain_dicts(tmp_path):
    with pytest.raises(ProtocolError):
        freeze(
            {"name": "x", "metrics": ["a"], "primary_endpoint": "b", "seeds": [1]},
            tmp_path / "p.json",
        )
