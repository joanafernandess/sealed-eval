import json

import pytest

from sealed_eval import (
    AccessLog,
    TamperedError,
    TestAlreadyOpenedError,
    freeze,
    load_manifest,
    open_test,
    seal,
)


def test_manifest_hash_ignores_input_order():
    assert seal(["c3", "c1", "c2"]).sha256 == seal(["c1", "c2", "c3"]).sha256
    assert seal(["c1", "c2"]).sha256 != seal(["c1", "c2", "c3"]).sha256


def test_seal_rejects_duplicates_and_empty_sets():
    with pytest.raises(ValueError):
        seal(["c1", "c1"])
    with pytest.raises(ValueError):
        seal([])


def test_file_contents_are_sealed(tmp_path):
    files = {}
    for name in ("c1", "c2"):
        files[name] = tmp_path / f"{name}.bin"
        files[name].write_bytes(name.encode() * 10)
    manifest = seal(files, files=files)
    manifest.verify_files(files)
    files["c2"].write_bytes(b"swapped")
    with pytest.raises(TamperedError, match="c2"):
        manifest.verify_files(files)


def test_manifest_save_and_load(tmp_path):
    manifest = seal(["b", "a"])
    digest = manifest.save(tmp_path / "manifest.json")
    assert digest == manifest.sha256
    assert load_manifest(tmp_path / "manifest.json") == manifest


def test_first_opening_is_granted_and_logged(tmp_path):
    log = AccessLog(tmp_path / "access.jsonl")
    entry = log.open_test("p" * 64, "m" * 64, "final evaluation")
    assert entry["granted"] and entry["seq"] == 1
    assert log.openings() == 1


def test_second_opening_raises_and_is_logged(tmp_path):
    log = AccessLog(tmp_path / "access.jsonl")
    log.open_test("p" * 64, "m" * 64, "final evaluation")
    with pytest.raises(TestAlreadyOpenedError):
        log.open_test("p" * 64, "m" * 64, "just one more look")
    entries = log.entries()
    assert [e["granted"] for e in entries] == [True, False]
    assert entries[1]["purpose"] == "just one more look"
    assert log.openings() == 1


def test_override_requires_and_records_a_reason(tmp_path):
    log = AccessLog(tmp_path / "access.jsonl")
    log.open_test("p" * 64, "m" * 64, "final evaluation")
    with pytest.raises(ValueError):
        log.open_test("p" * 64, "m" * 64, "rerun", override_reason="  ")
    entry = log.open_test("p" * 64, "m" * 64, "rerun", override_reason="GPU crash mid-run")
    assert entry["granted"] and entry["override_reason"] == "GPU crash mid-run"
    assert log.openings() == 2


def test_max_openings_is_configurable(tmp_path):
    log = AccessLog(tmp_path / "access.jsonl", max_openings=2)
    log.open_test("p" * 64, "m" * 64, "one")
    log.open_test("p" * 64, "m" * 64, "two")
    with pytest.raises(TestAlreadyOpenedError):
        log.open_test("p" * 64, "m" * 64, "three")


def test_deleting_a_log_line_is_detected(tmp_path):
    path = tmp_path / "access.jsonl"
    log = AccessLog(path, max_openings=3)
    for purpose in ("one", "two", "three"):
        log.open_test("p" * 64, "m" * 64, purpose)
    lines = path.read_text().splitlines()
    path.write_text(lines[1] + "\n" + lines[2] + "\n")  # remove the first opening
    with pytest.raises(TamperedError):
        log.entries()


def test_editing_a_log_line_is_detected(tmp_path):
    path = tmp_path / "access.jsonl"
    log = AccessLog(path)
    log.open_test("p" * 64, "m" * 64, "one")
    with pytest.raises(TestAlreadyOpenedError):
        log.open_test("p" * 64, "m" * 64, "two")
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    first["purpose"] = "rewritten"
    path.write_text(json.dumps(first) + "\n" + lines[1] + "\n")
    with pytest.raises(TamperedError):
        log.entries()


def test_open_test_end_to_end_refuses_a_tampered_protocol(protocol, tmp_path):
    p, m, log = tmp_path / "protocol.json", tmp_path / "manifest.json", tmp_path / "access.jsonl"
    freeze(protocol, p)
    seal(["a", "b"]).save(m)
    p.write_text(p.read_text().replace('"seeds":[1,2,3]', '"seeds":[1,2]'))
    with pytest.raises(TamperedError):
        open_test(p, m, log, "final evaluation")
    assert not log.exists()  # nothing reached the log


def test_open_test_end_to_end(protocol, tmp_path):
    p, m, log = tmp_path / "protocol.json", tmp_path / "manifest.json", tmp_path / "access.jsonl"
    freeze(protocol, p)
    seal(["a", "b"]).save(m)
    loaded, manifest, entry = open_test(p, m, log, "final evaluation")
    assert loaded == protocol and manifest.case_ids == ("a", "b")
    assert entry["protocol_sha256"] == protocol.sha256
    with pytest.raises(TestAlreadyOpenedError):
        open_test(p, m, log, "again")
