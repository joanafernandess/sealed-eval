import json

from sealed_eval.cli import main


def test_cli_full_cycle(protocol, tmp_path, capsys):
    draft = tmp_path / "protocol.json"
    draft.write_text(json.dumps(protocol.to_dict(), indent=2))
    ids = tmp_path / "test_ids.txt"
    ids.write_text("case_2\ncase_1\n\ncase_3\n")
    frozen = tmp_path / "protocol.frozen.json"
    manifest = tmp_path / "manifest.json"
    log = tmp_path / "access.jsonl"

    assert main(["freeze", str(draft)]) == 0
    assert protocol.sha256 in capsys.readouterr().out
    assert main(["verify", str(frozen), "--expect", protocol.sha256]) == 0
    assert main(["seal", str(ids), "--out", str(manifest)]) == 0

    opening = [
        "open-test",
        "--protocol",
        str(frozen),
        "--manifest",
        str(manifest),
        "--log",
        str(log),
    ]
    assert main([*opening, "--purpose", "final evaluation"]) == 0
    assert main([*opening, "--purpose", "peek"]) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert main([*opening, "--purpose", "rerun", "--override-reason", "power cut"]) == 0
    assert main(["verify", str(frozen), "--log", str(log)]) == 0
    assert "3 entries, 2 granted" in capsys.readouterr().out


def test_cli_reports_tampering(protocol, tmp_path, capsys):
    draft = tmp_path / "protocol.json"
    draft.write_text(json.dumps(protocol.to_dict()))
    frozen = tmp_path / "protocol.frozen.json"
    main(["freeze", str(draft)])
    frozen.write_text(frozen.read_text().replace('"seed":7', '"seed":8'))
    assert main(["verify", str(frozen)]) == 1
    assert "TAMPERED" in capsys.readouterr().err


def test_cli_rejects_invalid_protocol(tmp_path, capsys):
    draft = tmp_path / "protocol.json"
    draft.write_text(
        json.dumps({"name": "x", "metrics": ["a"], "primary_endpoint": "b", "seeds": [1]})
    )
    assert main(["freeze", str(draft)]) == 3
    assert "primary endpoint" in capsys.readouterr().err
