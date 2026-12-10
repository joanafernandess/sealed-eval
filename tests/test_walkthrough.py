import runpy
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "walkthrough.py"


def test_walkthrough_runs_end_to_end(capsys):
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    out = capsys.readouterr().out
    assert "appear in more than one split" in out  # the naive split leaks
    assert "Second opening refused" in out
    assert "overall:" in out
