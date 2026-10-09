from pathlib import Path

from tools.check_public_export import run_gate

_ROOT = Path(__file__).resolve().parents[2]


def test_tracked_artifacts_when_gate_runs_then_no_personal_data_and_private_paths_ignored() -> None:
    report = run_gate(_ROOT)

    assert report["violations"] == []
    assert report["status"] == "pass"
