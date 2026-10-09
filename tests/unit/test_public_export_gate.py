import json
import subprocess
from pathlib import Path

import pytest
from tools.check_public_export import run_gate

_GITIGNORE = "local/\n.private_paths\nnotebooks/*\n!notebooks/.gitkeep\ndata/*\n!data/external/\n"
_GITIGNORE += "!data/raw/\ndata/raw/*\n!data/raw/kaggle/\ndata/raw/kaggle/*\n!data/raw/kaggle/PROVENANCE.md\n"
_GITIGNORE += ".env.*\n!.env.example\n"

# Літерали збираються з частин, щоб сам тест не містив email чи користувацьких шляхів
_DOMAIN = "firm" + ".ua"
_DRIVE = "C:"
_USERS = "Users"


def _git(root: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *args],  # noqa: S607
        cwd=root,
        check=True,
        capture_output=True,
    )


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _write(tmp_path, ".gitignore", _GITIGNORE)
    for keep in ("notebooks/.gitkeep", "data/external/.gitkeep", "tests/fixtures/.gitkeep", ".env.example"):
        _write(tmp_path, keep, "")
    _write(tmp_path, "data/external/manual_review.csv", "tender_id,supplier_name,supplier_name_masked,reviewer,note\n")
    _write(tmp_path, "data/raw/kaggle/PROVENANCE.md", "x")
    return tmp_path


def _commit(root: Path) -> dict[str, object]:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "x")
    return run_gate(root)


def _rules(report: dict[str, object]) -> set[str]:
    rows = report["violations"]
    assert isinstance(rows, list)
    return {row["rule"] for row in rows}


def test_run_gate_when_artifacts_clean_then_pass_and_report_has_no_values(repo: Path) -> None:
    _write(
        repo,
        "tests/fixtures/tenders/a.json",
        json.dumps({"procuringEntity": {"identifier": {"scheme": "UA-EDR", "id": "12345678"}}}),
    )

    report = _commit(repo)

    assert report["status"] == "pass"
    assert report["violation_total"] == 0
    assert "12345678" not in json.dumps(report)


def test_run_gate_when_raw_person_identifier_in_json_then_fail_without_value(repo: Path) -> None:
    document = {
        "awards": [
            {"suppliers": [{"identifier": {"scheme": "UA-EDR", "id": "1234567890"}, "name": "ФОП Іваненко Іван"}]}
        ]
    }
    _write(repo, "tests/fixtures/tenders/a.json", json.dumps(document, ensure_ascii=False))

    report = _commit(repo)

    assert report["status"] == "fail"
    assert "party_identifier" in _rules(report)
    assert "1234567890" not in json.dumps(report)
    assert "Іваненко" not in json.dumps(report, ensure_ascii=False)


def test_run_gate_when_contact_email_in_json_then_fail(repo: Path) -> None:
    document = {"procuringEntity": {"contactPoint": {"email": "boss@" + _DOMAIN}}}
    _write(repo, "tests/fixtures/tenders/a.json", json.dumps(document))

    assert "email" in _rules(_commit(repo))


def test_run_gate_when_csv_has_raw_ten_digit_supplier_then_fail(repo: Path) -> None:
    _write(repo, "tests/fixtures/sample_tenders_2022.csv", "tender_id,supplier_id\nt1,1234567890\n")

    assert "csv_org_identifier" in _rules(_commit(repo))


def test_run_gate_when_csv_has_only_legal_and_synthetic_codes_then_pass(repo: Path) -> None:
    _write(
        repo,
        "tests/fixtures/sample_tenders_2022.csv",
        "tender_id,supplier_id\nt1,12345678\nt2,9912345678\nt3,1234567\n",
    )

    assert _commit(repo)["status"] == "pass"


def test_run_gate_when_manual_review_has_person_name_or_reviewer_then_fail(repo: Path) -> None:
    _write(
        repo,
        "data/external/manual_review.csv",
        "tender_id,supplier_name,supplier_name_masked,reviewer,note\nt1,Іваненко Іван,false,Петренко П.,ok\n",
    )

    rules = _rules(_commit(repo))

    assert {"manual_review_supplier_name", "manual_review_reviewer"} <= rules


def test_run_gate_when_manual_review_note_has_full_name_then_fail(repo: Path) -> None:
    _write(
        repo,
        "data/external/manual_review.csv",
        "tender_id,supplier_name,supplier_name_masked,reviewer,note\n"
        't1,"ТОВ ""А""",false,author,Сидоренко Сидір Сидорович\n',
    )

    assert "manual_review_note" in _rules(_commit(repo))


def test_run_gate_when_absolute_user_path_tracked_then_fail(repo: Path) -> None:
    escaped = f"{_DRIVE}\\\\{_USERS}\\\\someone\\\\proj\\\\m.json"
    _write(repo, "reports/archive/m.json", f'{{"path": "{escaped}"}}')

    assert "absolute_path" in _rules(_commit(repo))


def test_run_gate_when_ignored_path_force_tracked_then_fail(repo: Path) -> None:
    _write(repo, "local/note.txt", "private")
    _git(repo, "add", "-f", "local/note.txt")

    assert "ignored_path_tracked" in _rules(_commit(repo))


def test_run_gate_when_manifest_path_not_ignored_then_fail(repo: Path) -> None:
    _write(repo, ".private_paths", "# коментар\nscratch/draft.txt\nlocal/ok.txt\n")

    report = _commit(repo)

    assert report["private_paths_checked"] == 2
    assert [row["path"] for row in report["violations"] if row["rule"] == "private_path_not_ignored"] == [
        "scratch/draft.txt"
    ]


def test_run_gate_when_no_manifest_then_generic_checks_only(repo: Path) -> None:
    report = _commit(repo)

    assert report["private_manifest_present"] is False
    assert report["status"] == "pass"


def test_run_gate_when_gitkeep_ignored_then_fail(repo: Path) -> None:
    _write(repo, ".gitignore", _GITIGNORE.replace("!notebooks/.gitkeep\n", ""))

    assert "public_path_ignored" in _rules(_commit(repo))
