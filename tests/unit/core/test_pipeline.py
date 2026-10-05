import json
import subprocess
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
import structlog

from varta.core.config import get_settings
from varta.core.exceptions import PipelineError
from varta.core.logger import correlation_id
from varta.core.pipeline import _git_state, pipeline_step

RECORD_KEYS = {
    "run_id",
    "step",
    "started_at",
    "finished_at",
    "duration_s",
    "status",
    "git_sha",
    "git_dirty",
    "source_sha256",
    "params",
    "error",
}

_REPO_ROOT = Path(__file__).resolve().parents[3]


class FakeRepo:
    pass


class Mode(Enum):
    FULL = "full"


@pytest.fixture
def runs_path(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[Path]:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    _git_state.cache_clear()
    yield tmp_path / "meta" / "pipeline_runs.jsonl"
    get_settings.cache_clear()
    _git_state.cache_clear()


def _records(path: Path) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_pipeline_step_when_step_succeeds_then_journal_has_one_record_with_expected_keys(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step(rows: int) -> int:
        return rows

    step(10)

    records = _records(runs_path)
    assert len(records) == 1
    assert set(records[0]) == RECORD_KEYS


def test_pipeline_step_when_step_succeeds_then_status_is_ok_and_error_is_none(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    record = _records(runs_path)[0]
    assert record["status"] == "ok"
    assert record["error"] is None


def test_pipeline_step_when_step_succeeds_then_step_name_and_params_are_recorded(runs_path: Path) -> None:
    @pipeline_step("silver")
    def step(rows: int, mode: str = "full") -> None:
        return None

    step(10)

    record = _records(runs_path)[0]
    assert record["step"] == "silver"
    assert record["params"] == {"rows": 10, "mode": "full"}


def test_pipeline_step_when_step_returns_value_then_value_is_passed_through(
    runs_path: Path,  # noqa: ARG001
) -> None:
    @pipeline_step("silver")
    def step(rows: int) -> int:
        return rows * 2

    result = step(21)

    assert result == 42


def test_pipeline_step_when_step_sleeps_then_duration_is_at_least_sleep(runs_path: Path) -> None:
    @pipeline_step("gold")
    def step() -> None:
        time.sleep(0.05)

    step()

    duration = _records(runs_path)[0]["duration_s"]
    assert isinstance(duration, float)
    assert duration >= 0.05


def test_pipeline_step_when_git_state_is_slow_then_duration_excludes_it(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Регресія: git_state рахувався до фіксації duration_s, тому підпроцес git накручував тривалість кроку
    def _slow_git(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        time.sleep(0.2)
        stdout = "" if "status" in args else "a" * 40 + "\n"
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _slow_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        time.sleep(0.02)

    step()

    duration = _records(runs_path)[0]["duration_s"]
    assert duration < 0.1


def test_pipeline_step_when_journal_write_fails_with_non_os_error_then_step_exception_propagates(
    runs_path: Path,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Регресія: guard ловив лише OSError, тому TypeError (напр. з json.dumps на нестандартному ключі
    # params) підміняв доменний виняток кроку замість того, щоб лишитись лише в логах
    def _broken_append(_record: dict[str, Any]) -> None:
        raise TypeError("keys must be str")

    monkeypatch.setattr("varta.core.pipeline._append_run", _broken_append)

    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError, match="порожній зріз"):
        step()


def test_pipeline_step_when_step_succeeds_then_timestamps_are_timezone_aware(runs_path: Path) -> None:
    @pipeline_step("gold")
    def step() -> None:
        return None

    step()

    record = _records(runs_path)[0]
    assert datetime.fromisoformat(record["started_at"]).tzinfo is not None
    assert datetime.fromisoformat(record["finished_at"]).tzinfo is not None


def test_pipeline_step_when_step_succeeds_then_finished_at_is_not_before_started_at(runs_path: Path) -> None:
    @pipeline_step("gold")
    def step() -> None:
        return None

    step()

    record = _records(runs_path)[0]
    assert datetime.fromisoformat(record["finished_at"]) >= datetime.fromisoformat(record["started_at"])


def test_pipeline_step_when_step_runs_then_run_id_is_bound_as_correlation_id(runs_path: Path) -> None:
    seen: list[str] = []

    @pipeline_step("score")
    def step() -> None:
        seen.append(correlation_id.get())

    step()

    assert seen == [_records(runs_path)[0]["run_id"]]


def test_pipeline_step_when_step_finished_then_correlation_id_is_cleared(
    runs_path: Path,  # noqa: ARG001
) -> None:
    @pipeline_step("score")
    def step() -> None:
        return None

    step()

    assert correlation_id.get() == ""


def test_pipeline_step_when_step_succeeds_then_start_and_finish_events_are_logged(runs_path: Path) -> None:
    @pipeline_step("load")
    def step() -> None:
        return None

    with structlog.testing.capture_logs() as logs:
        step()

    run_id = _records(runs_path)[0]["run_id"]
    assert [entry["event"] for entry in logs] == ["pipeline_step.start", "pipeline_step.finish"]
    assert [entry["step"] for entry in logs] == ["load", "load"]
    assert [entry["run_id"] for entry in logs] == [run_id, run_id]


def test_pipeline_step_when_called_twice_then_records_are_appended_with_distinct_run_ids(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()
    step()

    records = _records(runs_path)
    assert len(records) == 2
    assert records[0]["run_id"] != records[1]["run_id"]


def test_pipeline_step_when_git_available_then_git_sha_matches_repo_head(runs_path: Path) -> None:
    head = subprocess.run(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_sha"] == head


def test_pipeline_step_when_git_state_is_read_then_commands_run_in_repo_root(
    runs_path: Path,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path | None] = []

    def _spy_git(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs.get("cwd"))
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _spy_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert calls
    assert set(calls) == {_REPO_ROOT}


def test_pipeline_step_when_working_tree_is_dirty_then_git_dirty_is_true(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _dirty_git(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        stdout = " M src/varta/core/pipeline.py\n" if "status" in args else "a" * 40 + "\n"
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _dirty_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_dirty"] is True


def test_pipeline_step_when_working_tree_is_clean_then_git_dirty_is_false(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _clean_git(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        stdout = "" if "status" in args else "a" * 40 + "\n"
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _clean_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_dirty"] is False


def test_pipeline_step_when_step_raises_then_same_exception_propagates(
    runs_path: Path,  # noqa: ARG001
) -> None:
    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError, match="порожній зріз"):
        step()


def test_pipeline_step_when_step_raises_then_record_status_is_failed(runs_path: Path) -> None:
    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError):
        step()

    records = _records(runs_path)
    assert len(records) == 1
    assert records[0]["status"] == "failed"


def test_pipeline_step_when_step_raises_then_error_carries_type_and_message(runs_path: Path) -> None:
    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError):
        step()

    error = _records(runs_path)[0]["error"]
    assert error["type"] == "PipelineError"
    assert error["message"] == "порожній зріз"
    assert "PipelineError: порожній зріз" in error["traceback"]


def test_pipeline_step_when_chained_error_then_journal_and_log_preserve_full_traceback(runs_path: Path) -> None:
    @pipeline_step("product-views")
    def step() -> None:
        try:
            raise OSError("No space left on device\nAdditional filesystem detail")
        except OSError as exc:
            raise PipelineError("Етап export не завершено") from exc

    with structlog.testing.capture_logs() as logs, pytest.raises(PipelineError):
        step()

    error = _records(runs_path)[0]["error"]
    assert "OSError: No space left on device\nAdditional filesystem detail" in error["traceback"]
    assert "PipelineError: Етап export не завершено" in error["traceback"]
    assert "test_pipeline.py" in error["traceback"]
    assert logs[-1]["exception"] == error["traceback"]
    assert logs[-1]["error_message"] == error["message"]


def test_pipeline_step_when_step_raises_then_failure_event_is_logged(
    runs_path: Path,  # noqa: ARG001
) -> None:
    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with structlog.testing.capture_logs() as logs, pytest.raises(PipelineError):
        step()

    assert [entry["event"] for entry in logs] == ["pipeline_step.start", "pipeline_step.failed"]


def test_pipeline_step_when_step_raises_then_correlation_id_is_cleared(
    runs_path: Path,  # noqa: ARG001
) -> None:
    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError):
        step()

    assert correlation_id.get() == ""


def test_pipeline_step_when_git_is_unavailable_then_git_sha_is_empty(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _no_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_sha"] == ""


def test_pipeline_step_when_git_is_unavailable_then_git_dirty_is_false(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _no_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_dirty"] is False


def test_pipeline_step_when_git_process_hangs_then_git_sha_is_empty_and_step_does_not_hang(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _hanging_git(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="git", timeout=kwargs.get("timeout", 5.0))

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _hanging_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    record = _records(runs_path)[0]
    assert record["git_sha"] == ""
    assert record["git_dirty"] is False


def test_pipeline_step_when_git_binary_is_not_executable_then_git_sha_is_empty(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _permission_denied_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise PermissionError("git")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _permission_denied_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    record = _records(runs_path)[0]
    assert record["git_sha"] == ""
    assert record["git_dirty"] is False


def test_pipeline_step_when_git_exits_nonzero_then_git_sha_is_empty(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _failed_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["git"], returncode=128, stdout="", stderr="fatal")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _failed_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_sha"] == ""


def test_pipeline_step_when_git_exits_nonzero_then_git_dirty_is_false(
    runs_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _failed_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["git"], returncode=128, stdout="", stderr="fatal")

    monkeypatch.setattr("varta.core.pipeline.subprocess.run", _failed_git)
    _git_state.cache_clear()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert _records(runs_path)[0]["git_dirty"] is False


def test_pipeline_step_when_params_contain_path_and_decimal_then_values_are_serialised_as_str(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step(source: Path, threshold: Decimal) -> None:
        return None

    step(Path("data/raw/kaggle/tenders.csv"), Decimal("50000.00"))

    params = _records(runs_path)[0]["params"]
    assert params == {"source": str(Path("data/raw/kaggle/tenders.csv")), "threshold": "50000.00"}


def test_pipeline_step_when_param_is_datetime_then_value_is_serialised_as_str(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step(since: datetime) -> None:
        return None

    step(datetime(2024, 3, 1, 10, 0, tzinfo=UTC))

    assert _records(runs_path)[0]["params"] == {"since": "2024-03-01 10:00:00+00:00"}


def test_pipeline_step_when_param_is_enum_then_member_value_is_recorded(runs_path: Path) -> None:
    @pipeline_step("bronze")
    def step(mode: Mode) -> None:
        return None

    step(Mode.FULL)

    assert _records(runs_path)[0]["params"] == {"mode": "full"}


def test_pipeline_step_when_param_is_non_serialisable_object_then_recorded_as_class_name(runs_path: Path) -> None:
    @pipeline_step("load")
    def step(repo: FakeRepo) -> None:
        return None

    step(FakeRepo())

    recorded = _records(runs_path)[0]["params"]["repo"]
    assert recorded == "<FakeRepo>"
    assert "0x" not in recorded


def test_pipeline_step_when_wrapped_is_method_then_self_is_excluded_from_params(runs_path: Path) -> None:
    class Loader:
        @pipeline_step("load")
        def run(self, batch: int) -> None:
            return None

    Loader().run(500)

    assert _records(runs_path)[0]["params"] == {"batch": 500}


def test_pipeline_step_when_journal_write_fails_on_failure_path_then_domain_exception_propagates(
    runs_path: Path,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_append(_record: dict[str, object]) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr("varta.core.pipeline._append_run", _broken_append)

    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with pytest.raises(PipelineError, match="порожній зріз"):
        step()


def test_pipeline_step_when_journal_write_fails_on_failure_path_then_write_failure_is_logged(
    runs_path: Path,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_append(_record: dict[str, object]) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr("varta.core.pipeline._append_run", _broken_append)

    @pipeline_step("silver")
    def step() -> None:
        raise PipelineError("порожній зріз")

    with structlog.testing.capture_logs() as logs, pytest.raises(PipelineError):
        step()

    assert [entry["event"] for entry in logs] == [
        "pipeline_step.start",
        "pipeline_step.failed",
        "pipeline_step.journal_write_failed",
    ]


def test_pipeline_step_when_journal_write_fails_on_success_path_then_os_error_propagates(
    runs_path: Path,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_append(_record: dict[str, object]) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr("varta.core.pipeline._append_run", _broken_append)

    @pipeline_step("silver")
    def step() -> None:
        return None

    with pytest.raises(OSError, match="read-only file system"):
        step()


def test_pipeline_step_when_meta_dir_is_missing_then_it_is_created(runs_path: Path) -> None:
    assert not runs_path.parent.exists()

    @pipeline_step("bronze")
    def step() -> None:
        return None

    step()

    assert runs_path.parent.is_dir()
