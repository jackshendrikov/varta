import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "docker" / "scripts"
_FAKE_DOCKER = """#!/usr/bin/env bash
if [[ -n "${FAKE_DOCKER_FAIL:-}" ]]; then exit 1; fi
printf 'pgdump-bytes'
"""
_FAKE_AWS_BACKUP = """#!/usr/bin/env bash
echo "$*" >> "$AWS_LOG"
exit "${FAKE_AWS_EXIT:-0}"
"""
_FAKE_AWS_SCHEDULER = """#!/usr/bin/env bash
echo "$*" >> "$AWS_LOG"
if [[ "$1 $2" == "scheduler get-schedule" ]]; then
  name=""; query=""
  while [[ $# -gt 0 ]]; do
    case "$1" in --name) name="$2"; shift ;; --query) query="$2"; shift ;; esac
    shift
  done
  cat "$FIXTURES/$name/$query"
  exit $?
fi
if [[ "$1 $2" == "scheduler update-schedule" ]]; then exit "${FAKE_UPDATE_EXIT:-0}"; fi
exit 9
"""
_TARGETS = {
    "varta-start": '{"Arn":"arn:aws:scheduler:::aws-sdk:ec2:startInstances","RoleArn":"arn:role","Input":"{}"}',
    "varta-stop": '{"Arn":"arn:aws:scheduler:::aws-sdk:ec2:stopInstances","RoleArn":"arn:role","Input":"{}"}',
}
_EXPRESSIONS = {"varta-start": "cron(0 8 * * ? *)", "varta-stop": "cron(0 22 * * ? *)"}


def _bash() -> str:
    """На Windows `bash` у PATH може бути WSL, що не успадковує середовище; береться bash із Git for Windows."""
    git = shutil.which("git")
    if os.name == "nt" and git:
        candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    return shutil.which("bash") or "bash"


def _executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _run(script: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [_bash(), script, *args],  # noqa: S607
        cwd=_SCRIPTS,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@pytest.fixture
def bin_dir(tmp_path: Path) -> Path:
    path = tmp_path / "bin"
    path.mkdir()
    return path


@pytest.fixture
def base_env(tmp_path: Path, bin_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["AWS_LOG"] = (tmp_path / "aws.log").as_posix()
    return env


def _aws_calls(env: dict[str, str]) -> list[str]:
    log = Path(env["AWS_LOG"])
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


@pytest.fixture
def backup_env(tmp_path: Path, bin_dir: Path, base_env: dict[str, str]) -> dict[str, str]:
    _executable(bin_dir / "docker", _FAKE_DOCKER)
    _executable(bin_dir / "aws", _FAKE_AWS_BACKUP)
    backups = tmp_path / "backups"
    base_env["BACKUP_DIR"] = backups.as_posix()
    base_env["ENV_FILE"] = (tmp_path / ".env.prod").as_posix()
    _write_env(tmp_path, "BACKUP_BUCKET=")
    return base_env


def _write_env(tmp_path: Path, *lines: str) -> None:
    (tmp_path / ".env.prod").write_text("POSTGRES_DB=varta\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _dumps(env: dict[str, str]) -> list[Path]:
    return sorted(Path(env["BACKUP_DIR"]).glob("private-*.dump"))


def test_backup_when_bucket_empty_then_dump_and_checksum_stay_local(tmp_path: Path, backup_env: dict[str, str]) -> None:
    result = _run("backup-private.sh", [], backup_env)

    dumps = _dumps(backup_env)
    assert result.returncode == 0, result.stderr
    assert len(dumps) == 1
    assert dumps[0].read_bytes() == b"pgdump-bytes"
    assert dumps[0].with_name(dumps[0].name + ".sha256").exists()
    assert _aws_calls(backup_env) == []


def test_backup_when_s3_bucket_set_then_dump_and_checksum_uploaded_separately(
    tmp_path: Path, backup_env: dict[str, str]
) -> None:
    _write_env(tmp_path, "BACKUP_BUCKET=s3://varta-backups-test/private")

    result = _run("backup-private.sh", [], backup_env)

    calls = _aws_calls(backup_env)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert all(call.startswith("s3 cp ") and call.endswith(" s3://varta-backups-test/private/") for call in calls)
    assert ".dump " in calls[0] and ".sha256 " in calls[1]
    assert not any("gcloud" in call for call in calls)


@pytest.mark.parametrize("bucket", ["gs://varta-backups/private", "varta-backups", "https://example.test/b"])
def test_backup_when_bucket_not_s3_uri_then_rejected_before_dump(
    tmp_path: Path, backup_env: dict[str, str], bucket: str
) -> None:
    _write_env(tmp_path, f"BACKUP_BUCKET={bucket}")

    result = _run("backup-private.sh", [], backup_env)

    assert result.returncode != 0
    assert "s3://" in result.stderr
    assert _dumps(backup_env) == []
    assert _aws_calls(backup_env) == []


def test_backup_when_upload_fails_then_exit_nonzero_and_local_dump_kept(
    tmp_path: Path, backup_env: dict[str, str]
) -> None:
    _write_env(tmp_path, "BACKUP_BUCKET=s3://varta-backups-test/private")
    backup_env["FAKE_AWS_EXIT"] = "1"

    result = _run("backup-private.sh", [], backup_env)

    assert result.returncode != 0
    assert len(_dumps(backup_env)) == 1


def test_backup_when_dump_fails_then_no_complete_dump_and_no_upload(tmp_path: Path, backup_env: dict[str, str]) -> None:
    _write_env(tmp_path, "BACKUP_BUCKET=s3://varta-backups-test/private")
    backup_env["FAKE_DOCKER_FAIL"] = "1"

    result = _run("backup-private.sh", [], backup_env)

    assert result.returncode != 0
    assert _dumps(backup_env) == []
    assert _aws_calls(backup_env) == []


def test_backup_when_old_copies_exist_then_only_expired_removed(tmp_path: Path, backup_env: dict[str, str]) -> None:
    backups = Path(backup_env["BACKUP_DIR"])
    backups.mkdir()
    old = backups / "private-20200101T000000Z.dump"
    fresh = backups / "private-20990101T000000Z.dump"
    old.write_bytes(b"x")
    fresh.write_bytes(b"x")
    month_ago = time.time() - 30 * 86400
    os.utime(old, (month_ago, month_ago))

    result = _run("backup-private.sh", [], backup_env)

    assert result.returncode == 0, result.stderr
    assert not old.exists()
    assert fresh.exists()


@pytest.fixture
def scheduler_env(tmp_path: Path, bin_dir: Path, base_env: dict[str, str]) -> dict[str, str]:
    _executable(bin_dir / "aws", _FAKE_AWS_SCHEDULER)
    fixtures = tmp_path / "fixtures"
    for name in _TARGETS:
        _schedule_fixture(fixtures / name, name, state="ENABLED")
    base_env["FIXTURES"] = fixtures.as_posix()
    return base_env


def _schedule_fixture(directory: Path, name: str, *, state: str, description: str = "None") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    values = {
        "State": state,
        "ScheduleExpression": _EXPRESSIONS[name],
        "ScheduleExpressionTimezone": "Europe/Kyiv",
        "FlexibleTimeWindow": '{"Mode":"OFF"}',
        "Target": _TARGETS[name],
        "Description": description,
        "GroupName": "default",
        "StartDate": "None",
        "EndDate": "None",
        "ActionAfterCompletion": "NONE",
        "KmsKeyArn": "None",
    }
    for query, value in values.items():
        (directory / query).write_text(value + "\n", encoding="utf-8", newline="\n")


def _updates(env: dict[str, str]) -> list[str]:
    return [call for call in _aws_calls(env) if call.startswith("scheduler update-schedule")]


def test_schedule_when_off_then_both_schedules_disabled_with_other_fields_preserved(
    scheduler_env: dict[str, str],
) -> None:
    result = _run("aws-schedule.sh", ["off"], scheduler_env)

    updates = _updates(scheduler_env)
    assert result.returncode == 0, result.stderr
    assert len(updates) == 2
    for call, name in zip(sorted(updates), ("varta-start", "varta-stop"), strict=True):
        assert f"--name {name}" in call
        assert "--state DISABLED" in call
        assert "--region eu-north-1" in call
        assert f"--schedule-expression {_EXPRESSIONS[name]}" in call
        assert "--schedule-expression-timezone Europe/Kyiv" in call
        assert f"--target {_TARGETS[name]}" in call
        assert '--flexible-time-window {"Mode":"OFF"}' in call
        assert "--description" not in call
        assert "--action-after-completion NONE" in call
        assert "--kms-key-arn" not in call


def test_schedule_when_on_then_both_schedules_enabled(tmp_path: Path, scheduler_env: dict[str, str]) -> None:
    for name in _TARGETS:
        _schedule_fixture(tmp_path / "fixtures" / name, name, state="DISABLED", description="Daily start")

    result = _run("aws-schedule.sh", ["on"], scheduler_env)

    updates = _updates(scheduler_env)
    assert result.returncode == 0, result.stderr
    assert len(updates) == 2
    assert all("--state ENABLED" in call and "--description Daily start" in call for call in updates)


def test_schedule_when_already_in_requested_state_then_no_update_issued(scheduler_env: dict[str, str]) -> None:
    result = _run("aws-schedule.sh", ["on"], scheduler_env)

    assert result.returncode == 0, result.stderr
    assert _updates(scheduler_env) == []


def test_schedule_when_status_then_states_printed_and_nothing_modified(scheduler_env: dict[str, str]) -> None:
    result = _run("aws-schedule.sh", ["status"], scheduler_env)

    assert result.returncode == 0, result.stderr
    assert "varta-start ENABLED" in result.stdout
    assert "varta-stop ENABLED" in result.stdout
    assert _updates(scheduler_env) == []


@pytest.mark.parametrize("args", [[], ["restart"], ["ON"], ["on", "off"], ["--state", "on"]])
def test_schedule_when_argument_invalid_then_usage_error_and_aws_untouched(
    scheduler_env: dict[str, str], args: list[str]
) -> None:
    result = _run("aws-schedule.sh", args, scheduler_env)

    assert result.returncode == 2
    assert "on|off|status" in result.stderr
    assert _aws_calls(scheduler_env) == []


def test_schedule_when_one_schedule_unreadable_then_nothing_updated(
    tmp_path: Path, scheduler_env: dict[str, str]
) -> None:
    (tmp_path / "fixtures" / "varta-stop" / "State").unlink()

    result = _run("aws-schedule.sh", ["off"], scheduler_env)

    assert result.returncode != 0
    assert _updates(scheduler_env) == []


def test_schedule_when_update_rejected_then_exit_nonzero(scheduler_env: dict[str, str]) -> None:
    scheduler_env["FAKE_UPDATE_EXIT"] = "254"

    result = _run("aws-schedule.sh", ["off"], scheduler_env)

    assert result.returncode != 0
