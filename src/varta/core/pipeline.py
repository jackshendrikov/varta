import hashlib
import inspect
import json
import subprocess
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from functools import lru_cache, wraps
from pathlib import Path
from typing import Literal, ParamSpec, TypeVar

import structlog

from varta.core.config import Settings, get_settings
from varta.core.logger import bind_correlation_id, clear_correlation_id

P = ParamSpec("P")
R = TypeVar("R")

Status = Literal["ok", "failed"]

LOGGER_NAME = "varta.pipeline"

_SELF_PARAMS = frozenset({"self", "cls"})
_REPO_ROOT = Path(__file__).resolve().parents[3]
_GIT_TIMEOUT_S = 5.0  # Захист від зависання кроку, якщо git-процес заблокований


def pipeline_step(name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Декоратор кроку пайплайну, що записує рядок у data/meta/pipeline_runs.jsonl."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(func)

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            log = structlog.get_logger(LOGGER_NAME)
            run_id = uuid.uuid4().hex
            params = _params(signature, args, kwargs)
            bind_correlation_id(run_id)
            started_at = datetime.now(UTC)
            started_ticks = time.perf_counter()
            try:
                log.info("pipeline_step.start", step=name, run_id=run_id)
                try:
                    result = func(*args, **kwargs)
                # Провалений крок теж лишає рядок у журналі, тому виняток перехоплюється і прокидається далі
                except Exception as exc:
                    duration_s = time.perf_counter() - started_ticks
                    error = {"type": type(exc).__name__, "message": str(exc)}
                    record = _record(run_id, name, started_at, duration_s, "failed", params, error)
                    log.error(
                        "pipeline_step.failed",
                        step=name,
                        run_id=run_id,
                        error_type=error["type"],
                        duration_s=record["duration_s"],
                    )
                    # Збій запису журналу (будь-якого типу, не лише OSError) не має підміняти доменний виняток кроку
                    try:
                        _append_run(record)
                    except Exception:
                        log.error("pipeline_step.journal_write_failed", step=name, run_id=run_id)
                    raise
                duration_s = time.perf_counter() - started_ticks
                record = _record(run_id, name, started_at, duration_s, "ok", params, None)
                log.info("pipeline_step.finish", step=name, run_id=run_id, duration_s=record["duration_s"])
                _append_run(record)
            finally:
                clear_correlation_id()
            return result

        return wrapper

    return decorator


def git_state() -> tuple[str, bool, str]:
    """Стан репозиторію (git_sha, git_dirty, source_sha256) для кроків, що пишуть власні файли метрик."""
    return _git_state()


def _params(signature: inspect.Signature, args: tuple[object, ...], kwargs: dict[str, object]) -> dict[str, object]:
    """Повертає параметри виклику функції як словник без self/cls."""
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    values: dict[str, object] = dict(bound.arguments)
    first = next(iter(signature.parameters), None)
    if first in _SELF_PARAMS:
        values.pop(first, None)
    return values


def _record(
    run_id: str,
    step: str,
    started_at: datetime,
    duration_s: float,
    status: Status,
    params: dict[str, object],
    error: dict[str, str] | None,
) -> dict[str, object]:
    """Формує словник запису журналу виконання кроку пайплайну."""
    git_sha, git_dirty, source_sha256 = _git_state()
    return {
        "run_id": run_id,
        "step": step,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "duration_s": duration_s,
        "status": status,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "source_sha256": source_sha256,
        "params": params,
        "error": error,
    }


def _runs_path(settings: Settings) -> Path:
    """Повертає шлях до файлу pipeline_runs.jsonl у директорії даних."""
    return settings.paths.data_dir / "meta" / "pipeline_runs.jsonl"


def _append_run(record: dict[str, object]) -> None:
    """Дописує один JSONL-рядок у файл виконань пайплайну."""
    path = _runs_path(get_settings())
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=_json_default, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _json_default(value: object) -> object:
    """Серіалізує нестандартні типи для JSON: Enum, Decimal, Path, date, datetime, інші об'єкти."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal | Path | date | datetime):
        return str(value)
    # Адреса об'єкта в пам'яті різна на кожному прогоні, тому в журнал іде лише назва типу
    return f"<{type(value).__qualname__}>"


@lru_cache
def _git_state() -> tuple[str, bool, str]:
    """Повертає (git_sha, git_dirty, source_sha256) або ("", False, "") у разі недоступності git."""
    try:
        head = _git("rev-parse", "HEAD")
        if head.returncode != 0:
            return "", False, ""
        status = _git("status", "--porcelain")
    except (OSError, subprocess.TimeoutExpired):
        return "", False, ""
    if status.returncode != 0:
        return "", False, ""
    # Незакомічені зміни означають, що SHA не описує код, який реально виконувався
    return head.stdout.strip(), bool(status.stdout.strip()), _source_sha256()


_SOURCE_ROOTS = ("src", "sql", "config", "pyproject.toml", "uv.lock")


def _source_sha256(*, excluded: frozenset[str] = frozenset()) -> str:
    """Хеш робочого дерева коду й конфігів: sha256 над відсортованими (шлях, sha256 вмісту).

    На відміну від git_sha, реагує на незакомічені правки — саме тому не кешується поза _git_state,
    а рахується на кожен виклик git_state() (кеш там уже є на рівні lru_cache цілого кортежу).
    """
    try:
        listed = _git("ls-files", "--cached", "--others", "--exclude-standard", "--", *_SOURCE_ROOTS)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if listed.returncode != 0:
        return ""
    paths = sorted(line for line in listed.stdout.splitlines() if line.strip())
    digest = hashlib.sha256()
    for rel_path in paths:
        # Реєстр хешів виходів не керує обчисленнями; його оновлення не змінює код продюсера.
        if rel_path == "config/frozen_inputs_v1.json" or rel_path in excluded:
            continue
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        try:
            content = (_REPO_ROOT / rel_path).read_bytes()
        except OSError:
            # Видалення tracked-файлу теж мусить змінити відбиток робочого дерева.
            digest.update(b"<missing>\0")
            continue
        digest.update(hashlib.sha256(content).digest())
        digest.update(b"\0")
    return digest.hexdigest()


def compatibility_source_sha256() -> str:
    """Код перевіреного стану без самого документа атестації, щоб уникнути циклічного хешу."""
    return _source_sha256(excluded=frozenset({"config/thesis_evidence_v1.json"}))


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    """Виконує git-команду в корені репозиторію з тайм-аутом."""
    return subprocess.run(
        # Локальне -c діє лише на цей процес. На Windows шлях із кирилицею може бути перекодований
        # раніше за Git і точний safe.directory не збігатиметься; cwd усе одно жорстко заданий _REPO_ROOT.
        ["git", "-c", "safe.directory=*", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=_GIT_TIMEOUT_S,
    )
