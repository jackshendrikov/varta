import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import structlog

from varta.core.config import get_settings
from varta.core.logger import (
    HANDLER_NAME,
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
)


def _reset_logging() -> None:
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()
    clear_correlation_id()
    installed = logging.getHandlerByName(HANDLER_NAME)
    if installed is not None:
        logging.getLogger().removeHandler(installed)


@pytest.fixture
def configured_logging(
    env_from_example: dict[str, str],  # noqa: ARG001
) -> Iterator[None]:
    root_level = logging.getLogger().level
    _reset_logging()
    yield
    _reset_logging()
    logging.getLogger().setLevel(root_level)


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line.strip()]


def _emit(capsys: pytest.CaptureFixture[str], **fields: Any) -> str:
    structlog.get_logger("varta.test").info("tender_processed", **fields)
    lines = _lines(capsys)
    return lines[-1] if lines else ""


def test_configure_logging_when_format_is_json_then_record_is_valid_json(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()

    message = _emit(capsys, tender_id="abc123")

    record = json.loads(message)
    assert record["event"] == "tender_processed"
    assert record["level"] == "info"
    assert record["tender_id"] == "abc123"
    assert set(record) == {"event", "level", "tender_id", "timestamp"}


def test_configure_logging_when_format_is_json_then_timestamp_is_utc_iso(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    before = datetime.now(UTC)

    message = _emit(capsys, tender_id="abc123")

    timestamp = json.loads(message)["timestamp"]
    assert timestamp.endswith("Z")
    assert timedelta(0) <= datetime.fromisoformat(timestamp) - before < timedelta(seconds=5)


def test_configure_logging_when_format_is_console_then_record_is_not_json(
    configured_logging: None,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LOG_FORMAT", "console")
    get_settings.cache_clear()
    configure_logging()

    message = _emit(capsys, tender_id="abc123")

    assert "tender_processed" in message
    with pytest.raises(json.JSONDecodeError):
        json.loads(message)


def test_configure_logging_when_level_is_above_event_then_record_is_dropped(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Без configure_logging structlog друкує будь-який рівень: на порожній конфігурації тест червоніє
    configure_logging()

    structlog.get_logger("varta.test").debug("tender_processed", tender_id="abc123")

    assert _lines(capsys) == []


def test_configure_logging_when_level_allows_event_then_exactly_one_line_is_written(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()

    structlog.get_logger("varta.test").warning("tender_processed", tender_id="abc123")

    lines = _lines(capsys)
    assert len(lines) == 1
    assert json.loads(lines[0])["level"] == "warning"


def test_configure_logging_when_called_twice_then_configuration_is_not_replaced(
    configured_logging: None,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_logging()
    first = structlog.get_config()["processors"]

    monkeypatch.setenv("LOG_FORMAT", "console")
    get_settings.cache_clear()
    configure_logging()

    assert structlog.get_config()["processors"] is first


def test_configure_logging_when_structlog_was_reset_then_handler_is_not_duplicated(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    structlog.reset_defaults()
    configure_logging()

    structlog.get_logger("varta.test").warning("tender_processed")

    assert len(_lines(capsys)) == 1


def test_bind_correlation_id_when_bound_then_record_carries_it(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bind_correlation_id("run-2025-08-30")

    message = _emit(capsys)

    assert json.loads(message)["correlation_id"] == "run-2025-08-30"


def test_clear_correlation_id_when_cleared_then_record_has_no_correlation_id(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bind_correlation_id("run-2025-08-30")
    clear_correlation_id()

    message = _emit(capsys)

    assert "correlation_id" not in json.loads(message)


def test_configure_logging_when_contextvars_bound_then_record_carries_them(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    structlog.contextvars.bind_contextvars(pipeline_step="silver")

    message = _emit(capsys)

    assert json.loads(message)["pipeline_step"] == "silver"


def test_configure_logging_when_stdlib_logger_used_then_record_is_json_with_correlation_id(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bind_correlation_id("run-2025-08-30")

    logging.getLogger("httpx").info("HTTP Request: GET https://api")

    record = json.loads(_lines(capsys)[-1])
    assert record["event"] == "HTTP Request: GET https://api"
    assert record["level"] == "info"
    assert record["correlation_id"] == "run-2025-08-30"
    assert record["timestamp"].endswith("Z")


def test_configure_logging_when_stdlib_record_has_exception_then_traceback_is_rendered(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()

    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("httpx").exception("request failed")

    record = json.loads(_lines(capsys)[-1])
    assert "ValueError: boom" in record["exception"]


def test_configure_logging_when_contextvars_bound_then_stdlib_record_carries_them(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    structlog.contextvars.bind_contextvars(pipeline_step="silver")

    logging.getLogger("alembic.runtime.migration").info("running upgrade")

    assert json.loads(_lines(capsys)[-1])["pipeline_step"] == "silver"
