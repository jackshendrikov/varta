import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import structlog

from varta.core.config import get_settings
from varta.core.logger import (
    HANDLER_NAME,
    MASK,
    SENSITIVE_KEYS,
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    mask_sensitive,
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


def test_mask_sensitive_when_event_has_sensitive_key_then_value_is_masked() -> None:
    event_dict = {"event": "tender_processed", "rnokpp": "1234567890"}

    result = mask_sensitive(None, "info", event_dict)

    assert result["rnokpp"] == MASK
    assert "1234567890" not in str(result)


def test_mask_sensitive_when_sensitive_key_is_nested_then_value_is_masked() -> None:
    event_dict = {"event": "award", "supplier": {"edrpou": "00131305", "pib": "Іваненко Іван Іванович"}}

    result = mask_sensitive(None, "info", event_dict)

    assert result["supplier"] == {"edrpou": MASK, "pib": MASK}


def test_mask_sensitive_when_nested_dict_given_then_caller_object_is_not_mutated() -> None:
    supplier = {"pib": "Іваненко Іван Іванович", "tender_id": "abc123"}
    event_dict = {"event": "award", "supplier": supplier}

    result = mask_sensitive(None, "info", event_dict)

    assert supplier == {"pib": "Іваненко Іван Іванович", "tender_id": "abc123"}
    assert result["supplier"] == {"pib": MASK, "tender_id": "abc123"}


def test_mask_sensitive_when_sensitive_key_is_inside_list_then_value_is_masked() -> None:
    event_dict = {"event": "award", "bidders": [{"full_name": "Петро", "rnokpp": "3298765432"}]}

    result = mask_sensitive(None, "info", event_dict)

    assert result["bidders"] == [{"full_name": MASK, "rnokpp": MASK}]
    assert "3298765432" not in str(result)


def test_mask_sensitive_when_sensitive_key_is_inside_tuple_then_value_is_masked() -> None:
    event_dict = {"event": "award", "lots": ({"items": [{"pib": "Петро"}]},)}

    result = mask_sensitive(None, "info", event_dict)

    assert result["lots"] == ({"items": [{"pib": MASK}]},)


def test_mask_sensitive_when_value_is_dataclass_then_sensitive_fields_are_masked() -> None:
    @dataclass
    class Supplier:
        edrpou: str
        title: str

    event_dict = {"event": "award", "supplier": Supplier(edrpou="00131305", title="ТОВ Ромашка")}

    result = mask_sensitive(None, "info", event_dict)

    assert result["supplier"] == {"edrpou": MASK, "title": "ТОВ Ромашка"}
    assert "00131305" not in str(result)


def test_mask_sensitive_when_set_contains_records_then_members_are_masked() -> None:
    @dataclass(frozen=True)
    class Ref:
        rnokpp: str

    event_dict = {"event": "award", "refs": frozenset({Ref("3298765432"), Ref("1234567890")})}

    result = mask_sensitive(None, "info", event_dict)

    assert result["refs"] == [{"rnokpp": MASK}, {"rnokpp": MASK}]
    assert "3298765432" not in str(result)


def test_mask_sensitive_when_list_given_then_caller_list_is_not_mutated() -> None:
    bidders = [{"rnokpp": "3298765432"}]
    event_dict = {"event": "award", "bidders": bidders}

    result = mask_sensitive(None, "info", event_dict)

    assert bidders == [{"rnokpp": "3298765432"}]
    assert result["bidders"] == [{"rnokpp": MASK}]


def test_mask_sensitive_when_key_is_ordinary_then_event_is_unchanged() -> None:
    event_dict = {"event": "tender_processed", "tender_id": "abc123", "amount_kop": 12345600}

    result = mask_sensitive(None, "info", event_dict)

    assert result == {"event": "tender_processed", "tender_id": "abc123", "amount_kop": 12345600}


def test_mask_sensitive_when_key_case_differs_then_value_is_masked() -> None:
    event_dict = {"event": "award", "RNOKPP": "1234567890"}

    result = mask_sensitive(None, "info", event_dict)

    assert result["RNOKPP"] == MASK


_EXPECTED_SENSITIVE_KEYS = [
    "rnokpp",
    "ipn",
    "inn",
    "tax_number",
    "tax_id",
    "passport",
    "passport_number",
    "pib",
    "full_name",
    "first_name",
    "last_name",
    "patronymic",
    "edrpou",
    "edrpou_code",
    "identifier",
    "id_code",
    "supplier_id",
    "bidder_id",
    "buyer_id",
    "procuring_entity_id",
    "password",
    "secret",
    "token",
    "api_key",
    "email",
    "e_mail",
    "telephone",
    "phone",
    "fax",
    "contactpoint",
    "contact_point",
]


def test_sensitive_keys_registry_matches_the_documented_list() -> None:
    assert frozenset(_EXPECTED_SENSITIVE_KEYS) == SENSITIVE_KEYS


@pytest.mark.parametrize("key", _EXPECTED_SENSITIVE_KEYS)
def test_mask_sensitive_when_key_is_in_registry_then_value_is_masked(key: str) -> None:
    event_dict = {"event": "award", key: "секрет"}

    result = mask_sensitive(None, "info", event_dict)

    assert result[key] == MASK
    assert "секрет" not in str(result)


@pytest.mark.parametrize(
    "key",
    [
        "edrpou",
        "edrpou_code",
        "identifier",
        "id_code",
        "tax_id",
        "supplier_id",
        "bidder_id",
        "buyer_id",
        "procuring_entity_id",
    ],
)
def test_mask_sensitive_when_key_is_organisation_identifier_then_value_is_masked(key: str) -> None:
    event_dict = {"event": "award", key: "00131305"}

    result = mask_sensitive(None, "info", event_dict)

    assert result[key] == MASK


@pytest.mark.parametrize("key", ["password", "secret", "token", "api_key"])
def test_mask_sensitive_when_key_is_credential_then_value_is_masked(key: str) -> None:
    event_dict = {"event": "db_connect", key: "change_me"}

    result = mask_sensitive(None, "info", event_dict)

    assert result[key] == MASK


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


def test_configure_logging_when_handler_was_removed_but_structlog_kept_then_handler_is_reinstalled(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    root = logging.getLogger()
    installed = logging.getHandlerByName(HANDLER_NAME)
    assert installed is not None
    root.removeHandler(installed)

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


def test_configure_logging_when_sensitive_field_logged_then_value_absent_from_record(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()

    message = _emit(capsys, rnokpp="1234567890", tender_id="abc123")

    assert "1234567890" not in message
    assert json.loads(message)["rnokpp"] == MASK
    assert json.loads(message)["tender_id"] == "abc123"


def test_configure_logging_when_nested_field_logged_then_caller_object_is_not_mutated(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    supplier = {"pib": "Іваненко Іван Іванович", "edrpou": "00131305", "amount_kop": 12345600}

    message = _emit(capsys, supplier=supplier)

    assert supplier == {"pib": "Іваненко Іван Іванович", "edrpou": "00131305", "amount_kop": 12345600}
    assert json.loads(message)["supplier"] == {"pib": MASK, "edrpou": MASK, "amount_kop": 12345600}


def test_configure_logging_when_list_of_records_logged_then_values_are_masked(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bidders = [{"full_name": "Петро", "rnokpp": "3298765432"}]

    message = _emit(capsys, bidders=bidders)

    assert json.loads(message)["bidders"] == [{"full_name": MASK, "rnokpp": MASK}]
    assert bidders == [{"full_name": "Петро", "rnokpp": "3298765432"}]


def test_configure_logging_when_stdlib_logger_used_then_record_is_json_with_correlation_id(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bind_correlation_id("run-2025-08-30")

    logging.getLogger("httpx").info("HTTP Request: GET https://x?edrpou=3012345678")

    record = json.loads(_lines(capsys)[-1])
    assert record["event"] == "HTTP Request: GET https://x?edrpou=3012345678"
    assert record["level"] == "info"
    assert record["correlation_id"] == "run-2025-08-30"
    assert record["timestamp"].endswith("Z")


def test_configure_logging_when_stdlib_record_has_sensitive_extra_then_value_is_masked(
    configured_logging: None,  # noqa: ARG001
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()

    logging.getLogger("sqlalchemy.engine").info("connect", extra={"rnokpp": "3298765432"})

    line = _lines(capsys)[-1]
    assert "3298765432" not in line
    assert json.loads(line)["rnokpp"] == MASK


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
