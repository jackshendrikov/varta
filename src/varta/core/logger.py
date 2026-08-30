import dataclasses
import logging
import sys
from collections.abc import Mapping
from contextvars import ContextVar

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

from varta.core.config import LogFormat, get_settings

correlation_id: ContextVar[str] = ContextVar("correlation_id", default="")

MASK = "***"
HANDLER_NAME = "varta"

# РНОКПП, паспортні дані ПІБ фізосіб та інші чутливі дані у логи не потрапляють
SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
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
    }
)


def bind_correlation_id(value: str) -> None:
    correlation_id.set(value)


def clear_correlation_id() -> None:
    correlation_id.set("")


def add_correlation_id(_logger: WrappedLogger, _method_name: str, event_dict: EventDict) -> EventDict:
    value = correlation_id.get()
    if value:
        event_dict["correlation_id"] = value
    return event_dict


def mask_sensitive(_logger: WrappedLogger, _method_name: str, event_dict: EventDict) -> EventDict:
    return {key: MASK if key.lower() in SENSITIVE_KEYS else _masked(value) for key, value in event_dict.items()}


def _root_handler() -> logging.Handler | None:
    return next((h for h in logging.getLogger().handlers if h.name == HANDLER_NAME), None)


def configure_logging() -> None:
    if structlog.is_configured() and _root_handler() is not None:
        return
    settings = get_settings()
    level = logging.getLevelNamesMapping()[settings.log_level]
    shared = _shared_processors()
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[structlog.stdlib.ExtraAdder(), *shared],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            _renderer(settings.log_format),
        ],
    )
    root = logging.getLogger()
    installed = _root_handler()
    if installed is not None:
        root.removeHandler(installed)
    handler = logging.StreamHandler(sys.stdout)
    handler.name = HANDLER_NAME
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(level)
    structlog.configure(
        processors=[
            structlog.processors.StackInfoRenderer(),
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def _shared_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        add_correlation_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,
        mask_sensitive,
    ]


def _renderer(log_format: LogFormat) -> Processor:
    if log_format == "json":
        return structlog.processors.JSONRenderer()
    return structlog.dev.ConsoleRenderer()


def _masked(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: MASK if str(key).lower() in SENSITIVE_KEYS else _masked(item) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: MASK if field.name.lower() in SENSITIVE_KEYS else _masked(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_masked(item) for item in value), key=repr)
    if isinstance(value, tuple):
        return tuple(_masked(item) for item in value)
    if isinstance(value, list):
        return [_masked(item) for item in value]
    return value
