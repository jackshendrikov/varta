import logging
import sys
from contextvars import ContextVar

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

from varta.core.config import LogFormat, get_settings

correlation_id: ContextVar[str] = ContextVar("correlation_id", default="")

HANDLER_NAME = "varta"


def bind_correlation_id(value: str) -> None:
    correlation_id.set(value)


def clear_correlation_id() -> None:
    correlation_id.set("")


def add_correlation_id(_logger: WrappedLogger, _method_name: str, event_dict: EventDict) -> EventDict:
    value = correlation_id.get()
    if value:
        event_dict["correlation_id"] = value
    return event_dict


def configure_logging() -> None:
    if structlog.is_configured():
        return
    settings = get_settings()
    level = logging.getLevelNamesMapping()[settings.log_level]
    shared = _shared_processors()
    formatter = structlog.stdlib.ProcessorFormatter(
        # Чужі записи (httpx, sqlalchemy, alembic) проходять той самий хвіст процесорів
        foreign_pre_chain=[structlog.stdlib.ExtraAdder(), *shared],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            _renderer(settings.log_format),
        ],
    )
    root = logging.getLogger()
    installed = logging.getHandlerByName(HANDLER_NAME)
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
    ]


def _renderer(log_format: LogFormat) -> Processor:
    if log_format == "json":
        return structlog.processors.JSONRenderer()
    return structlog.dev.ConsoleRenderer()
