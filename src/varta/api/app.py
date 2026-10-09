import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from alembic.script import ScriptDirectory
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from varta import __version__
from varta.api.database import create_pool
from varta.api.errors import register_error_handlers
from varta.api.export import ExportLimits
from varta.api.middleware import RequestContextMiddleware, SafeErrorMiddleware
from varta.api.openapi import build_openapi
from varta.api.pagination import HmacCursorCodec
from varta.api.router import router
from varta.api.routes.auth import router as auth_router
from varta.api.routes.health import router as health_router
from varta.api.settings import ApiSettings
from varta.core.config import AuthSettings
from varta.core.exceptions import ConfigError
from varta.core.logger import configure_logging
from varta.repository.health import PostgresReadinessRepository
from varta.services.auth.mail import SmtpOtpMailer


def create_app(settings: ApiSettings | None = None, *, auth_settings: AuthSettings | None = None) -> FastAPI:
    """Збирає HTTP-застосунок без підключень до БД або запуску аналітики."""
    settings = settings or ApiSettings()
    auth_settings = auth_settings or AuthSettings()
    if (
        settings.environment == "production"
        and auth_settings.secret is not None
        and (not auth_settings.origin.startswith("https://") or auth_settings.smtp_security == "plain")
    ):
        raise ConfigError("Production-вхід потребує HTTPS origin та захищеного SMTP")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(log_level=settings.log_level, log_format=settings.log_format)
        logging.getLogger("uvicorn.access").disabled = True
        heads = frozenset(ScriptDirectory(str(settings.migrations_dir)).get_heads())
        pool = create_pool(settings)
        try:
            await pool.open()
            app.state.pool = pool
            app.state.readiness = PostgresReadinessRepository(pool, heads)
            yield
        finally:
            app.state.readiness = None
            app.state.pool = None
            await pool.close()

    development = settings.environment == "development"
    app = FastAPI(
        title="Varta",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if development else None,
        redoc_url=None,
        openapi_url="/openapi.json" if development else None,
    )
    app.state.readiness_timeout_s = settings.readiness_timeout_s
    app.state.auth_settings = auth_settings
    app.state.api_environment = settings.environment
    app.state.otp_mailer = SmtpOtpMailer(auth_settings)
    app.state.export_limits = ExportLimits(
        slots=settings.export_max_concurrent,
        max_rows=settings.export_max_rows,
        deadline_s=settings.export_deadline_s,
        retry_after_s=settings.export_retry_after_s,
    )
    app.state.cursor_codec = (
        HmacCursorCodec(settings.cursor_secret.get_secret_value().encode())
        if settings.cursor_secret is not None
        else None
    )
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(router)
    register_error_handlers(app)
    app.add_middleware(SafeErrorMiddleware)
    if development and settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Content-Type", "X-CSRF-Token", "Idempotency-Key", "If-Match"],
            expose_headers=["X-Correlation-ID", "Retry-After"],
        )
    app.add_middleware(RequestContextMiddleware)
    app.openapi_schema = build_openapi(app)
    return app
