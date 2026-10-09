FROM ghcr.io/astral-sh/uv:0.8 AS uv

FROM python:3.13-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN groupadd --system --gid 10001 varta && useradd --system --uid 10001 --gid varta --no-create-home varta
WORKDIR /app
COPY --from=build --chown=varta:varta /app/.venv ./.venv
COPY --chown=varta:varta alembic.ini ./alembic.ini
COPY --chown=varta:varta alembic ./alembic
USER varta
EXPOSE 8000
CMD ["uvicorn", "varta.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--no-access-log", "--proxy-headers"]
