set dotenv-load := true
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list --unsorted

# ── Середовище ──────────────────────────────────────────────────────────────
bootstrap:
    python tools/bootstrap.py

setup:
    uv sync --all-groups
    uv run pre-commit install

up:
    docker compose up -d --wait

down:
    docker compose down

ps:
    docker compose ps

logs:
    docker compose logs -f postgres

# ── Якість коду ─────────────────────────────────────────────────────────────
fmt:
    uv run ruff format src tests tools
    uv run ruff check --fix src tests tools

lint:
    uv run ruff format --check src tests tools
    uv run ruff check src tests tools
    uv run mypy src

test:
    uv run pytest tests/unit tests/architecture tests/contract -q

test-int:
    uv run pytest tests/integration -q -m integration

cov-domain:
    uv run pytest tests/unit --cov=src/varta/domain --cov-report=term-missing --cov-fail-under=90 -q

check: lint test cov-domain

# ── База даних ──────────────────────────────────────────────────────────────
migrate:
    uv run alembic upgrade head

migration name:
    uv run alembic revision --autogenerate -m "{{name}}"

db-dump:
    uv run varta db dump

er:
    uv run varta db er-diagram

# ── Вхідні дані ─────────────────────────────────────────────────────────────

provenance:
    python tools/provenance.py

samples:
    python tools/samples.py --rows 50000

external:
    uv run varta data check-external

fixtures:
    uv run python tools/fixtures.py

# ── Збір із API ─────────────────────────────────────────────────────────────
sampling:
    uv run varta crawl plan-verification

crawl-verify:
    uv run varta crawl run --plan verification

scope:
    uv run varta crawl plan-enrichment

crawl-enrich:
    uv run varta crawl run --plan enrichment

scope-full:
    uv run varta crawl plan-enrichment --full

crawl-enrich-full workers="200" rps="100":
    uv run varta crawl run --plan enrichment_full --workers {{workers}} --rps {{rps}}

plan-benchmark:
    uv run varta crawl plan-benchmark

crawl-benchmark:
    uv run varta crawl run --plan benchmark

crawl-status:
    uv run varta crawl status

census:
    uv run varta crawl census

census-gap frame="data/bronze/tenders.parquet":
    uv run varta crawl census --frame {{frame}}

audit:
    uv run varta crawl audit

audit-labels:
    uv run varta crawl audit-details

crawl-audit-history:
    uv run varta crawl audit-history

# ── Конвеєр ─────────────────────────────────────────────────────────────────
bronze:
    uv run varta etl bronze

parse:
    uv run varta etl parse

parse-benchmark:
    uv run varta etl parse --plan benchmark

silver:
    uv run varta etl silver --plan accepted

silver-snapshot snapshot:
    uv run varta etl silver --plan accepted --snapshot {{snapshot}}

indicators:
    uv run varta etl indicators

freeze-scorer:
    uv run varta etl freeze-scorer

score *args:
    uv run varta etl score {{args}}

evaluate-protocol:
    uv run varta etl evaluate-protocol

model-development:
    uv run varta etl model-development --feature-set-version v3

auc-ceiling:
    uv run varta analysis auc-ceiling

gold:
    uv run varta etl gold --plan accepted

load:
    uv run varta etl load

all: bronze silver indicators score gold load metrics figures tables

# ── Аналіз і артефакти дисертації ───────────────────────────────────────────
profile:
    uv run varta analysis profile

verify:
    uv run varta analysis verify

coverage:
    uv run varta analysis coverage

population:
    uv run varta analysis population

regime-break:
    uv run varta analysis regime-break

price-feasibility:
    uv run varta analysis price-feasibility

price-feasibility-benchmark:
    uv run varta analysis price-feasibility --plan benchmark

external-validity:
    uv run varta analysis external-validity

benchmark:
    uv run varta analysis benchmark --rows 1000000

metrics:
    uv run varta analysis metrics

figures:
    uv run varta viz figures --dpi 300

tables:
    uv run varta viz tables

# ── Застосунок ──────────────────────────────────────────────────────────────
api:
    uv run uvicorn varta.api.app:create_app --factory --reload --port 8000

ui:
    cd src/ui && npm start

openapi:
    uv run varta api export-openapi
    cd src/ui && npm run gen:client
