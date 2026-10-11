set dotenv-load := true
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

npm_command := if os() == "windows" { "npm.cmd" } else { "npm" }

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

public-check:
    uv run python -m tools.check_public_export

sanitize-fixtures:
    uv run python -m tools.fixture_privacy

check: lint test cov-domain public-check

# ── База даних ──────────────────────────────────────────────────────────────
migrate:
    uv run alembic upgrade head

migration name:
    uv run alembic revision --autogenerate -m "{{name}}"

db-dump:
    uv run varta db dump

er:
    uv run varta db er-diagram

read-plans:
    uv run varta db read-plans --analyze

# ── Вхідні дані ─────────────────────────────────────────────────────────────

provenance:
    python tools/provenance.py

samples:
    uv run python -m tools.samples --rows 50000

external:
    uv run varta data check-external

fixtures:
    uv run python -m tools.fixtures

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

indicators-v2:
    uv run varta etl indicators --feature-set-version v2

indicators-v3:
    uv run varta etl indicators --feature-set-version v3

indicators-v4:
    uv run varta etl indicators --feature-set-version v4

freeze-scorer:
    uv run varta etl freeze-scorer

score *args:
    uv run varta etl score {{args}}

score-final:
    uv run varta etl score --confirm-reused-test

evaluate-protocol:
    uv run varta etl evaluate-protocol

evaluate-protocol-final:
    uv run varta etl evaluate-protocol --feature-set-version v3 --confirm-reused-test

model-development:
    uv run varta etl model-development --feature-set-version v3

# Кандидати області підтримки лише на dev-фолдах; reused_2025 - окремий одноразовий прапорець
develop-support *args:
    uv run varta model develop-support {{args}}

# Заморожування обраного кандидата в окремий артефакт; артефакти замороженого комплекту не чіпає
freeze-support:
    uv run varta model freeze-support

# Скорування сукупності моделлю області підтримки в окремий gold-каталог і маніфест для продуктових вітрин
score-support:
    uv run varta model score-support

# Продуктові вітрини моделі області підтримки; межі суми беруться з її артефакту
product-views-support memory_mb="1024":
    uv run varta model product-views-support --memory-limit-mb {{memory_mb}}

auc-ceiling:
    uv run varta analysis auc-ceiling

gold:
    uv run varta etl gold --plan accepted

load:
    uv run varta etl load

product-views memory_mb="1024":
    uv run varta etl product-views --memory-limit-mb {{memory_mb}}

dimensions:
    uv run varta etl dimensions

load-product directory:
    uv run varta etl load-product "{{directory}}"

indicator-watchlist base refresh_manifest memory_mb="4096":
    uv run varta etl indicator-watchlist "{{base}}" --score-refresh-manifest "{{refresh_manifest}}" --memory-limit-mb {{memory_mb}}

load-watchlist directory:
    uv run varta etl load-watchlist "{{directory}}"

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

bunching:
    uv run varta analysis bunching

splitting:
    uv run varta analysis splitting

concentration:
    uv run varta analysis concentration

regime-break:
    uv run varta analysis regime-break

price-feasibility:
    uv run varta analysis price-feasibility

price-feasibility-benchmark:
    uv run varta analysis price-feasibility --plan benchmark

external-validity:
    uv run varta analysis external-validity

injection:
    uv run varta analysis injection

robustness:
    uv run varta analysis robustness

top-k-acceptance directory *args:
    uv run varta analysis top-k-acceptance "{{directory}}" {{args}}

manual-review-export:
    uv run varta analysis manual-review-export

manual-review-reenrich:
    uv run varta analysis manual-review-reenrich

manual-review-score:
    uv run varta analysis manual-review-score

benchmark:
    uv run --group bench varta analysis benchmark --rows 1000000 --repeats 3

benchmark-pilot:
    uv run --group bench varta analysis benchmark --rows 100 --repeats 1

baseline-comparison:
    uv run varta analysis baseline-comparison

metrics:
    uv run varta analysis metrics

figures:
    uv run varta viz figures --dpi 300

tables:
    uv run varta viz tables

final-manifest:
    uv run varta analysis final-manifest

final-analysis-after-protocol: bunching splitting concentration regime-break population coverage verify price-feasibility profile injection external-validity robustness figures

final-analysis: evaluate-protocol-final final-analysis-after-protocol

final-run: score-final gold final-analysis

# ── Застосунок ──────────────────────────────────────────────────────────────
api:
    uv run uvicorn varta.api.app:create_app --factory --reload --no-access-log --port 8000

ui:
    {{npm_command}} --prefix src/ui run dev

ui-check:
    {{npm_command}} --prefix src/ui run check

ui-test-e2e:
    {{npm_command}} --prefix src/ui run build
    {{npm_command}} --prefix src/ui run test:e2e

openapi:
    uv run varta api export-openapi
    {{npm_command}} --prefix src/ui run gen:client

# ── Реліз  ──────────────────────────────────────────────────────────────────
prod_compose := "bash docker/scripts/compose.sh"

release-build:
    {{prod_compose}} build api web

deploy *args:
    bash docker/scripts/deploy.sh {{args}}

smoke url *args:
    uv run python -m tools.deployed_smoke {{url}} {{args}}

schedule action:
    bash docker/scripts/aws-schedule.sh {{action}}

backup-private:
    bash docker/scripts/backup-private.sh

restore-private-check dump:
    bash docker/scripts/verify-restore-private.sh {{dump}}
