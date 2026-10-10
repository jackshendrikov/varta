import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_COMPOSE = yaml.safe_load((_ROOT / "compose.prod.yml").read_text(encoding="utf-8"))
_SERVICES: dict[str, dict[str, Any]] = _COMPOSE["services"]
_FORBIDDEN_SERVICES = {"adminer", "mailpit"}


def test_prod_compose_when_inspected_then_no_service_publishes_ports() -> None:
    published = {name: spec["ports"] for name, spec in _SERVICES.items() if "ports" in spec}

    assert published == {}


def test_prod_compose_when_inspected_then_no_dev_tooling() -> None:
    assert _FORBIDDEN_SERVICES.isdisjoint(_SERVICES)


@pytest.mark.parametrize("name", sorted(_SERVICES))
def test_prod_compose_when_service_defined_then_unprivileged_and_read_only(name: str) -> None:
    spec = _SERVICES[name]

    assert "no-new-privileges:true" in spec["security_opt"]
    assert spec["cap_drop"] == ["ALL"]
    assert spec["read_only"] is True


@pytest.mark.parametrize("name", sorted(_SERVICES))
def test_prod_compose_when_image_declared_then_pinned_not_latest(name: str) -> None:
    image = _SERVICES[name]["image"]

    assert not image.endswith(":latest")
    assert ":" in image


def test_prod_compose_when_api_configured_then_environment_fixed_to_production() -> None:
    env = _SERVICES["api"]["environment"]

    assert env["API_ENVIRONMENT"] == "production"
    assert env["POSTGRES_USER"] == "varta_api"
    assert _SERVICES["migrate"]["environment"]["POSTGRES_USER"] == "varta_owner"


def test_prod_compose_when_secret_required_then_empty_value_rejected() -> None:
    env = _SERVICES["api"]["environment"]
    secrets = ["API_CURSOR_SECRET", "AUTH_SECRET", "AUTH_ORIGIN", "AUTH_SMTP_PASSWORD", "POSTGRES_PASSWORD"]

    assert all(re.search(r"\$\{[A-Z_]+:\?\}", env[key]) for key in secrets)


@pytest.mark.parametrize("service", ["api", "web"])
def test_dockerfile_when_copying_sources_then_no_tests_fixtures_or_data(service: str) -> None:
    text = (_ROOT / "docker" / service / "Dockerfile").read_text(encoding="utf-8")
    copied = " ".join(line for line in text.splitlines() if line.startswith("COPY"))

    assert not re.search(r"\b(tests|data|fixtures|reports|models)\b", copied)


def test_dockerignore_when_context_built_then_excludes_private_and_heavy_paths() -> None:
    entries = {
        line.strip() for line in (_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if line.strip()
    }

    assert {"data", "tests", "reports", "models", ".env", ".git", "**/node_modules"} <= entries


def test_caddyfile_when_serving_spa_then_api_routes_proxied_before_fallback() -> None:
    text = (_ROOT / "docker" / "web" / "Caddyfile").read_text(encoding="utf-8")

    assert text.index("@backend") < text.index("try_files {path} /index.html")
    assert "CF-Connecting-IP" in text
    assert "-Server" in text


@pytest.mark.parametrize("name", sorted(set(_SERVICES) - {"migrate"}))
def test_prod_compose_when_long_running_service_then_restarts_unless_stopped(name: str) -> None:
    assert _SERVICES[name]["restart"] == "unless-stopped"


def test_prod_compose_when_one_off_migrate_then_no_restart_policy() -> None:
    assert "restart" not in _SERVICES["migrate"]


@pytest.mark.parametrize(("name", "seconds"), [("postgres", 60), ("api", 30)])
def test_prod_compose_when_host_stopped_nightly_then_grace_period_covers_clean_shutdown(
    name: str, seconds: int
) -> None:
    assert _SERVICES[name]["stop_grace_period"] == f"{seconds}s"


def test_release_artifacts_when_scanned_then_no_gcp_tooling_left() -> None:
    paths = [
        *(_ROOT / "docker").rglob("*"),
        _ROOT / ".env.prod.example",
        _ROOT / "Justfile",
        _ROOT / "compose.prod.yml",
        _ROOT / ".github" / "workflows" / "ci.yml",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.is_file())

    assert "gcloud" not in text
    assert "gs://" not in text
