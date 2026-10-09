import io
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

_ROOT = Path(__file__).resolve().parents[3]


def test_offline_upgrade_when_only_db_settings_present_then_sql_rendered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_cleared: dict[str, str]
) -> None:
    for key, value in {
        "POSTGRES_USER": "varta_owner",
        "POSTGRES_PASSWORD": "secret",
        "POSTGRES_DB": "varta",
        "POSTGRES_HOST": "postgres",
        "POSTGRES_PORT": "5432",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    cfg.output_buffer = io.StringIO()

    command.upgrade(cfg, "head", sql=True)

    assert "CREATE TABLE" in cfg.output_buffer.getvalue()
