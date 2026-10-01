import json
from pathlib import Path
from typing import Any


def _checkpoint_path(output_path: Path) -> Path:
    """Повертає шлях JSONL-чекпойнта для вихідного Parquet-файлу."""
    return output_path.parent / f"{output_path.stem}.checkpoint.jsonl"


def _parts_dir(output_path: Path) -> Path:
    """Повертає каталог проміжних Parquet-частин."""
    return output_path.parent / f"{output_path.stem}.parts"


def _tmp_path(output_path: Path) -> Path:
    """Повертає шлях тимчасового Parquet-файлу для атомарного запису."""
    return output_path.parent / f"{output_path.stem}.tmp.parquet"


def _load_last_checkpoint(path: Path) -> dict[str, Any] | None:
    """Повертає останній непорожній JSONL-чекпойнт або None."""
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    state: dict[str, Any] = json.loads(lines[-1])
    return state
