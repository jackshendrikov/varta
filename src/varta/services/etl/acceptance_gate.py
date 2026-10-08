import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from varta.core.exceptions import PipelineError
from varta.services.etl._product_strata import Stratification
from varta.services.etl._score_refresh_models import RefreshManifest

ACCEPTANCE_REPORT_NAME: Final = "top_k_acceptance.json"
_BOUND_FIELDS: Final = ("model_artifact_sha256", "dataset_id", "stratification", "per_buyer")


@dataclass(frozen=True, slots=True)
class AcceptanceExpectation:
    """Що має підтверджувати звіт приймання: модель, сукупність і параметри, з якими дельта дає публікацію."""

    model_sha256: str
    dataset_id: str
    stratification: Stratification
    per_buyer: int

    @classmethod
    def from_manifest(cls, manifest: RefreshManifest) -> "AcceptanceExpectation":
        return cls(manifest.model_sha256, manifest.target_dataset_id, manifest.stratification, manifest.per_buyer)


@dataclass(frozen=True, slots=True)
class AcceptanceCheck:
    """Результат звірки звіту приймання топу з тим, що піде в публікацію."""

    path: Path
    accepted: bool
    report_status: str | None
    report_model_sha256: str | None
    report_dataset_id: str | None
    reason: str | None


def _field(payload: object, *keys: str) -> object:
    for key in keys:
        if not isinstance(payload, dict):
            return None
        payload = payload.get(key)
    return payload


def _strata(value: object) -> Stratification | None:
    try:
        return Stratification.model_validate(value) if isinstance(value, dict) else None
    except ValidationError:
        return None


def check_acceptance(path: Path, expected: AcceptanceExpectation) -> AcceptanceCheck:
    """Приймає лише pass-звіт для тієї самої моделі, сукупності, страт і ліміту на замовника; інакше - причина."""
    if not path.is_file():
        return AcceptanceCheck(path, False, None, None, None, f"звіт приймання не знайдено: {path}")
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return AcceptanceCheck(path, False, None, None, None, f"звіт приймання не читається: {path}")
    status = _field(payload, "summary", "status")
    params = {name: _field(payload, "params", name) for name in _BOUND_FIELDS}
    shown_status = status if isinstance(status, str) else None
    shown_sha = params["model_artifact_sha256"] if isinstance(params["model_artifact_sha256"], str) else None
    shown_dataset = params["dataset_id"] if isinstance(params["dataset_id"], str) else None

    def refuse(reason: str) -> AcceptanceCheck:
        return AcceptanceCheck(path, False, shown_status, shown_sha, shown_dataset, reason)

    missing = [f"params.{name}" for name, value in params.items() if value is None]
    if missing:
        return refuse(f"у звіті приймання немає {', '.join(missing)}")
    if shown_status != "pass":
        return refuse(f"статус звіту приймання {shown_status!r}, потрібен 'pass'")
    per_buyer = params["per_buyer"]
    mismatched = [
        name
        for name, same in (
            ("params.model_artifact_sha256", shown_sha == expected.model_sha256),
            ("params.dataset_id", shown_dataset == expected.dataset_id),
            ("params.stratification", _strata(params["stratification"]) == expected.stratification),
            (
                "params.per_buyer",
                isinstance(per_buyer, int) and not isinstance(per_buyer, bool) and per_buyer == expected.per_buyer,
            ),
        )
        if not same
    ]
    if mismatched:
        return refuse(f"звіт приймання не відповідає дельті за {', '.join(mismatched)}")
    return AcceptanceCheck(path, True, shown_status, shown_sha, shown_dataset, None)


def decide_refresh_gate(
    check: AcceptanceCheck, *, allow_unaccepted: bool, dry_run: bool
) -> tuple[dict[str, object] | None, list[str]]:
    """Повертає запис для журналу й рядки для друку; без приймання і без явного обходу оновлення відхиляється."""
    record: dict[str, object] = {
        "report_path": str(check.path),
        "report_status": check.report_status,
        "report_model_sha256": check.report_model_sha256,
        "report_dataset_id": check.report_dataset_id,
        "bypassed": not check.accepted,
        "reason": check.reason,
    }
    if check.accepted:
        return record, [f"Приймання: {check.path} - pass, модель, сукупність і параметри збігаються з дельтою"]
    if dry_run:
        return None, [f"УВАГА: приймання не пройдено ({check.reason}); без --allow-unaccepted запуск буде відхилено"]
    if not allow_unaccepted:
        raise PipelineError(
            f"Оновлення відхилено: {check.reason}. Пройдіть top-k-acceptance для набору й моделі дельти "
            "або явно вкажіть --allow-unaccepted"
        )
    return record, [f"УВАГА: ОБХІД ПРИЙМАННЯ (--allow-unaccepted): {check.reason}. Факт обходу записано в журнал"]
