import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.scoring.artifact import ScorerArtifact
from varta.services.analysis.model_development.support import FittedModel, bootstrap_coefficients, file_sha256

__all__ = [
    "BootstrapReplica",
    "SupportBootstrap",
    "fit_support_bootstrap",
    "load_support_bootstrap",
    "persist_support_bootstrap",
]

_KIND: Final[str] = "support_bootstrap_coefficients"
_PROCEDURE: Final[str] = (
    "перенавчання коефіцієнтів на бутстреп-вибірках рядків навчальної матриці з поверненням; препроцесор, "
    "межі підтримки й C зафіксовано на основному фіті; однокласова вибірка пропускається"
)


@dataclass(slots=True, frozen=True)
class BootstrapReplica:
    """Коефіцієнти одного бутстреп-перенавчання: номер репліки, номер вибірки й параметри в log-odds."""

    replicate_id: int
    draw: int
    intercept: float
    coefficients: Mapping[str, float]


@dataclass(slots=True, frozen=True)
class SupportBootstrap:
    """Набори коефіцієнтів бутстреп-перенавчань замороженої моделі для оцінки стійкості її топу."""

    model_id: str
    output_feature_names: tuple[str, ...]
    seed: int
    n_requested: int
    n_train_rows: int
    replicas: tuple[BootstrapReplica, ...]
    skipped_draws: tuple[int, ...]

    def scorers(self, artifact: ScorerArtifact) -> tuple[tuple[int, ScorerArtifact], ...]:
        """Повертає артефакт моделі з коефіцієнтами кожної репліки; чужа модель чи інші колонки - помилка."""
        if artifact.model_id != self.model_id or artifact.output_feature_names != self.output_feature_names:
            raise ScoringError("support bootstrap: репліки навчено для іншої моделі або іншого набору колонок")
        return tuple(
            (item.replicate_id, replace(artifact, coefficients=dict(item.coefficients), intercept=item.intercept))
            for item in self.replicas
        )


def fit_support_bootstrap(model: FittedModel, *, model_id: str, seed: int, n_replicas: int) -> SupportBootstrap:
    """Перенавчає модель на n_replicas бутстреп-вибірках тим самим генератором, що й стійкість топу в розробці."""
    n_rows = model.y_train.size
    rng = np.random.default_rng(seed)
    replicas: list[BootstrapReplica] = []
    skipped: list[int] = []
    for draw in range(n_replicas):
        fitted = bootstrap_coefficients(model, rng.integers(0, n_rows, n_rows))
        if fitted is None:
            skipped.append(draw)
            continue
        weights, intercept = fitted
        replicas.append(
            BootstrapReplica(
                replicate_id=len(replicas) + 1,
                draw=draw,
                intercept=float(intercept),
                coefficients={name: float(value) for name, value in zip(model.columns, weights, strict=True)},
            )
        )
    return SupportBootstrap(
        model_id=model_id,
        output_feature_names=model.columns,
        seed=seed,
        n_requested=n_replicas,
        n_train_rows=n_rows,
        replicas=tuple(replicas),
        skipped_draws=tuple(skipped),
    )


def _serialize(bootstrap: SupportBootstrap, artifact_sha256: str) -> dict[str, Any]:
    """Словник файлу реплік; хеш артефакту прив'язує репліки до моделі, з якої їх перенавчено."""
    return {
        "kind": _KIND,
        "model_id": bootstrap.model_id,
        "artifact_sha256": artifact_sha256,
        "procedure": _PROCEDURE,
        "seed": bootstrap.seed,
        "n_requested": bootstrap.n_requested,
        "n_train_rows": bootstrap.n_train_rows,
        "output_feature_names": list(bootstrap.output_feature_names),
        "skipped_draws": list(bootstrap.skipped_draws),
        "replicas": [
            {
                "replicate_id": item.replicate_id,
                "draw": item.draw,
                "intercept": item.intercept,
                "coefficients": dict(item.coefficients),
            }
            for item in bootstrap.replicas
        ],
    }


def _deserialize(payload: Mapping[str, Any]) -> SupportBootstrap:
    """Відновлює репліки; файл іншого виду чи з неповними коефіцієнтами відхиляється."""
    if payload.get("kind") != _KIND:
        raise SchemaError(f"support bootstrap: очікується kind={_KIND}, отримано {payload.get('kind')!r}")
    columns = tuple(str(name) for name in payload["output_feature_names"])
    replicas: list[BootstrapReplica] = []
    for item in payload["replicas"]:
        coefficients = {str(name): float(value) for name, value in item["coefficients"].items()}
        if set(coefficients) != set(columns):
            raise SchemaError(f"support bootstrap: репліка {item['replicate_id']} має інший набір колонок")
        replicas.append(
            BootstrapReplica(
                replicate_id=int(item["replicate_id"]),
                draw=int(item["draw"]),
                intercept=float(item["intercept"]),
                coefficients=coefficients,
            )
        )
    return SupportBootstrap(
        model_id=str(payload["model_id"]),
        output_feature_names=columns,
        seed=int(payload["seed"]),
        n_requested=int(payload["n_requested"]),
        n_train_rows=int(payload["n_train_rows"]),
        replicas=tuple(replicas),
        skipped_draws=tuple(int(draw) for draw in payload["skipped_draws"]),
    )


def persist_support_bootstrap(bootstrap: SupportBootstrap, path: Path, *, artifact_sha256: str) -> None:
    """Зберігає репліки в детермінованому JSON поруч з артефактом, не змінюючи сам артефакт."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_serialize(bootstrap, artifact_sha256), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_support_bootstrap(path: Path, *, artifact_path: Path) -> SupportBootstrap:
    """Читає репліки й перевіряє, що їх перенавчено саме з наявного артефакту моделі."""
    if not path.exists():
        raise IngestError(f"Support scorer: не знайдено бутстреп-коефіцієнтів {path}; запустіть freeze-support")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("artifact_sha256") != file_sha256(artifact_path):
        raise ScoringError(
            f"support bootstrap: {path.name} перенавчено з іншого артефакту, ніж {artifact_path.name}; "
            "перезапустіть freeze-support"
        )
    return _deserialize(payload)
