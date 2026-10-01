import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
)
from varta.domain.scoring.artifact import ScorerArtifact
from varta.services.analysis.scope import _scan
from varta.services.analysis.scoring import _file_sha256

PRECISION_KS: Final[tuple[int, ...]] = (100, 500, 1000)
SCORE_COLUMNS: Final[tuple[str, ...]] = ("score_final", "score_weighted_index", "score_isolation", "score_gbm")

_FINAL_SCORE: Final[str] = "score_final"
_FROZEN_SCORER_PROTOCOL_SLOT: Final[str] = "additive_context"
_PRECISION_KEY: Final[str] = "precision_at_k"
_PRECISION_CI_KEY: Final[str] = "precision_at_k_ci"
_SCORES_SOURCE: Final[str] = "gold/scores.parquet"
_INDICATORS_SOURCE: Final[str] = "indicators (ознаки поза скорером)"
_MIN_PAIRS: Final[int] = 2
MIN_BOOTSTRAP_REPEATS: Final[int] = 200

_PRECISION_NOTE: Final[str] = (
    "Число не перераховується: P@k та його бутстреп-інтервал узято з фінального протоколу оцінювання "
    "(блок, модель і sha256 файлу вище). Одна величина має одне джерело, інакше два прогони з різними "
    "ресемплами дали б дві межі того самого інтервалу."
)
_AGREEMENT_NOTE: Final[str] = (
    "Tau-b Кендала між рангами чотирьох колонок балу на всій скорованій сукупності gold/scores.parquet; "
    "варіант b поправляє на зв'язки в обох рангах. Пара рахується лише на рядках, де обидва бали визначені. "
    "Це вся сукупність, а не вибірка, тому інтервал не наводиться."
)
_ASSOCIATION_NOTE: Final[str] = (
    "Кореляція Спірмена score_final з ознаками, яких заморожений скорер не читає (реєстр ознак тієї самої "
    "версії набору поза контекстним блоком; номінальні коди виключено - відстань між кодами змісту не має). "
    "n_non_null - рядки, де ознака визначена; ознаки збагаченого зрізу визначені лише на частині сукупності. "
    "Це асоціація, а не причинність і не валідація: ознака може корелювати з балом через спільну суму."
)


@dataclass(slots=True, frozen=True)
class PrecisionPoint:
    """Зберігає точкову оцінку Precision@K та параметри її бутстреп-інтервалу."""

    k: int
    precision: float
    ci_low: float
    ci_high: float
    n_bootstrap: int

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрику точності у словниковий вигляд."""
        return {
            "k": self.k,
            "precision": self.precision,
            "ci95": {"low": self.ci_low, "high": self.ci_high},
            "n_bootstrap": self.n_bootstrap,
        }


@dataclass(slots=True, frozen=True)
class ReferencedPrecision:
    """Зберігає верифіковані оцінки Precision@K моделі з протоколу оцінювання."""

    source: str
    source_sha256: str
    block_id: str
    model: str
    protocol_model: str
    test_year: int
    n_labeled: int
    n_positive: int
    positive_rate: float
    points: tuple[PrecisionPoint, ...]
    ks_not_evaluated: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        """Формує блок метрик точності для підсумкового звіту."""
        return {
            "source": self.source,
            "source_sha256": self.source_sha256,
            "block_id": self.block_id,
            "model": self.model,
            "protocol_model": self.protocol_model,
            "test_year": self.test_year,
            "n_labeled": self.n_labeled,
            "n_positive": self.n_positive,
            "positive_rate": self.positive_rate,
            "points": [point.as_dict() for point in self.points],
            "ks_not_evaluated": list(self.ks_not_evaluated),
            "note": _PRECISION_NOTE,
        }


@dataclass(slots=True, frozen=True)
class RankAgreement:
    """Зберігає коефіцієнт рангової кореляції Кендала tau-b між двома шкалами балів."""

    model_a: str
    model_b: str
    n: int
    tau_b: float | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує параметри парної узгодженості рангів у словник."""
        return {"a": self.model_a, "b": self.model_b, "n": self.n, "tau_b": self.tau_b}


@dataclass(slots=True, frozen=True)
class FeatureAssociation:
    """Зберігає коефіцієнт рангової кореляції Спірмена між балом та ознакою поза моделлю."""

    feature: str
    n_non_null: int
    spearman_rho: float | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує показники асоціації ознаки у словник разом із метаданими реєстру."""
        spec = FEATURES[self.feature]
        return {
            "feature": self.feature,
            "group": spec.group.value,
            "dtype": spec.dtype.value,
            "n_non_null": self.n_non_null,
            "rho": self.spearman_rho,
        }


@dataclass(slots=True, frozen=True)
class RobustnessReport:
    """Зберігає комплексні результати перевірки стійкості, узгодженості та асоціацій моделі."""

    precision: ReferencedPrecision
    agreement: tuple[RankAgreement, ...]
    associations: tuple[FeatureAssociation, ...]
    n_scored: int
    n_joined: int
    model_id: str
    artifact_sha256: str
    input_sha256: Mapping[str, str]

    def as_metrics(self) -> dict[str, Any]:
        """Формує фінальний словник метрик стійкості моделі."""
        return {
            "model_id": self.model_id,
            "artifact_sha256": self.artifact_sha256,
            "input_sha256": dict(self.input_sha256),
            "precision_at_k": self.precision.as_dict(),
            "rank_agreement": {
                "method": "kendall_tau_b",
                "n_scored": self.n_scored,
                "columns": list(SCORE_COLUMNS),
                "matrix": _matrix(self.agreement),
                "pairs": [item.as_dict() for item in self.agreement],
                "note": _AGREEMENT_NOTE,
            },
            "feature_association": {
                "method": "spearman",
                "score": _FINAL_SCORE,
                "n_scored": self.n_scored,
                "n_joined": self.n_joined,
                "features": [item.as_dict() for item in self.associations],
                "note": _ASSOCIATION_NOTE,
            },
        }


def _field(container: Any, key: str, where: str) -> Any:
    """Витягує обов'язкове поле зі словника JSON або підіймає виняток SchemaError з контекстом."""
    if not isinstance(container, dict) or key not in container:
        raise SchemaError(f"{where}: бракує поля {key}")
    return container[key]


def _test_fold_id(payload: Any, test_year: int, where: str) -> str:
    """Визначає ідентифікатор фолду маніфесту, тестове вікно якого відповідає заданому року."""
    eval_start_target = date(test_year, 1, 1)
    eval_end_target = date(test_year, 12, 31)

    folds = [
        str(_field(fold, "fold_id", where))
        for fold in _field(payload, "manifest", where)
        if date.fromisoformat(str(_field(fold, "eval_start", where))) == eval_start_target
        and date.fromisoformat(str(_field(fold, "eval_end", where))) == eval_end_target
    ]
    if len(folds) != 1:
        raise SchemaError(
            f"{where}: фолдів з вікном оцінювання {test_year} року знайдено {len(folds)}, очікувався один"
        )
    return folds[0]


def _parse_precision_points(
    metrics: dict[str, Any], ks: Sequence[int], where: str
) -> tuple[tuple[PrecisionPoint, ...], tuple[int, ...]]:
    """Парсить точки оцінки Precision@K із перевіркою мінімальної кількості повторів бутстрепу."""
    precision = _field(metrics, _PRECISION_KEY, where)
    intervals = _field(metrics, _PRECISION_CI_KEY, where)

    points: list[PrecisionPoint] = []
    missing: list[int] = []

    for k in ks:
        k_str = str(k)
        if k_str not in precision:
            missing.append(k)
            continue

        interval = _field(intervals, k_str, f"{where}:{_PRECISION_CI_KEY}")
        n_bootstrap = int(_field(interval, "n_bootstrap", f"{where}:{_PRECISION_CI_KEY}:{k}"))
        if n_bootstrap < MIN_BOOTSTRAP_REPEATS:
            raise ScoringError(
                f"robustness: інтервал P@{k} у {where} пораховано на {n_bootstrap} бутстреп-повторах, "
                f"а стійкість вимагає щонайменше {MIN_BOOTSTRAP_REPEATS} - перезапусти фінальний протокол"
            )

        points.append(
            PrecisionPoint(
                k=k,
                precision=float(precision[k_str]),
                ci_low=float(_field(interval, "low", f"{where}:{_PRECISION_CI_KEY}:{k}")),
                ci_high=float(_field(interval, "high", f"{where}:{_PRECISION_CI_KEY}:{k}")),
                n_bootstrap=n_bootstrap,
            )
        )

    return tuple(points), tuple(missing)


def referenced_precision(
    path: Path, *, model: str, test_year: int, ks: Sequence[int], protocol_model: str | None = None
) -> ReferencedPrecision:
    """Витягує зафіксовані оцінки Precision@K та довірчі інтервали з протоколу оцінювання."""
    if not path.exists():
        raise IngestError(
            f"robustness: не знайдено фінальний звіт протоколу оцінювання {path} - P@k і його бутстреп-інтервал "
            "беруться з нього, а не рахуються вдруге; спершу фінальний прогін протоколу"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path.name}: файл не є JSON ({exc.msg})") from exc

    block_id = _test_fold_id(payload, test_year, path.name)
    blocks = [
        block for block in _field(payload, "blocks", path.name) if _field(block, "block_id", path.name) == block_id
    ]
    if len(blocks) != 1:
        raise SchemaError(f"{path.name}: блоків {block_id} знайдено {len(blocks)}, очікувався один")

    models = _field(blocks[0], "models", f"{path.name}:{block_id}")
    source_model = model if protocol_model is None else protocol_model
    if source_model not in models:
        raise SchemaError(
            f"{path.name}: у блоці {block_id} немає слота продуктового скорера {source_model} "
            f"(model_id={model}) - протокол ще не оцінив його на цій когорті"
        )

    where = f"{path.name}:{block_id}:{source_model}"
    metrics = models[source_model]
    points, missing = _parse_precision_points(metrics, ks, where)

    return ReferencedPrecision(
        source=str(path),
        source_sha256=_file_sha256(path),
        block_id=block_id,
        model=model,
        protocol_model=source_model,
        test_year=test_year,
        n_labeled=int(_field(metrics, "n_labeled", where)),
        n_positive=int(_field(metrics, "n_positive", where)),
        positive_rate=float(_field(metrics, "positive_rate", where)),
        points=points,
        ks_not_evaluated=missing,
    )


def association_features(artifact: ScorerArtifact) -> tuple[str, ...]:
    """Визначає перелік числових неконтекстних ознак простору, які не використовувалися в навчанні моделі."""
    in_scope = set(artifact.feature_names)
    version = FeatureSetVersion(artifact.feature_set_version)
    return tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=version)
        if name not in in_scope
        and FEATURES[name].group is not FeatureGroup.CONTEXT
        and FEATURES[name].dtype is not FeatureDtype.CATEGORICAL
    )


def _values(frame: pl.DataFrame, column: str) -> npt.NDArray[np.float64]:
    """Конвертує стовпчик датафрейму у числовий масив типу float64 із заміною null на NaN."""
    return frame.get_column(column).cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64)


def _is_informative(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> bool:
    """Перевіряє наявність достатньої кількості пар спостережень із ненульовою дисперсією значень."""
    return len(left) >= _MIN_PAIRS and bool(np.ptp(left) > 0) and bool(np.ptp(right) > 0)


def _kendall(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> dict[str, Any]:
    """Обчислює коефіцієнт рангової кореляції Кендала tau-b для спільних непорожніх елементів."""
    mask = np.isfinite(left) & np.isfinite(right)
    tau = (
        float(stats.kendalltau(left[mask], right[mask], variant="b").statistic)
        if _is_informative(left[mask], right[mask])
        else None
    )
    return {"n": int(mask.sum()), "tau_b": tau}


def rank_agreement(frame: pl.DataFrame, columns: Sequence[str]) -> tuple[RankAgreement, ...]:
    """Обчислює попарну узгодженість рангів tau-b Кендала для набору колонок балів."""
    values = {name: _values(frame, name) for name in columns}
    return tuple(
        RankAgreement(model_a=left, model_b=right, **_kendall(values[left], values[right]))
        for index, left in enumerate(columns)
        for right in columns[index + 1 :]
    )


def feature_associations(
    frame: pl.DataFrame, score_column: str, features: Sequence[str]
) -> tuple[FeatureAssociation, ...]:
    """Обчислює рангову кореляцію Спірмена між скоринговим балом та набором зовнішніх ознак."""
    score = _values(frame, score_column)
    associations: list[FeatureAssociation] = []

    for name in features:
        feature = _values(frame, name)
        mask = np.isfinite(score) & np.isfinite(feature)
        rho = (
            float(stats.spearmanr(score[mask], feature[mask]).statistic)
            if _is_informative(score[mask], feature[mask])
            else None
        )
        associations.append(FeatureAssociation(feature=name, n_non_null=int(mask.sum()), spearman_rho=rho))

    return tuple(associations)


def _matrix(pairs: Sequence[RankAgreement]) -> list[list[float | None]]:
    """Формує симетричну квадратну матрицю коефіцієнтів кореляції рангів."""
    lookup = {(item.model_a, item.model_b): item.tau_b for item in pairs}
    lookup.update({(item.model_b, item.model_a): item.tau_b for item in pairs})
    return [[1.0 if left == right else lookup.get((left, right)) for right in SCORE_COLUMNS] for left in SCORE_COLUMNS]


def compute_robustness(
    scores_path: Path,
    indicators_path: Path,
    protocol_path: Path,
    artifact: ScorerArtifact,
    *,
    artifact_sha256: str,
    test_year: int,
    ks: Sequence[int] = PRECISION_KS,
) -> RobustnessReport:
    """Обчислює комплексний звіт стійкості скорера, рангової узгодженості та асоціацій з ознаками."""
    precision = referenced_precision(protocol_path, model=artifact.model_id, test_year=test_year, ks=ks)

    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if payload.get("input_sha256", {}).get("scorer_artifact") != artifact_sha256:
        raise SchemaError("robustness: протокол не підтверджує хеш поточного замороженого скорера")

    scores = _scan(scores_path, ("tender_id", *SCORE_COLUMNS), _SCORES_SOURCE).collect()
    features = association_features(artifact)

    joined = (
        _scan(indicators_path, ("tender_id", *features), _INDICATORS_SOURCE)
        .filter(pl.col("tender_id").is_in(scores.get_column("tender_id").to_list()))
        .collect()
        .join(scores.select("tender_id", _FINAL_SCORE), on="tender_id", how="inner")
    )
    if joined.get_column("tender_id").is_duplicated().any():
        raise SchemaError(f"{_INDICATORS_SOURCE}: tender_id повторюється - ознака рядка балу неоднозначна")

    return RobustnessReport(
        precision=precision,
        agreement=rank_agreement(scores, SCORE_COLUMNS),
        associations=feature_associations(joined, _FINAL_SCORE, features),
        n_scored=scores.height,
        n_joined=joined.height,
        model_id=artifact.model_id,
        artifact_sha256=artifact_sha256,
        input_sha256={
            "scores": _file_sha256(scores_path),
            "indicators": _file_sha256(indicators_path),
            "protocol": _file_sha256(protocol_path),
        },
    )
