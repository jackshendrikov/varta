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

_FINAL_SCORE: Final = "score_final"
# У протоколі цей слот має історичну назву сімейства. На reused_test він містить бал саме
# замороженого продуктового артефакта, без перенавчання; фактичний model_id може бути ширшим
# (`additive_context_audit_history`). Обидві назви зберігаємо в метриках, щоб не видавати слот
# таблиці за ідентифікатор моделі.
_FROZEN_SCORER_PROTOCOL_SLOT: Final = "additive_context"
_PRECISION_KEY: Final = "precision_at_k"
# Форма інтервалу та сама, що й у auc_roc_ci протоколу: {"low", "high", "n_bootstrap"} під ключем k
_PRECISION_CI_KEY: Final = "precision_at_k_ci"
_SCORES_SOURCE: Final = "gold/scores.parquet"
_INDICATORS_SOURCE: Final = "indicators (ознаки поза скорером)"
_MIN_PAIRS: Final = 2
# Вимога задачі стійкості: інтервал P@k щонайменше на 200 бутстреп-повторах
MIN_BOOTSTRAP_REPEATS: Final = 200

_PRECISION_NOTE: Final = (
    "Число не перераховується: P@k та його бутстреп-інтервал узято з фінального протоколу оцінювання "
    "(блок, модель і sha256 файлу вище). Одна величина має одне джерело, інакше два прогони з різними "
    "ресемплами дали б дві межі того самого інтервалу."
)
_AGREEMENT_NOTE: Final = (
    "Tau-b Кендала між рангами чотирьох колонок балу на всій скорованій сукупності gold/scores.parquet; "
    "варіант b поправляє на зв'язки в обох рангах. Пара рахується лише на рядках, де обидва бали визначені. "
    "Це вся сукупність, а не вибірка, тому інтервал не наводиться."
)
_ASSOCIATION_NOTE: Final = (
    "Спірменівська кореляція score_final з ознаками, яких заморожений скорер не читає (реєстр ознак тієї самої "
    "версії набору поза контекстним блоком; номінальні коди виключено - відстань між кодами змісту не має). "
    "n_non_null - рядки, де ознака визначена; ознаки збагаченого зрізу визначені лише на частині сукупності. "
    "Це асоціація, а не причинність і не валідація: ознака може корелювати з балом через спільну суму."
)


@dataclass(slots=True, frozen=True)
class PrecisionPoint:
    """P@k і його бутстреп-інтервал для одного k - так, як їх записав протокол."""

    k: int
    precision: float
    ci_low: float
    ci_high: float
    n_bootstrap: int

    def as_dict(self) -> dict[str, Any]:
        """Точка у форматі метрик."""
        return {
            "k": self.k,
            "precision": self.precision,
            "ci95": {"low": self.ci_low, "high": self.ci_high},
            "n_bootstrap": self.n_bootstrap,
        }


@dataclass(slots=True, frozen=True)
class ReferencedPrecision:
    """Посилання на P@k замороженого скорера у фінальному протоколі разом із базовою часткою перетину."""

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
        """Блок precision_at_k у форматі метрик."""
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
    """Tau-b Кендала однієї пари колонок балу на рядках, де обидва бали визначені."""

    model_a: str
    model_b: str
    n: int
    tau_b: float | None

    def as_dict(self) -> dict[str, Any]:
        """Пара у форматі метрик."""
        return {"a": self.model_a, "b": self.model_b, "n": self.n, "tau_b": self.tau_b}


@dataclass(slots=True, frozen=True)
class FeatureAssociation:
    """Спірменівська кореляція балу з однією ознакою поза моделлю та обсяг, на якому її пораховано."""

    feature: str
    n_non_null: int
    spearman_rho: float | None

    def as_dict(self) -> dict[str, Any]:
        """Ознака у форматі метрик разом із її блоком реєстру."""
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
    """Стійкість і конструктна узгодженість балу вітрини: P@k з протоколу, узгодженість рангів, асоціації."""

    precision: ReferencedPrecision
    agreement: tuple[RankAgreement, ...]
    associations: tuple[FeatureAssociation, ...]
    n_scored: int
    n_joined: int
    model_id: str
    artifact_sha256: str
    input_sha256: Mapping[str, str]

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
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
    """P@k з фінального протоколу, tau-b між чотирма балами й кореляції score_final з ознаками поза скорером.

    Протокол читається першим: без нього крок не має головного числа, і читати великі файли марно.
    """
    precision = referenced_precision(protocol_path, model=artifact.model_id, test_year=test_year, ks=ks)
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if payload.get("input_sha256", {}).get("scorer_artifact") != artifact_sha256:
        raise SchemaError("robustness: протокол не підтверджує хеш поточного замороженого скорера")
    scores = _scan(scores_path, ("tender_id", *SCORE_COLUMNS), _SCORES_SOURCE).collect()
    features = association_features(artifact)
    # Фільтр за ідентифікаторами опускається в читання parquet: з indicators повного масиву в пам'ять
    # потрапляють лише рядки скорованої сукупності, а не весь файл перед join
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


def referenced_precision(
    path: Path, *, model: str, test_year: int, ks: Sequence[int], protocol_model: str | None = None
) -> ReferencedPrecision:
    """P@k моделі на міченому перетині тестового року - з фінального протоколу, без перерахунку.

    ``model`` є фактичним model_id замороженого артефакта. ``protocol_model`` — назва його
    зареєстрованого слота в таблиці оцінювання; для старих синтетичних фікстур вони збігаються.
    """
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
    precision = _field(metrics, _PRECISION_KEY, where)
    intervals = _field(metrics, _PRECISION_CI_KEY, where)

    points: list[PrecisionPoint] = []
    missing: list[int] = []
    for k in ks:
        # Протокол пропускає k понад обсяг міченого перетину, тож відсутність точки - не дефект джерела
        if str(k) not in precision:
            missing.append(k)
            continue
        interval = _field(intervals, str(k), f"{where}:{_PRECISION_CI_KEY}")
        n_bootstrap = int(_field(interval, "n_bootstrap", f"{where}:{_PRECISION_CI_KEY}:{k}"))
        if n_bootstrap < MIN_BOOTSTRAP_REPEATS:
            raise ScoringError(
                f"robustness: інтервал P@{k} у {where} пораховано на {n_bootstrap} бутстреп-повторах, "
                f"а стійкість вимагає щонайменше {MIN_BOOTSTRAP_REPEATS} - перезапусти фінальний протокол"
            )
        points.append(
            PrecisionPoint(
                k=k,
                precision=float(precision[str(k)]),
                ci_low=float(_field(interval, "low", f"{where}:{_PRECISION_CI_KEY}:{k}")),
                ci_high=float(_field(interval, "high", f"{where}:{_PRECISION_CI_KEY}:{k}")),
                n_bootstrap=n_bootstrap,
            )
        )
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
        points=tuple(points),
        ks_not_evaluated=tuple(missing),
    )


def association_features(artifact: ScorerArtifact) -> tuple[str, ...]:
    """Ознаки тієї самої версії набору, яких скорер не читає: реєстр поза контекстним блоком, без номінальних кодів."""
    in_scope = set(artifact.feature_names)
    return tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion(artifact.feature_set_version))
        if name not in in_scope
        and FEATURES[name].group is not FeatureGroup.CONTEXT
        and FEATURES[name].dtype is not FeatureDtype.CATEGORICAL
    )


def rank_agreement(frame: pl.DataFrame, columns: Sequence[str]) -> tuple[RankAgreement, ...]:
    """Tau-b для кожної пари колонок у порядку переліку; пропуск бала виключає рядок лише з його пар."""
    values = {name: _values(frame, name) for name in columns}
    return tuple(
        RankAgreement(model_a=left, model_b=right, **_kendall(values[left], values[right]))
        for index, left in enumerate(columns)
        for right in columns[index + 1 :]
    )


def feature_associations(
    frame: pl.DataFrame, score_column: str, features: Sequence[str]
) -> tuple[FeatureAssociation, ...]:
    """Спірменівська кореляція балу з кожною ознакою на рядках, де ознака визначена."""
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


def _kendall(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> dict[str, Any]:
    """n і tau-b на рядках, де обидва бали визначені; стала колонка лишає коефіцієнт невизначеним."""
    mask = np.isfinite(left) & np.isfinite(right)
    tau = (
        float(stats.kendalltau(left[mask], right[mask], variant="b").statistic)
        if _is_informative(left[mask], right[mask])
        else None
    )
    return {"n": int(mask.sum()), "tau_b": tau}


def _is_informative(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> bool:
    """Рангова кореляція визначена лише на двох і більше рядках, де обидві змінні не сталі."""
    return len(left) >= _MIN_PAIRS and bool(np.ptp(left) > 0) and bool(np.ptp(right) > 0)


def _values(frame: pl.DataFrame, column: str) -> npt.NDArray[np.float64]:
    """Колонка як float64; пропуск стає NaN і далі відсікається маскою пари."""
    return frame.get_column(column).cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64)


def _matrix(pairs: Sequence[RankAgreement]) -> list[list[float | None]]:
    """Симетрична матриця tau-b у порядку SCORE_COLUMNS; діагональ - 1.0, бо ранг збігається сам із собою."""
    lookup = {(item.model_a, item.model_b): item.tau_b for item in pairs}
    lookup.update({(item.model_b, item.model_a): item.tau_b for item in pairs})
    return [[1.0 if left == right else lookup.get((left, right)) for right in SCORE_COLUMNS] for left in SCORE_COLUMNS]


def _test_fold_id(payload: Any, test_year: int, where: str) -> str:
    """Фолд маніфесту, чиє вікно оцінювання - рівно тестовий календарний рік."""
    folds = [
        str(_field(fold, "fold_id", where))
        for fold in _field(payload, "manifest", where)
        if date.fromisoformat(str(_field(fold, "eval_start", where))) == date(test_year, 1, 1)
        and date.fromisoformat(str(_field(fold, "eval_end", where))) == date(test_year, 12, 31)
    ]
    if len(folds) != 1:
        raise SchemaError(
            f"{where}: фолдів з вікном оцінювання {test_year} року знайдено {len(folds)}, очікувався один"
        )
    return folds[0]


def _field(container: Any, key: str, where: str) -> Any:
    """Поле JSON протоколу; відсутнє поле - дефект схеми з назвою ключа, а не KeyError без контексту."""
    if not isinstance(container, dict) or key not in container:
        raise SchemaError(f"{where}: бракує поля {key}")
    return container[key]
