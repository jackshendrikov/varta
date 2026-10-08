"""Приймання продуктового топу з контролем артефактів і окремим розкриттям обмежень."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.enums import DisclosureRegime
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES
from varta.services.analysis.scoring import _top_k_acceptance_metrics as metrics
from varta.services.analysis.scoring._top_k_acceptance_metrics import (
    AMOUNT_CONTRIBUTION,
    BUYER,
    BUYER_RANK,
    EMPTY_TOP,
    ENRICHED,
    KOP,
    LOG_AMOUNT,
    LOG_ODDS,
    MISSING_HISTORY,
    MONTH,
    OUTSIDE,
    PERCENTILE,
    SCORE,
    STRATUM,
    TID,
    TOP_IS_POPULATION,
)
from varta.services.analysis.scoring._top_k_acceptance_types import (
    DISCLOSED_CRITERIA,
    PRIMARY_LIST,
    AcceptanceColumns,
    AcceptanceConfig,
    AcceptanceReport,
    AmountShareMethod,
    Comparator,
    Criterion,
    CriterionStatus,
    DeduplicationBasis,
    ListKind,
    ListOrder,
    OverallStatus,
    PercentileBasis,
    RunMetadata,
    ScopeKind,
    ScopeReport,
    TopReport,
)

__all__ = [
    "DEFAULT_AMOUNT_FEATURES",
    "DEFAULT_BUYER_RANK_COLUMN",
    "DISCLOSED_CRITERIA",
    "FACT_TENDER_FILE",
    "MANIFEST_FILE",
    "PRODUCT_MODEL_FILE",
    "PRIMARY_LIST",
    "REPLICA_SCORE_COLUMN",
    "STEP",
    "TENDER_FEATURES_FILE",
    "AcceptanceColumns",
    "AcceptanceConfig",
    "AcceptanceReport",
    "AmountShareMethod",
    "Comparator",
    "Criterion",
    "CriterionStatus",
    "DeduplicationBasis",
    "ListKind",
    "ListOrder",
    "OverallStatus",
    "PercentileBasis",
    "ProductBinding",
    "ProductInput",
    "RunMetadata",
    "ScopeKind",
    "ScopeReport",
    "TopReport",
    "acceptance_payload",
    "bind_product",
    "config_params",
    "evaluate_acceptance",
    "explanation_columns",
    "load_product_frame",
    "read_replicas",
    "read_support_bounds",
]

STEP: Final = "top_k_acceptance"
FACT_TENDER_FILE: Final = "fact_tender.parquet"
MANIFEST_FILE: Final = "manifest.json"
PRODUCT_MODEL_FILE: Final = "model.json"
TENDER_FEATURES_FILE: Final = "tender_features.parquet"
REPLICA_SCORE_COLUMN: Final = "score"
# Смуги відносно порога теж функція суми: без них частка дисперсії від сум була б занижена
DEFAULT_AMOUNT_FEATURES: Final[tuple[str, ...]] = ("log_amount", "amount_to_threshold_ratio", *THRESHOLD_BAND_FEATURES)

_UAH: Final = "UAH"
_KYIV: Final = "Europe/Kyiv"
_KOPIYKY_PER_UAH: Final = 100
_MAX_MONEY_SCALE: Final = 2
_REPLICATE_COLUMN: Final = "replicate_id"
_INDICATORS: Final = "indicators"
_FEATURES: Final = "features"
_HISTORY_FLAGS: Final = ("audit_no_prior_audit", "audit_history_365d_censored")
_SUPPORT_BOUND_KEYS: Final = ("min_value_kop", "max_value_kop")
_RANK: Final = "__acceptance_buyer_rank"
_REPLICA_SCORE: Final = "__acceptance_replica_score"
_REPLICA_RANK: Final = "__acceptance_replica_buyer_rank"
_REPLICA_PERCENTILE: Final = "__acceptance_replica_percentile"
DEFAULT_BUYER_RANK_COLUMN: Final = "buyer_rank"
_PRODUCT_PERCENTILE: Final = "stratum_percentile"
_AMOUNT_PART: Final = "__acceptance_amount_part_"


@dataclass(slots=True, frozen=True)
class ProductInput:
    """Рядки продуктового набору з виділеними внесками суми та ролями колонок для приймання."""

    frame: pl.DataFrame
    columns: AcceptanceColumns
    inputs: dict[str, Path]
    amount_features_found: tuple[str, ...]
    audit_flags_source: str | None


@dataclass(slots=True, frozen=True)
class ProductBinding:
    """Ідентичність опублікованого набору з його manifest: набір, модель, параметри страт і файл процедур."""

    dataset_id: str
    model_sha256: str
    stratification: dict[str, Any] | None
    fact_tender_sha256: str


def bind_product(product_dir: Path, model_artifact: Path | None) -> ProductBinding:
    """Звіряє хеші набору й моделі, щоб звіт приймання не можна було приписати іншій публікації."""
    path = product_dir / MANIFEST_FILE
    if not path.exists():
        raise IngestError(f"acceptance: не знайдено {path} - приймається лише опублікований продуктовий набір")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SchemaError(f"acceptance: не вдалося прочитати {path}") from exc
    files = payload.get("files") if isinstance(payload, dict) else None
    fact = files.get(FACT_TENDER_FILE.removesuffix(".parquet")) if isinstance(files, dict) else None
    values = (
        payload.get("dataset_id") if isinstance(payload, dict) else None,
        payload.get("model_sha256") if isinstance(payload, dict) else None,
        fact.get("sha256") if isinstance(fact, dict) else None,
    )
    stratification = payload.get("stratification") if isinstance(payload, dict) else None
    dataset_id, model_sha256, fact_sha256 = values
    if not (isinstance(dataset_id, str) and isinstance(model_sha256, str) and isinstance(fact_sha256, str)) or not (
        stratification is None or isinstance(stratification, dict)
    ):
        raise SchemaError(f"acceptance: {path.name} не містить dataset_id, model_sha256, stratification чи fact_tender")
    if _sha256(product_dir / FACT_TENDER_FILE) != fact_sha256:
        raise SchemaError(f"acceptance: {FACT_TENDER_FILE} змінився після публікації набору {dataset_id}")
    copy = product_dir / PRODUCT_MODEL_FILE
    if copy.exists() and _sha256(copy) != model_sha256:
        raise SchemaError(f"acceptance: {PRODUCT_MODEL_FILE} набору не відповідає model_sha256 у {path.name}")
    if model_artifact is not None and _sha256(model_artifact) != model_sha256:
        raise SchemaError(
            f"acceptance: --model-artifact {model_artifact.name} не є моделлю набору {dataset_id} "
            f"(model_sha256 {model_sha256})"
        )
    return ProductBinding(dataset_id, model_sha256, stratification, fact_sha256)


def _sha256(path: Path) -> str:
    """SHA-256 вмісту файлу."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(slots=True, frozen=True)
class _Roles:
    """Наявність необов'язкових ролей і перелік ознак, за якими визначено область підтримки."""

    has_enriched: bool
    has_history: bool
    has_contributions: bool
    has_buyer_rank: bool
    has_percentile: bool
    support_basis: tuple[str, ...]


def evaluate_acceptance(
    frame: pl.DataFrame,
    *,
    columns: AcceptanceColumns | None = None,
    config: AcceptanceConfig | None = None,
    replicas: Sequence[pl.DataFrame] = (),
) -> AcceptanceReport:
    """Перевіряє продуктовий топ загалом і в стратах проти тієї ж скорованої сукупності та реплік."""
    columns = columns or AcceptanceColumns()
    config = config or AcceptanceConfig()
    prepared, roles = _prepare(frame, columns, config)
    scored = prepared.filter(pl.col(SCORE).is_not_null() & pl.col(SCORE).is_not_nan())
    if roles.has_percentile:
        missing = scored.get_column(PERCENTILE).null_count()
        if missing:
            raise SchemaError(
                f"acceptance: {columns.stratum_percentile} порожній для {missing} процедур із балом - продуктовий "
                "список таких не показує; перебудуйте продуктовий набір"
            )
    else:
        scored = scored.with_columns(_percent_rank(SCORE).alias(PERCENTILE))
    replica_scores = tuple(_prepare_replica(replica, columns.tender_id, scored) for replica in replicas)
    scopes = [_scope(ScopeKind.OVERALL, None, scored, 0, roles, config, replica_scores)]
    if columns.stratum is not None:
        strata = scored.get_column(STRATUM).unique().sort(nulls_last=True).to_list()
        scopes.extend(
            _scope(
                ScopeKind.STRATUM,
                stratum,
                scored.filter(pl.col(STRATUM).eq_missing(stratum)),
                index,
                roles,
                config,
                replica_scores,
            )
            for index, stratum in enumerate(strata, start=1)
        )
    return AcceptanceReport(
        input_rows=frame.height,
        scored_rows=scored.height,
        scopes=tuple(scopes),
        percentile_basis=PercentileBasis.COLUMN if roles.has_percentile else PercentileBasis.DERIVED,
    )


def config_params(config: AcceptanceConfig) -> dict[str, object]:
    """Пороги й параметри приймання у JSON-сумісному вигляді для розділу params файлу метрик."""
    params: dict[str, object] = {
        role.name: getattr(config, role.name)
        for role in fields(config)
        if role.name not in {"ks", "max_per_buyer", "jaccard_min"}
    }
    params["ks"] = list(config.ks)
    params["max_per_buyer"] = {str(k): cap for k, cap in sorted(config.max_per_buyer.items())}
    params["jaccard_min"] = {str(k): value for k, value in sorted(config.jaccard_min.items())}
    return params


def acceptance_payload(report: AcceptanceReport, metadata: RunMetadata) -> dict[str, Any]:
    """Формує файл метрик: службові поля прогону, підсумок за блокувальними критеріями, розкриті обмеження й топи."""
    supplementary = report.supplementary_criteria()
    return {
        "step": STEP,
        "generated_at": metadata.generated_at.isoformat(),
        "git_sha": metadata.git_sha,
        "git_dirty": metadata.git_dirty,
        "params": dict(metadata.params),
        "inputs": dict(metadata.inputs),
        "input_rows": report.input_rows,
        "output_rows": len(report.labelled_criteria()),
        "duration_s": metadata.duration_s,
        "scored_rows": report.scored_rows,
        "summary": {
            "status": report.status.value,
            "primary_list": PRIMARY_LIST.value,
            "primary_order": ListOrder.PERCENTILE.value,
            "percentile_basis": report.percentile_basis.value,
            **_status_lists(report.gating_criteria(), report.counts),
            "disclosed": _status_lists(report.disclosed_criteria(), report.disclosed_counts),
            "supplementary": _status_lists(supplementary, report.supplementary_counts),
        },
        "scopes": [
            {
                "scope": scope.kind.value,
                "stratum": scope.stratum,
                "n_population": scope.n_population,
                "criteria": [_criterion_payload(item) for item in scope.criteria],
                "tops": [
                    {
                        "k": top.k,
                        "list": top.list_kind.value,
                        "order": top.order.value,
                        "gating": top.gating,
                        "size": top.size,
                        "covers_population": top.covers_population,
                        "deduplication": top.deduplication.value if top.deduplication is not None else None,
                        "criteria": [_criterion_payload(item) for item in top.criteria],
                    }
                    for top in scope.tops
                ],
            }
            for scope in report.scopes
        ],
    }


def explanation_columns(frame: pl.DataFrame, *, indicators_column: str, amount_features: Sequence[str]) -> pl.DataFrame:
    """Додає сумарний внесок ознак суми й log-odds із JSON-розкладу бала; рядок без розкладу отримує null."""
    with_parts = frame.with_columns(*_explanation_part_exprs(indicators_column, amount_features))
    combined, _ = _combine_amount_parts(with_parts, amount_features, "amount_contribution", "log_odds")
    return combined


def load_product_frame(
    product_dir: Path,
    *,
    score_column: str,
    amount_features: Sequence[str],
    audit_flags_path: Path | None = None,
    buyer_rank_column: str | None = None,
) -> ProductInput:
    """Читає процедури й пояснення; окрема діагностика має покривати всі оцінені рядки цього скорування."""
    fact_path = product_dir / FACT_TENDER_FILE
    if not fact_path.exists():
        raise IngestError(f"acceptance: не знайдено {fact_path}")
    schema = pl.read_parquet_schema(fact_path)
    defaults = AcceptanceColumns()
    if buyer_rank_column is not None and buyer_rank_column not in schema:
        raise SchemaError(f"acceptance: у {fact_path.name} немає колонки рангу замовника {buyer_rank_column}")

    def present(name: str | None) -> str | None:
        # Відсутня в наборі необов'язкова роль стає None; відсутню обов'язкову відхилить перевірка входу
        return name if name in schema else None

    columns = AcceptanceColumns(
        score=score_column,
        stratum=present(defaults.stratum),
        currency=present(defaults.currency),
        disclosure=present(defaults.disclosure),
        enriched=present(defaults.enriched),
        unavailable_reason=present(defaults.unavailable_reason),
        stratum_percentile=present(_PRODUCT_PERCENTILE),
        buyer_rank=buyer_rank_column or present(DEFAULT_BUYER_RANK_COLUMN),
    )
    selected = [name for name in _role_names(columns) if name in schema]
    exprs: list[pl.Expr] = []
    if _INDICATORS in schema:
        exprs = _explanation_part_exprs(_INDICATORS, amount_features)
    lazy = pl.scan_parquet(fact_path).select(*selected, *exprs)
    inputs = {"fact_tender": fact_path}
    source = _audit_flags(product_dir / TENDER_FEATURES_FILE, audit_flags_path, columns.tender_id)
    if source is not None:
        name, path, flags = source
        lazy = lazy.join(flags, on=columns.tender_id, how="left")
        columns = replace(columns, no_prior_audit=_HISTORY_FLAGS[0], history_censored=_HISTORY_FLAGS[1])
        inputs[name] = path
    frame = lazy.collect(engine="streaming")
    if audit_flags_path is not None:
        uncovered = frame.filter(pl.col(score_column).is_not_null() & pl.col(_HISTORY_FLAGS[0]).is_null()).height
        if uncovered:
            raise SchemaError(
                f"acceptance: {audit_flags_path.name} не містить прапорців для {uncovered} процедур із балом - "
                "файл від іншого скорування; перезапустіть score-support і продуктову збірку"
            )
    found: tuple[str, ...] = ()
    if exprs:
        frame, found = _combine_amount_parts(frame, amount_features, "amount_contribution", "log_odds")
        if found:
            columns = replace(columns, amount_contribution="amount_contribution", log_odds="log_odds")
    return ProductInput(
        frame=frame,
        columns=columns,
        inputs=inputs,
        amount_features_found=found,
        audit_flags_source=source[0] if source is not None else None,
    )


def read_support_bounds(path: Path) -> tuple[int | None, int | None]:
    """Читає межі підтримки support.min_value_kop і support.max_value_kop з JSON-артефакту моделі."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SchemaError(f"acceptance: не вдалося прочитати артефакт моделі {path}") from exc
    support = payload.get("support") if isinstance(payload, dict) else None
    if support is None:
        return None, None
    if not isinstance(support, dict):
        raise SchemaError("acceptance: support в артефакті моделі має бути об'єктом")
    low, high = (_bound_kop(support.get(key), key) for key in _SUPPORT_BOUND_KEYS)
    return low, high


def read_replicas(path: Path) -> tuple[pl.DataFrame, ...]:
    """Розбиває довгу таблицю реплік скорингу (replicate_id, tender_id, score) на окремі репліки за зростанням id."""
    frame = pl.read_parquet(path)
    missing = sorted({_REPLICATE_COLUMN, "tender_id", REPLICA_SCORE_COLUMN} - set(frame.columns))
    if missing:
        raise SchemaError(f"acceptance: у репліках немає колонок {', '.join(missing)}")
    ordered = frame.sort(_REPLICATE_COLUMN, maintain_order=True)
    return tuple(part.drop(_REPLICATE_COLUMN) for part in ordered.partition_by(_REPLICATE_COLUMN, maintain_order=True))


def _audit_flags(
    features_path: Path, audit_flags_path: Path | None, tender_id: str
) -> tuple[str, Path, pl.LazyFrame] | None:
    """Обирає джерело прапорців історії аудитів: окремий файл, далі tender_features, інакше None."""
    if audit_flags_path is not None:
        scan = pl.scan_parquet(audit_flags_path)
        missing = sorted({tender_id, *_HISTORY_FLAGS} - set(scan.collect_schema().names()))
        if missing:
            raise SchemaError(f"acceptance: у файлі прапорців аудиту немає колонок {', '.join(missing)}")
        # Повтор процедури розмножив би рядки при приєднанні
        if not scan.select(pl.col(tender_id).n_unique() == pl.len()).collect().item():
            raise SchemaError(f"acceptance: у файлі прапорців аудиту {tender_id} повторюється")
        flags = [pl.col(name).cast(pl.Float64) for name in _HISTORY_FLAGS]
        return "audit_flags", audit_flags_path, scan.select(tender_id, *flags)
    if not features_path.exists():
        return None
    source = pl.col(_FEATURES).str
    flags = [
        pl.coalesce(
            source.json_path_match(f"$.model_values.{name}.value"), source.json_path_match(f"$.indicator_values.{name}")
        )
        .cast(pl.Float64)
        .alias(name)
        for name in _HISTORY_FLAGS
    ]
    return "tender_features", features_path, pl.scan_parquet(features_path).select(tender_id, *flags)


def _bound_kop(value: object, key: str) -> int | None:
    """Перевіряє межу підтримки: ціле число копійок або відсутнє значення."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"acceptance: support.{key} має бути цілим числом копійок, отримано {value!r}")
    return value


def _scope(
    kind: ScopeKind,
    stratum: str | None,
    population: pl.DataFrame,
    index: int,
    roles: _Roles,
    config: AcceptanceConfig,
    replicas: tuple[pl.DataFrame, ...],
) -> ScopeReport:
    """У страті перераховує ранг після відбору, як API; глобальний ранг застосовує лише до загального списку."""
    # Тайбрейк tender_id DESC - той самий, що в buyer_rank і в типовому сортуванні продуктової вітрини
    ranked = population.sort([SCORE, TID], descending=[True, True], maintain_order=True)
    shown = population.sort([PERCENTILE, SCORE, TID], descending=[True, True, True], maintain_order=True)
    product_rank = roles.has_buyer_rank and kind is ScopeKind.OVERALL
    if product_rank:
        rank = pl.col(BUYER_RANK)
        keep = rank.is_null() | (rank <= config.buyer_display_cap)
        deduplicated, product = ranked.filter(keep), shown.filter(keep)
    else:
        product = _deduplicated(shown, config.buyer_display_cap)
        deduplicated = ranked.filter(pl.col(TID).is_in(product.get_column(TID).implode()))
    lists = {ListKind.RAW: ranked, ListKind.DEDUPLICATED: deduplicated, ListKind.PRODUCT: product}
    # Окреме зерно контролю для кожної пари сукупність-топ: повторний прогін дає ті самі числа
    tops = tuple(
        _top(
            population,
            lists[list_kind],
            k,
            list_kind,
            (config.seed, index, k, position),
            roles,
            config,
            replicas,
            product_rank=product_rank,
        )
        for k in config.ks
        for position, list_kind in enumerate(ListKind)
    )
    criteria = (
        metrics.spearman_criterion(population, config.spearman_abs_max),
        metrics.amount_share_criterion(population, config.amount_share_max, has_contributions=roles.has_contributions),
    )
    return ScopeReport(kind, stratum, population.height, criteria, tops)


def _top(
    population: pl.DataFrame,
    ranked: pl.DataFrame,
    k: int,
    list_kind: ListKind,
    seed: tuple[int, ...],
    roles: _Roles,
    config: AcceptanceConfig,
    replicas: tuple[pl.DataFrame, ...],
    *,
    product_rank: bool,
) -> TopReport:
    """Обчислює критерії одного списку топ-K."""
    top = ranked.head(k)
    covers = not top.is_empty() and top.height >= population.height
    empty = EMPTY_TOP if top.is_empty() else None
    compared = empty or (TOP_IS_POPULATION if covers else None)
    main_ids = frozenset(top.get_column(TID).to_list())
    replica_ids = [
        _replica_top(population, replica, k, list_kind, config.buyer_display_cap, product_rank=product_rank)
        for replica in replicas
    ]
    deduplication = None
    if list_kind is not ListKind.RAW:
        deduplication = DeduplicationBasis.PRODUCT_BUYER_RANK if product_rank else DeduplicationBasis.RANK_WITHIN_SCOPE
    criteria = (
        metrics.outside_support_criterion(top, config.outside_support_max, roles.support_basis, blocked=empty),
        *metrics.month_criteria(top, population, config, blocked=compared, seed=seed),
        metrics.missing_history_criterion(
            top,
            population,
            config.missing_history_diff_max,
            available=roles.has_history,
            blocked=compared,
            replicates=config.null_replicates,
            seed=seed,
        ),
        metrics.enriched_criterion(
            top,
            population,
            config.enriched_ratio_max,
            available=roles.has_enriched,
            blocked=compared,
            replicates=config.null_replicates,
            seed=seed,
        ),
        *metrics.buyer_criteria(top, config.max_per_buyer.get(k), blocked=empty),
        metrics.distinct_scores_criterion(top, population, config.min_distinct_scores, blocked=empty),
        metrics.jaccard_criterion(main_ids, replica_ids, config.jaccard_min.get(k), blocked=compared),
    )
    return TopReport(k, list_kind, top.height, covers, deduplication, criteria)


def _deduplicated(ranked: pl.DataFrame, cap: int) -> pl.DataFrame:
    """Лишає не більше cap найвищих процедур кожного замовника; процедури без замовника не обмежуються."""
    rank = pl.int_range(pl.len()).over(BUYER).alias(_RANK)
    return ranked.with_columns(rank).filter(pl.col(BUYER).is_null() | (pl.col(_RANK) < cap)).drop(_RANK)


def _replica_top(
    population: pl.DataFrame, replica: pl.DataFrame, k: int, list_kind: ListKind, cap: int, *, product_rank: bool
) -> frozenset[str]:
    """Будує топ репліки з глобальним рангом замовника загалом і локальним рангом у страті."""
    joined = population.select(TID, BUYER).join(replica, on=TID, how="inner")
    key = [_REPLICA_PERCENTILE, _REPLICA_SCORE, TID]
    shown = joined.sort(key, descending=[True] * len(key), maintain_order=True)
    ranked = (
        shown
        if list_kind is ListKind.PRODUCT
        else joined.sort([_REPLICA_SCORE, TID], descending=[True, True], maintain_order=True)
    )
    if list_kind is not ListKind.RAW:
        if product_rank:
            ranked = ranked.filter(pl.col(BUYER).is_null() | (pl.col(_REPLICA_RANK) < cap))
        else:
            kept = _deduplicated(shown, cap).get_column(TID).implode()
            ranked = ranked.filter(pl.col(TID).is_in(kept))
    return frozenset(ranked.head(k).get_column(TID).to_list())


def _prepare(frame: pl.DataFrame, columns: AcceptanceColumns, config: AcceptanceConfig) -> tuple[pl.DataFrame, _Roles]:
    """Перевіряє схему входу й зводить ролі до внутрішніх колонок."""
    missing = [name for name in _role_names(columns) if name not in frame.columns]
    if missing:
        raise SchemaError(f"acceptance: у вхідних даних немає колонок {', '.join(missing)}")
    _check_dtypes(frame, columns)
    if frame.get_column(columns.tender_id).n_unique() != frame.height:
        raise SchemaError(f"acceptance: {columns.tender_id} повторюється, топ рахував би процедуру кілька разів")
    kop = (pl.col(columns.tender_value) * _KOPIYKY_PER_UAH).cast(pl.Int64)
    if frame.select((kop < 0).any()).item():
        raise SchemaError(f"acceptance: {columns.tender_value} містить від'ємні суми")
    is_uah = pl.col(columns.currency).eq_missing(_UAH) if columns.currency is not None else pl.lit(value=True)
    outside, basis = _outside_support(columns, config)
    has_history = columns.no_prior_audit is not None and columns.history_censored is not None
    has_contributions = columns.amount_contribution is not None and columns.log_odds is not None
    # log1p суми в гривнях - те саме визначення log_amount, що й в ознаці моделі
    log_amount = pl.when(is_uah & pl.col(KOP).is_not_null()).then(
        (pl.col(KOP).cast(pl.Float64) / _KOPIYKY_PER_UAH).log1p()
    )
    prepared = frame.with_columns(kop.alias(KOP)).select(
        pl.col(columns.tender_id).alias(TID),
        pl.col(columns.score).cast(pl.Float64).alias(SCORE),
        _optional(columns.stratum, pl.String).alias(STRATUM),
        _optional(columns.stratum_percentile, pl.Float64).alias(PERCENTILE),
        _month(frame, columns.regime_date).alias(MONTH),
        pl.col(KOP),
        log_amount.alias(LOG_AMOUNT),
        pl.col(columns.buyer_id).alias(BUYER),
        _optional(columns.enriched, pl.Boolean).alias(ENRICHED),
        _optional(columns.buyer_rank, pl.Int64).alias(BUYER_RANK),
        outside.alias(OUTSIDE),
        _history(columns).alias(MISSING_HISTORY),
        _optional(columns.amount_contribution if has_contributions else None, pl.Float64).alias(AMOUNT_CONTRIBUTION),
        _optional(columns.log_odds if has_contributions else None, pl.Float64).alias(LOG_ODDS),
    )
    roles = _Roles(
        has_enriched=columns.enriched is not None,
        has_history=has_history,
        has_contributions=has_contributions,
        has_buyer_rank=columns.buyer_rank is not None,
        has_percentile=columns.stratum_percentile is not None,
        support_basis=basis,
    )
    return prepared, roles


def _check_dtypes(frame: pl.DataFrame, columns: AcceptanceColumns) -> None:
    """Відхиляє типи, з якими критерії дали б тихо хибний результат."""
    schema = frame.schema
    value = schema[columns.tender_value]
    # Гроші лише точним десятковим типом у гривнях: float спотворив би межі підтримки
    if not isinstance(value, pl.Decimal) or (value.scale or 0) > _MAX_MONEY_SCALE:
        raise SchemaError(f"acceptance: {columns.tender_value} має бути Decimal у гривнях до копійок, отримано {value}")
    strings = (columns.tender_id, columns.buyer_id, columns.stratum, columns.currency, columns.disclosure)
    wrong = [name for name in strings if name is not None and schema[name] != pl.String]
    numeric = (
        columns.score,
        columns.stratum_percentile,
        columns.no_prior_audit,
        columns.history_censored,
        columns.amount_contribution,
        columns.log_odds,
    )
    wrong += [
        name for name in numeric if name is not None and not (schema[name].is_numeric() or schema[name] == pl.Boolean)
    ]
    if columns.buyer_rank is not None and not schema[columns.buyer_rank].is_integer():
        wrong.append(columns.buyer_rank)
    if columns.enriched is not None and schema[columns.enriched] != pl.Boolean:
        wrong.append(columns.enriched)
    if not schema[columns.regime_date].is_temporal():
        wrong.append(columns.regime_date)
    if wrong:
        raise SchemaError(f"acceptance: неочікуваний тип колонок {', '.join(wrong)}")


def _outside_support(columns: AcceptanceColumns, config: AcceptanceConfig) -> tuple[pl.Expr, tuple[str, ...]]:
    """Ознака поза областю підтримки: причина недоступності бала, режим розкриття, валюта й межі суми."""
    conditions = [pl.col(KOP).is_null()]
    basis: list[str] = []
    if columns.unavailable_reason is not None:
        conditions.append(pl.col(columns.unavailable_reason).is_not_null())
        basis.append(columns.unavailable_reason)
    if columns.disclosure is not None:
        conditions.append(pl.col(columns.disclosure).ne_missing(DisclosureRegime.MANDATORY.value))
        basis.append(columns.disclosure)
    if columns.currency is not None:
        conditions.append(pl.col(columns.currency).ne_missing(_UAH))
        basis.append(columns.currency)
    if config.support_min_kop is not None:
        conditions.append(pl.col(KOP) < config.support_min_kop)
        basis.append("support_min_kop")
    if config.support_max_kop is not None:
        conditions.append(pl.col(KOP) > config.support_max_kop)
        basis.append("support_max_kop")
    # Невідоме значення будь-якої умови не доводить належності до підтримки
    return pl.any_horizontal(conditions).fill_null(value=True), tuple(basis)


def _month(frame: pl.DataFrame, column: str) -> pl.Expr:
    """Календарний місяць процедури за київським часом."""
    dtype = frame.schema[column]
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return pl.col(column).dt.convert_time_zone(_KYIV).dt.month()
    return pl.col(column).dt.month()


def _history(columns: AcceptanceColumns) -> pl.Expr:
    """Одночасно «перевірок не було» і «історія цензурована»; без обох ознак - null."""
    if columns.no_prior_audit is None or columns.history_censored is None:
        return pl.lit(None, dtype=pl.Boolean)
    no_prior = pl.col(columns.no_prior_audit).cast(pl.Float64) == 1.0
    return no_prior & (pl.col(columns.history_censored).cast(pl.Float64) == 1.0)


def _optional(name: str | None, dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
    """Колонка ролі або null-стовпець, якщо ролі у вхідних даних немає."""
    return pl.col(name).cast(dtype) if name is not None else pl.lit(None, dtype=dtype)


def _role_names(columns: AcceptanceColumns) -> list[str]:
    """Імена колонок усіх заданих ролей."""
    return [value for role in fields(columns) if isinstance(value := getattr(columns, role.name), str)]


def _prepare_replica(replica: pl.DataFrame, tender_id: str, scored: pl.DataFrame) -> pl.DataFrame:
    """Перераховує процентиль і ранг замовника з балів репліки за тим самим ключем, що й вітрина."""
    missing = sorted({tender_id, REPLICA_SCORE_COLUMN} - set(replica.columns))
    if missing:
        raise SchemaError(f"acceptance: у репліці скорингу немає колонок {', '.join(missing)}")
    if replica.get_column(tender_id).n_unique() != replica.height:
        raise SchemaError(f"acceptance: у репліці скорингу {tender_id} повторюється")
    scores = replica.select(
        pl.col(tender_id).alias(TID), pl.col(REPLICA_SCORE_COLUMN).cast(pl.Float64).alias(_REPLICA_SCORE)
    ).filter(pl.col(_REPLICA_SCORE).is_not_null() & pl.col(_REPLICA_SCORE).is_not_nan())
    key = [_REPLICA_PERCENTILE, _REPLICA_SCORE, TID]
    ranked = (
        scored.select(TID, BUYER, STRATUM)
        .join(scores, on=TID, how="inner")
        .with_columns(_percent_rank(_REPLICA_SCORE).alias(_REPLICA_PERCENTILE))
        .sort(key, descending=[True] * len(key), maintain_order=True)
    )
    return ranked.select(
        TID, _REPLICA_SCORE, _REPLICA_PERCENTILE, pl.int_range(pl.len()).over(BUYER).alias(_REPLICA_RANK)
    )


def _percent_rank(score: str) -> pl.Expr:
    """percent_rank бала за зростанням у страті, як у вітрині: (ранг - 1) / (n - 1), рівні бали - мінімальний ранг."""
    size = pl.len().over(STRATUM).cast(pl.Float64)
    rank = pl.col(score).rank("min").over(STRATUM).cast(pl.Float64)
    # Страта з однієї процедури має процентиль 0, як percent_rank у DuckDB
    return pl.when(size > 1).then((rank - 1.0) / (size - 1.0)).otherwise(pl.lit(0.0))


def _explanation_part_exprs(indicators_column: str, amount_features: Sequence[str]) -> list[pl.Expr]:
    """Вирази внесків ознак суми й log-odds із JSON-розкладу бала."""
    source = pl.col(indicators_column)
    parts = [
        source.str.json_path_match(f"$.contributions.{name}.contribution").cast(pl.Float64).alias(f"{_AMOUNT_PART}{i}")
        for i, name in enumerate(amount_features)
    ]
    return [*parts, source.str.json_path_match("$.raw_score").cast(pl.Float64).alias(f"{_AMOUNT_PART}log_odds")]


def _combine_amount_parts(
    frame: pl.DataFrame, amount_features: Sequence[str], amount_name: str, log_odds_name: str
) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """Сумує внески ознак суми, наявних у розкладі; ознака без жодного внеску вважається відсутньою в моделі."""
    names = [f"{_AMOUNT_PART}{i}" for i in range(len(amount_features))]
    present = [name for name in names if frame.get_column(name).null_count() < frame.height]
    found = tuple(feature for feature, name in zip(amount_features, names, strict=True) if name in present)
    log_odds = pl.col(f"{_AMOUNT_PART}log_odds")
    # Відсутність окремої ознаки суми в розкладі рядка означає нульовий внесок, а не невідомий бал
    amount = pl.when(log_odds.is_not_null()).then(pl.sum_horizontal(*present) if present else pl.lit(0.0))
    combined = frame.with_columns(amount.alias(amount_name), log_odds.alias(log_odds_name)).drop(
        *names, f"{_AMOUNT_PART}log_odds"
    )
    return combined, found


def _status_lists(labelled: tuple[tuple[str, Criterion], ...], counts: dict[CriterionStatus, int]) -> dict[str, Any]:
    """Лічильники статусів і шляхи провалених та необчислених критеріїв."""
    return {
        "counts": {status.value: count for status, count in counts.items()},
        "failed": [path for path, item in labelled if item.status is CriterionStatus.FAIL],
        "not_computed": [path for path, item in labelled if item.status is CriterionStatus.NOT_COMPUTED],
    }


def _criterion_payload(criterion: Criterion) -> dict[str, Any]:
    """Серіалізує критерій у JSON-сумісний словник."""
    return {
        "name": criterion.name,
        "value": criterion.value,
        "threshold": criterion.threshold,
        "comparator": criterion.comparator.value if criterion.comparator is not None else None,
        "status": criterion.status.value,
        "reason": criterion.reason,
        "details": dict(criterion.details),
    }
