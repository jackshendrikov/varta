import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import duckdb
import polars as pl
import structlog

from varta.core.exceptions import SchemaError
from varta.core.pipeline import git_state
from varta.core.sql_utils import as_literal
from varta.db.watchlist_schema import CONTEXT_COPY, WATCHLIST_COPY
from varta.domain.indicators.bunching import nearest_threshold
from varta.domain.indicators.supplier_history import left_censor_window
from varta.domain.indicators.watchlist import DEFAULT_RULES, RuleState, WatchlistRules, assess
from varta.domain.thresholds import ThresholdResolver, decree1178_start
from varta.services.etl._product_models import ProductFile
from varta.services.etl._product_strata import AMOUNT_BAND_LABELS, UNKNOWN_BAND_LABEL, amount_bands
from varta.services.etl._watchlist_models import (
    MANIFEST_NAME,
    WATCHLIST_TABLE_NAME,
    WatchlistManifest,
    WatchlistParameters,
    WatchlistRulesSpec,
)
from varta.services.etl._watchlist_sources import read_overlay, stage_sources, validate_feature_keys
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.external import load_threshold_rows

BASE_FILES: Final = ("fact_tender", "tender_features", "tender_series", "series_members")
OUTPUT_FILE: Final = f"{WATCHLIST_TABLE_NAME}.parquet"
CONTEXT_FILE: Final = CONTEXT_COPY.file_name
# Смуга суми, у якій розкриття обов'язкове, а модель бал не обчислює: для неї покриття звітується окремо
FOCUS_BAND_KOP: Final = (5_000_000, 9_955_000)
FOCUS_BAND_KEY: Final = "focus_50000_99550_uah"
# Рівні типового списку: за ними рахується ранг замовника, а ліміт на замовника відсікає фільтр за buyer_rank
TYPICAL_LEVELS: Final = (1, 2)

_ROOT: Final = Path(__file__).resolve().parents[4]
_KOP_PER_UAH: Final = 100
_UNIT_EPSILON: Final = 1e-9
_FEATURE_TYPES: Final = {
    "series_sum_crosses_threshold": "DOUBLE",
    "in_salient_band_1pct": "DOUBLE",
    "buyer_hhi_window": "DOUBLE",
    "top_supplier_share_window": "DOUBLE",
    "buyer_history_support_365d": "DOUBLE",
    "pair_prior_count_365d": "DOUBLE",
    "pair_window_censored_365d": "DOUBLE",
}
_STATE_SCHEMA: Final = {
    "tender_id": pl.String,
    "i1_state": pl.String,
    "i2_state": pl.String,
    "i3_state": pl.String,
    "i4_state": pl.String,
    "level": pl.Int8,
    "fired_count": pl.Int8,
    "fired_rules": pl.String,
    "i2_threshold_kop": pl.Int64,
}
_OUTPUT_COLUMNS: Final = WATCHLIST_COPY.columns
_LEVEL_LABELS: Final = {1: "I-1", 2: "I-2", 3: "I-3"}
_LEVEL_KEYS: Final = tuple(_LEVEL_LABELS.values())
_STATES: Final = tuple(state.value for state in RuleState)


@dataclass(slots=True, frozen=True)
class WatchlistContext:
    """Містить залежності правил, що походять із довідника порогів: резолвер, межу цензурування й початок режиму."""

    resolver: ThresholdResolver
    deferred_censor_end: date
    mandatory_start: date
    thresholds_sha256: str


@dataclass(slots=True, frozen=True)
class WatchlistOptions:
    """Обмежує пам'ять і тимчасовий диск DuckDB, потоки та розмір пакета оцінювання правил."""

    memory_limit_mb: int = 2048
    threads: int = 2
    batch_rows: int = 100_000
    temp_limit_mb: int = 8192

    def __post_init__(self) -> None:
        """Відхиляє параметри, що зробили б збірку неможливою."""
        if self.memory_limit_mb < 128 or self.threads < 1 or self.batch_rows < 1 or self.temp_limit_mb < 128:
            raise SchemaError("Параметри збірки мають бути додатними, пам'ять і тимчасовий диск - не менше 128 МБ")


def watchlist_context(thresholds_path: Path) -> WatchlistContext:
    """Будує залежності правил із довідника порогів тією ж логікою, що й історія замовника."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    return WatchlistContext(
        resolver=resolver,
        deferred_censor_end=left_censor_window(resolver)[1],
        mandatory_start=decree1178_start(thresholds_path),
        thresholds_sha256=file_sha256(thresholds_path),
    )


def builder_digest() -> str:
    """Хешує код збирача й доменні модулі, від яких залежить склад рядків, разом із версіями бібліотек."""
    paths = (
        Path(__file__),
        Path(__file__).with_name("_watchlist_models.py"),
        Path(__file__).with_name("_watchlist_sources.py"),
        _ROOT / "src/varta/db/watchlist_schema.py",
        _ROOT / "src/varta/domain/indicators/watchlist.py",
        _ROOT / "src/varta/domain/indicators/bunching.py",
        _ROOT / "src/varta/domain/indicators/supplier_history.py",
        _ROOT / "src/varta/domain/thresholds.py",
        _ROOT / "src/varta/services/etl/_product_strata.py",
    )
    payload = {
        "source_files": {p.relative_to(_ROOT).as_posix(): file_sha256(p) for p in paths},
        "runtime": {"python": platform.python_version(), "duckdb": duckdb.__version__, "polars": pl.__version__},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def watchlist_id(
    base_dataset_id: str,
    rules: WatchlistRules,
    builder: str,
    thresholds_sha256: str,
    score_refresh_id: str | None = None,
    score_refresh_files: dict[str, str] | None = None,
    base_files: dict[str, str] | None = None,
) -> str:
    """Обчислює ідентичність вітрини за базовим набором, правилами, кодом збирача та довідником порогів."""
    payload = {
        "base_dataset_id": base_dataset_id,
        "rules": asdict(rules),
        "builder": builder,
        "thresholds_sha256": thresholds_sha256,
    }
    if score_refresh_id is not None:
        payload["score_refresh_id"] = score_refresh_id
        payload["score_refresh_files"] = score_refresh_files or {}
    if base_files is not None:
        payload["base_files"] = base_files
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _rules_spec(rules: WatchlistRules) -> WatchlistRulesSpec:
    return WatchlistRulesSpec(
        version=rules.version,
        hhi_min=rules.hhi_min,
        min_buyer_procedures=rules.min_buyer_procedures,
        pair_min=rules.pair_min,
    )


def _read_base(base_dir: Path) -> tuple[str, dict[str, str], dict[str, int], str | None, str | None]:
    """Читає ідентичність базового набору та перевіряє контрольні суми лише тих файлів, що читаються збирачем."""
    try:
        payload = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
        dataset_id = str(payload["dataset_id"])
        declared = {name: ProductFile.model_validate(payload["files"][name]) for name in BASE_FILES}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SchemaError("Базовий продуктовий набір не має валідного manifest") from exc
    hashes: dict[str, str] = {}
    for name in BASE_FILES:
        path = base_dir / f"{name}.parquet"
        if not path.is_file():
            raise SchemaError(f"Відсутній файл базового набору: {name}")
        hashes[name] = file_sha256(path)
        if hashes[name] != declared[name].sha256:
            raise SchemaError(f"Файл базового набору змінився: {name}")
    return (
        dataset_id,
        hashes,
        {name: item.rows for name, item in declared.items()},
        payload.get("model_id"),
        payload.get("model_sha256"),
    )


def _amount_band_sql(column: str) -> str:
    """Будує CASE смуги суми з тих самих меж, що й страти продуктового набору."""
    branches = []
    for label, lower, upper in amount_bands():
        conditions = []
        if lower is not None:
            conditions.append(f"{column} >= {int(lower * _KOP_PER_UAH)}")
        if upper is not None:
            conditions.append(f"{column} < {int(upper * _KOP_PER_UAH)}")
        branches.append(f"WHEN {' AND '.join(conditions)} THEN '{label}'")
    return f"CASE WHEN {column} IS NULL THEN '{UNKNOWN_BAND_LABEL}' {' '.join(branches)} END"


def _scalar(connection: duckdb.DuckDBPyConnection, query: str, params: list[object] | None = None) -> int:
    row = connection.execute(query, params or []).fetchone()
    if row is None or row[0] is None:
        raise SchemaError("Перевірка вітрини індикаторів не повернула результат")
    return int(row[0])


def _require_zero(connection: duckdb.DuckDBPyConnection, query: str, message: str) -> None:
    if _scalar(connection, query):
        raise SchemaError(message)


def _unit_interval(value: float | None) -> float | None:
    """Згладжує шум плаваючої коми на межах [0, 1]; справжнє виведення за межі лишається помилкою правила."""
    if value is None:
        return None
    if -_UNIT_EPSILON <= value < 0.0:
        return 0.0
    if 1.0 < value <= 1.0 + _UNIT_EPSILON:
        return 1.0
    return value


def _integral(name: str, value: float | None) -> int | None:
    """Перетворює ціле значення ознаки з JSON на int; дробове значення означає дефект входу."""
    if value is None:
        return None
    if not math.isfinite(value):
        raise SchemaError(f"Ознака {name} має бути скінченною, отримано {value}")
    whole = int(value)
    if whole != value:
        raise SchemaError(f"Ознака {name} має бути цілою, отримано {value}")
    return whole


def _stage_candidates(connection: duckdb.DuckDBPyConnection, context: WatchlistContext) -> dict[str, int]:
    """Відбирає кандидатів обсягу та зводить воронку відбору однією проєкцією вузьких колонок."""
    schema = {row[0] for row in connection.execute("DESCRIBE fact_source").fetchall()}
    category = "f.category" if "category" in schema else "NULL::VARCHAR"
    legal = "CAST(f.threshold_applied * 100 AS BIGINT)" if "threshold_applied" in schema else "NULL::BIGINT"
    connection.execute(
        "CREATE TABLE cand AS SELECT f.tender_id, "
        "CASE WHEN f.buyer_id IS NULL THEN NULL WHEN length(f.buyer_id) < 8 THEN lpad(f.buyer_id, 8, '0') "
        "ELSE f.buyer_id END AS buyer_id, "
        "f.regime_date, f.region, "
        "CASE WHEN length(f.cpv2) < 2 THEN lpad(f.cpv2, 2, '0') ELSE f.cpv2 END AS cpv2, "
        "CAST(f.tender_value * 100 AS BIGINT) AS value_kop, f.segment = 'A' AS evaluate_rules, "
        f"{category} AS category, CASE WHEN f.currency = 'UAH' THEN {legal} END AS legal_threshold_kop, "
        "f.segment = 'A' AND f.disclosure = 'mandatory' AND f.currency = 'UAH' AND f.regime_date >= ? "
        "AND f.score_final IS NULL AND f.score_unavailable_reason = 'outside_model_support' AS in_scope "
        "FROM fact_source f",
        [context.mandatory_start],
    )
    row = connection.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE segment = 'A'), "
        "COUNT(*) FILTER (WHERE segment = 'A' AND disclosure = 'mandatory'), "
        "COUNT(*) FILTER (WHERE segment = 'A' AND disclosure = 'mandatory' AND currency = 'UAH'), "
        "COUNT(*) FILTER (WHERE segment = 'A' AND disclosure = 'mandatory' AND currency = 'UAH' AND regime_date >= ?), "
        "COUNT(*) FILTER (WHERE segment = 'A' AND disclosure = 'mandatory' AND currency = 'UAH' "
        "AND regime_date >= ? AND score_unavailable_reason = 'outside_model_support'), "
        "COUNT(*) FILTER (WHERE score_final IS NOT NULL) "
        "FROM fact_source",
        [context.mandatory_start, context.mandatory_start],
    ).fetchone()
    if row is None:
        raise SchemaError("Не вдалося зібрати воронку відбору")
    names = ("fact_tender", "segment_a", "mandatory", "uah", "since_mandatory_start", "outside_model_support", "scored")
    return dict(zip(names, (int(v) for v in row), strict=True))


def _stage_inputs(connection: duckdb.DuckDBPyConnection, base_dir: Path) -> None:
    """Приєднує до кандидатів значення ознак із JSON та серію, якорем якої є дата самої процедури."""
    members = as_literal(base_dir / "series_members.parquet")
    series = as_literal(base_dir / "tender_series.parquet")
    structure = json.dumps({"indicator_values": _FEATURE_TYPES})
    log = structlog.get_logger(__name__)
    connection.execute(
        "CREATE VIEW candidate_feature_source AS SELECT * FROM feature_source "
        "WHERE tender_id IN (SELECT tender_id FROM cand WHERE evaluate_rules)"
    )
    validate_feature_keys(connection, tuple(_FEATURE_TYPES))
    log.info("watchlist.features_validated")
    _require_zero(
        connection,
        "SELECT count(*) - count(DISTINCT tender_id) FROM candidate_feature_source",
        "Джерело ознак містить повторний ідентифікатор процедури",
    )
    connection.execute(
        "CREATE TABLE cand_features AS SELECT tender_id, "
        f"json_transform(features, '{structure}').indicator_values AS iv "
        "FROM candidate_feature_source"
    )
    log.info("watchlist.features_staged")
    connection.execute(
        "CREATE TABLE cand_series AS SELECT m.tender_id, s.series_id, s.n_members, "
        "CAST(s.total_value * 100 AS BIGINT) AS total_kop, CAST(s.threshold_value * 100 AS BIGINT) AS threshold_kop "
        f"FROM read_parquet('{members}') m JOIN cand c ON c.tender_id = m.tender_id "
        f"JOIN read_parquet('{series}') s ON s.series_id = m.series_id AND s.as_of = c.regime_date"
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) - COUNT(DISTINCT tender_id) FROM cand_series",
        "Процедура належить кільком серіям з якорем на власну дату",
    )
    log.info("watchlist.series_staged")
    connection.execute(
        "CREATE TABLE cand_inputs AS SELECT c.*, f.tender_id IS NOT NULL AS has_features, "
        "f.iv.series_sum_crosses_threshold AS i1_raw, f.iv.in_salient_band_1pct AS i2_raw, "
        "f.iv.buyer_hhi_window AS buyer_hhi_window, f.iv.top_supplier_share_window AS top_supplier_share_window, "
        "f.iv.buyer_history_support_365d AS support_raw, f.iv.pair_prior_count_365d AS pair_prior_raw, "
        "f.iv.pair_window_censored_365d AS pair_censored_raw, "
        "s.series_id, s.n_members AS series_n_members, s.total_kop AS series_total_kop, "
        "s.threshold_kop AS series_threshold_kop "
        "FROM cand c LEFT JOIN cand_features f USING (tender_id) LEFT JOIN cand_series s USING (tender_id)"
    )


def _assess_batches(
    connection: duckdb.DuckDBPyConnection,
    parts: Path,
    context: WatchlistContext,
    rules: WatchlistRules,
    batch_rows: int,
) -> None:
    """Застосовує предметні правила до кандидатів пакетами й зберігає стани окремими Parquet-частинами."""
    ladders: dict[date, tuple[int, ...]] = {}
    reader = connection.cursor()
    reader.execute(
        "SELECT tender_id, regime_date, value_kop, i1_raw, i2_raw, buyer_hhi_window, support_raw, pair_prior_raw "
        "FROM cand_inputs"
    )
    written = 0
    while True:
        rows = reader.fetchmany(batch_rows)
        if not rows and written:
            break
        columns: dict[str, list[Any]] = {name: [] for name in _STATE_SCHEMA}
        for tender_id, day, value_kop, i1, i2, hhi, support, pair_prior in rows:
            verdict = assess(
                series_sum_crosses_threshold=_integral("series_sum_crosses_threshold", i1),
                in_salient_band_1pct=_integral("in_salient_band_1pct", i2),
                buyer_hhi_window=_unit_interval(hhi),
                buyer_history_support_365d=_integral("buyer_history_support_365d", support),
                pair_prior_count_365d=_integral("pair_prior_count_365d", pair_prior),
                regime_date=day,
                deferred_censor_end=context.deferred_censor_end,
                rules=rules,
            )
            threshold: int | None = None
            if verdict.i2 is RuleState.FIRED and value_kop is not None:
                if day not in ladders:
                    ladders[day] = context.resolver.salient_thresholds(day)
                threshold = nearest_threshold(value_kop, ladders[day])
            columns["tender_id"].append(tender_id)
            columns["i1_state"].append(verdict.i1.value)
            columns["i2_state"].append(verdict.i2.value)
            columns["i3_state"].append(verdict.i3.value)
            columns["i4_state"].append(verdict.i4.value)
            columns["level"].append(None if verdict.level is None else int(verdict.level))
            columns["fired_count"].append(verdict.fired_count)
            columns["fired_rules"].append(json.dumps(list(verdict.fired_rules)))
            columns["i2_threshold_kop"].append(threshold)
        pl.DataFrame(columns, schema=_STATE_SCHEMA).write_parquet(
            parts / f"part_{written:06d}.parquet", compression="zstd"
        )
        written += 1
        if not rows:
            break


def _assemble(connection: duckdb.DuckDBPyConnection, parts: Path) -> None:
    """З'єднує стани правил із входами та будує підсумкову таблицю черги з рангом замовника й позицією."""
    pattern = as_literal(parts / "part_*.parquet")
    connection.execute(f"CREATE TABLE assessed AS SELECT * FROM read_parquet('{pattern}')")
    _require_zero(
        connection,
        "SELECT (SELECT COUNT(*) FROM cand_inputs) - (SELECT COUNT(*) FROM assessed)",
        "Кількість оцінених процедур не збігається з кількістю кандидатів",
    )
    connection.execute(
        "CREATE TABLE card_all AS SELECT c.*, a.i1_state, a.i2_state, a.i3_state, a.i4_state, a.level, "
        "a.fired_count, a.fired_rules, a.i2_threshold_kop FROM cand_inputs c JOIN assessed a USING (tender_id)"
    )
    connection.execute("CREATE VIEW cand_all AS SELECT * FROM card_all WHERE in_scope")
    _validate_series_coverage(connection)
    order = "level, fired_count DESC, regime_date DESC, tender_id"
    typical = ", ".join(str(level) for level in TYPICAL_LEVELS)
    connection.execute(
        "CREATE TABLE ranked AS SELECT *, ROW_NUMBER() OVER (ORDER BY "
        f"{order}) AS queue_position, "
        f"CASE WHEN level IN ({typical}) AND buyer_id IS NOT NULL THEN ROW_NUMBER() OVER ("
        f"PARTITION BY buyer_id, level IN ({typical}) ORDER BY {order}) END AS buyer_rank "
        "FROM cand_all WHERE level IS NOT NULL"
    )
    _require_zero(
        connection, "SELECT COUNT(*) FROM ranked WHERE value_kop IS NULL", "Рядок черги не має суми очікуваної вартості"
    )
    connection.execute(
        "CREATE TABLE series_lists AS SELECT series_id, to_json(list(tender_id ORDER BY tender_id))::VARCHAR "
        "AS member_ids FROM series_members_view "
        "WHERE series_id IN (SELECT series_id FROM card_all WHERE i1_state = 'fired') GROUP BY series_id"
    )


def _validate_series_coverage(connection: duckdb.DuckDBPyConnection) -> None:
    """Зупиняє публікацію, якщо більше 1 % спрацьованих I1 у черзі не мають серії."""
    row = connection.execute(
        "SELECT count(*), count(*) FILTER (WHERE series_id IS NULL) FROM cand_all WHERE i1_state = 'fired'"
    ).fetchone()
    if row is None:
        raise SchemaError("Не вдалося перевірити повноту пояснення I1")
    total, missing = int(row[0]), int(row[1])
    share = _share(missing, total)
    structlog.get_logger(__name__).info("watchlist.series_coverage", fired=total, without_series=missing, share=share)
    if missing * 100 > total:
        raise SchemaError(
            f"I1 без серії: {missing} з {total} ({missing / total:.2%}); перевищено 1 %, публікацію зупинено"
        )


def _export(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    """Експортує чергу у Parquet у порядку позиції; суми лишаються цілими копійками."""
    band = _amount_band_sql("r.value_kop")
    # Підстава порога: смуга під порогом має пріоритет, інакше береться поріг серії; без порога пояснення порожнє
    connection.execute(
        "CREATE TABLE basis AS SELECT r.*, "
        "CASE WHEN r.i2_state = 'fired' AND r.i2_threshold_kop IS NOT NULL THEN 'band' "
        "WHEN r.i1_state = 'fired' AND r.series_threshold_kop > 0 THEN 'series' END AS threshold_basis "
        "FROM card_all r"
    )
    connection.execute(
        "CREATE TABLE card_output AS SELECT r.tender_id, r.buyer_id, r.regime_date, r.region, r.cpv2, "
        f"{band} AS amount_band, r.value_kop AS tender_value_kop, CAST(r.level AS SMALLINT) AS level, "
        "CAST(r.fired_count AS SMALLINT) AS fired_count, r.i1_state, r.i2_state, r.i3_state, r.i4_state, "
        "r.fired_rules, "
        "CASE r.threshold_basis WHEN 'band' THEN r.i2_threshold_kop WHEN 'series' THEN r.series_threshold_kop "
        "END AS threshold_amount_kop, r.threshold_basis, "
        "CASE r.threshold_basis WHEN 'band' THEN r.value_kop::DOUBLE / r.i2_threshold_kop "
        "WHEN 'series' THEN r.series_total_kop::DOUBLE / r.series_threshold_kop END AS value_to_threshold_ratio, "
        "CASE WHEN r.i1_state = 'fired' THEN r.series_id END AS series_id, "
        "CASE WHEN r.i1_state = 'fired' THEN r.series_total_kop END AS series_total_kop, "
        "CASE WHEN r.i1_state = 'fired' THEN r.series_n_members END AS series_n_members, "
        "l.member_ids AS series_member_ids, "
        "r.buyer_hhi_window, r.top_supplier_share_window, CAST(r.support_raw AS BIGINT) AS buyer_procedures_365d, "
        "CAST(r.pair_prior_raw AS BIGINT) AS pair_prior_count_365d, r.pair_censored_raw = 1 AS pair_censored_365d, "
        "CASE WHEN r.i1_state = 'fired' THEN r.series_threshold_kop END AS series_threshold_kop, "
        "CASE WHEN r.i1_state = 'fired' AND r.series_threshold_kop > 0 "
        "THEN r.series_total_kop::DOUBLE / r.series_threshold_kop END AS series_value_to_threshold_ratio, "
        "r.category, r.legal_threshold_kop, CASE WHEN r.legal_threshold_kop > 0 "
        "THEN r.value_kop::DOUBLE / r.legal_threshold_kop END AS legal_value_to_threshold_ratio "
        "FROM basis r LEFT JOIN series_lists l ON l.series_id = CASE WHEN r.i1_state = 'fired' THEN r.series_id END"
    )
    connection.execute(
        "CREATE TABLE output AS SELECT c.*, r.buyer_rank, r.queue_position FROM card_output c "
        "JOIN ranked r USING (tender_id)"
    )
    columns = ", ".join(_OUTPUT_COLUMNS)
    connection.execute(
        f"COPY (SELECT {columns} FROM output ORDER BY queue_position) "
        f"TO '{as_literal(path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    card_columns = ", ".join(CONTEXT_COPY.columns)
    connection.execute(
        f"COPY (SELECT {card_columns} FROM card_output ORDER BY tender_id) "
        f"TO '{as_literal(path.with_name(CONTEXT_FILE))}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    return _scalar(connection, "SELECT COUNT(*) FROM output")


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _coverage(connection: duckdb.DuckDBPyConnection, funnel: dict[str, int]) -> dict[str, object]:
    """Зводить покриття для всіх кандидатів обсягу до фільтра за рівнем, а також склад самої черги."""
    total = _scalar(connection, "SELECT COUNT(*) FROM cand_all")
    candidates = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(value_kop), 0), COUNT(*) FILTER (WHERE NOT has_features), "
        "COUNT(*) FILTER (WHERE value_kop IS NULL) FROM cand_all"
    ).fetchone()
    if candidates is None:
        raise SchemaError("Порожній результат покриття кандидатів")
    band = _amount_band_sql("value_kop")
    band_rows: dict[str, dict[str, int]] = {
        label: {"n": 0, "sum_kop": 0, "I-1": 0, "I-2": 0, "I-3": 0, "none": 0}
        for label in (*AMOUNT_BAND_LABELS, UNKNOWN_BAND_LABEL)
    }
    for label, level, count, amount in connection.execute(
        f"SELECT {band} AS band, level, COUNT(*), COALESCE(SUM(value_kop), 0) FROM cand_all GROUP BY ALL"
    ).fetchall():
        entry = band_rows[label]
        entry["n"] += int(count)
        entry["sum_kop"] += int(amount)
        entry["none" if level is None else _LEVEL_LABELS[int(level)]] = int(count)
    bands = {
        label: {"n": item["n"], "sum_kop": item["sum_kop"], "levels": {k: item[k] for k in (*_LEVEL_KEYS, "none")}}
        for label, item in band_rows.items()
    }
    low, high = FOCUS_BAND_KOP
    focus = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(value_kop), 0), COUNT(*) FILTER (WHERE level IS NOT NULL) FROM cand_all "
        "WHERE value_kop >= ? AND value_kop < ?",
        [low, high],
    ).fetchone()
    if focus is None:
        raise SchemaError("Порожній результат покриття смуги")
    levels: dict[str, dict[str, object]] = {}
    for label, number in (*((v, k) for k, v in _LEVEL_LABELS.items()), ("none", None)):
        count = _scalar(connection, "SELECT COUNT(*) FROM cand_all WHERE level IS NOT DISTINCT FROM ?", [number])
        levels[label] = {"n": count, "share": _share(count, total)}
    rules: dict[str, dict[str, object]] = {}
    for rule in ("i1", "i2", "i3", "i4"):
        counts = {
            state: _scalar(connection, f"SELECT COUNT(*) FROM cand_all WHERE {rule}_state = ?", [state])
            for state in _STATES
        }
        rules[rule.upper()] = {**counts, **{f"{state}_share": _share(count, total) for state, count in counts.items()}}
    i1_fired = _scalar(connection, "SELECT COUNT(*) FROM cand_all WHERE i1_state = 'fired'")
    i1_orphans = _scalar(connection, "SELECT COUNT(*) FROM cand_all WHERE i1_state = 'fired' AND series_id IS NULL")
    queue = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT buyer_id), MAX(buyer_rank), "
        "COUNT(*) FILTER (WHERE buyer_rank <= 3 OR (buyer_id IS NULL AND level IN (1, 2))), "
        "MAX(series_n_members), quantile_cont(series_n_members, 0.99) FROM output"
    ).fetchone()
    if queue is None:
        raise SchemaError("Порожній результат покриття черги")
    return {
        "funnel": funnel,
        "candidates": {
            "n": int(candidates[0]),
            "sum_kop": int(candidates[1]),
            "without_features_row": int(candidates[2]),
            "without_value": int(candidates[3]),
        },
        "amount_bands": bands,
        FOCUS_BAND_KEY: {"n": int(focus[0]), "sum_kop": int(focus[1]), "in_queue": int(focus[2])},
        "levels": levels,
        "rules": rules,
        "i1_series": {
            "fired": i1_fired,
            "without_series": i1_orphans,
            "without_series_share": _share(i1_orphans, i1_fired),
        },
        "queue": {
            "rows": int(queue[0]),
            "buyers": int(queue[1]),
            "max_buyer_rank": None if queue[2] is None else int(queue[2]),
            "rows_buyer_rank_le_3": int(queue[3]),
            "series_max_members": None if queue[4] is None else int(queue[4]),
            "series_p99_members": None if queue[5] is None else float(queue[5]),
        },
    }


def build_watchlist(
    base_dir: Path,
    output_root: Path,
    context: WatchlistContext,
    options: WatchlistOptions | None = None,
    rules: WatchlistRules = DEFAULT_RULES,
    *,
    score_refresh_manifest: Path | None = None,
) -> Path:
    """Будує вітрину індикаторів над опублікованим набором, не змінюючи сам набір, і публікує її атомарно."""
    options = options or WatchlistOptions()
    log = structlog.get_logger(__name__)
    base_id, base_hashes, base_rows, model_id, model_sha = _read_base(base_dir)
    overlay = read_overlay(score_refresh_manifest, base_id)
    builder = builder_digest()
    identity = watchlist_id(
        base_id,
        rules,
        builder,
        context.thresholds_sha256,
        overlay.delta_id if overlay else None,
        overlay.hashes if overlay else None,
        base_hashes,
    )
    destination = output_root / f"watchlist_{identity}"
    if destination.resolve().is_relative_to(base_dir.resolve()):
        raise SchemaError("Вітрина індикаторів має зберігатися окремо від базового набору")
    if destination.exists():
        verify_watchlist_bundle(destination)
        log.info("watchlist.already_built", watchlist_id=identity)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output_root) as temporary:
        stage = Path(temporary)
        bundle = stage / "bundle"
        parts = stage / "parts"
        spill = stage / "spill"
        for directory in (bundle, parts, spill):
            directory.mkdir()
        try:
            with duckdb.connect(
                str(stage / "work.duckdb"),
                config={
                    "memory_limit": f"{options.memory_limit_mb}MB",
                    "threads": options.threads,
                    "temp_directory": str(spill),
                    "max_temp_directory_size": f"{options.temp_limit_mb}MB",
                    "preserve_insertion_order": False,
                },
            ) as connection:
                connection.execute("SET TimeZone='Europe/Kyiv'")
                stage_sources(connection, base_dir, overlay)
                members = as_literal(base_dir / "series_members.parquet")
                connection.execute(f"CREATE VIEW series_members_view AS SELECT * FROM read_parquet('{members}')")
                funnel = _stage_candidates(connection, context)
                log.info("watchlist.candidates", **funnel)
                _stage_inputs(connection, base_dir)
                log.info("watchlist.inputs_staged")
                _assess_batches(connection, parts, context, rules, options.batch_rows)
                _assemble(connection, parts)
                rows = _export(connection, bundle / OUTPUT_FILE)
                coverage = _coverage(connection, funnel)
        except (duckdb.Error, pl.exceptions.PolarsError, OSError) as exc:
            raise SchemaError(
                f"Вітрину індикаторів не зібрано; готовий набір не опубліковано.\n{type(exc).__name__}: {exc}"
            ) from exc
        sha, dirty, _ = git_state()
        manifest = WatchlistManifest(
            watchlist_id=identity,
            base_dataset_id=base_id,
            rules=_rules_spec(rules),
            builder_sha256=builder,
            thresholds_sha256=context.thresholds_sha256,
            deferred_censor_end=context.deferred_censor_end,
            mandatory_start=context.mandatory_start,
            base_files=base_hashes,
            base_rows=base_rows,
            score_refresh_id=overlay.delta_id if overlay else None,
            score_refresh_files=overlay.hashes if overlay else {},
            source_model_id=overlay.model_id if overlay else model_id,
            source_model_sha256=overlay.model_sha256 if overlay else model_sha,
            files={
                WATCHLIST_TABLE_NAME: ProductFile(sha256=file_sha256(bundle / OUTPUT_FILE), rows=rows),
                CONTEXT_COPY.name: ProductFile(
                    sha256=file_sha256(bundle / CONTEXT_FILE), rows=base_rows["fact_tender"]
                ),
            },
            counters=_counters(coverage),
            coverage=coverage,
            git_sha=sha,
            git_dirty=dirty,
            parameters=WatchlistParameters(
                memory_limit_mb=options.memory_limit_mb,
                threads=options.threads,
                batch_rows=options.batch_rows,
                temp_limit_mb=options.temp_limit_mb,
            ),
            built_at=datetime.now(UTC),
        )
        (bundle / MANIFEST_NAME).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        verify_watchlist_bundle(bundle)
        bundle.rename(destination)
    return destination


def _counters(coverage: dict[str, Any]) -> dict[str, int]:
    """Виносить ключові лічильники в маніфест окремо від вкладеного покриття."""
    return {
        "candidates": coverage["candidates"]["n"],
        "queue_rows": coverage["queue"]["rows"],
        "i1_fired": coverage["i1_series"]["fired"],
        "i1_without_series": coverage["i1_series"]["without_series"],
        **{f"level_{label.lower().replace('-', '')}": item["n"] for label, item in coverage["levels"].items()},
    }


def unobserved_rules(manifest: WatchlistManifest) -> list[str]:
    """Повертає правила, що не мають жодного відомого значення: ознака, імовірно, відсутня у вхідних даних."""
    rules = manifest.coverage.get("rules")
    if not isinstance(rules, dict) or not manifest.counters.get("candidates"):
        return []
    return sorted(name for name, item in rules.items() if item["fired"] + item["not_fired"] == 0)


def verify_watchlist_bundle(directory: Path) -> WatchlistManifest:
    """Перевіряє цілісність каталогу вітрини: маніфест, контрольну суму файлу, кількість рядків і ідентичність."""
    try:
        manifest = WatchlistManifest.model_validate_json((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
        if set(manifest.files) != {WATCHLIST_TABLE_NAME, CONTEXT_COPY.name}:
            raise SchemaError("Маніфест вітрини не містить усіх підготовлених таблиць")
        for name, declared in manifest.files.items():
            path = directory / f"{name}.parquet"
            if file_sha256(path) != declared.sha256:
                raise SchemaError("Файл вітрини індикаторів змінився")
            rows = int(pl.scan_parquet(path).select(pl.len()).collect().item())
            if rows != declared.rows:
                raise SchemaError("Кількість рядків вітрини не збігається з маніфестом")
        rules = WatchlistRules(
            hhi_min=manifest.rules.hhi_min,
            min_buyer_procedures=manifest.rules.min_buyer_procedures,
            pair_min=manifest.rules.pair_min,
            version=manifest.rules.version,
        )
        expected = watchlist_id(
            manifest.base_dataset_id,
            rules,
            manifest.builder_sha256,
            manifest.thresholds_sha256,
            manifest.score_refresh_id,
            manifest.score_refresh_files,
            manifest.base_files,
        )
        if manifest.watchlist_id != expected:
            raise SchemaError("Ідентичність вітрини індикаторів не збігається")
    except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as exc:
        raise SchemaError("Невалідний маніфест або файл вітрини індикаторів") from exc
    return manifest
