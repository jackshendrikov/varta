import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES
from varta.domain.segments import Segment
from varta.services.analysis.audit_history_features import read_audit_history_conclusions
from varta.services.analysis.audit_labels import build_competition_labels, load_competition_violation_types
from varta.services.analysis.scoring import _read_protocol_labels
from varta.services.etl.indicators import threshold_band_exprs

from ._config import SupportCandidateConfig
from ._outputs import file_sha256, require_selected_candidate
from ._preprocessor import CURRENCY_COLUMN, DISCLOSURE_COLUMN, VALUE_COLUMN
from ._report import SupportDevelopmentReport, SupportReusedReport
from ._runner import run_reused_evaluation, run_support_development
from ._source import PopulationSource, required_feature_columns

__all__ = ["SupportInputPaths", "build_population_source", "build_reused_report", "build_support_development_report"]

_PRIMARY_LABEL: Final[str] = "primary_label"
# Колонки silver, з яких смуги порога рахуються тими самими виразами, що й у наборі ознак v4
_BAND_SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    "value_source",
    "n_lots",
    "threshold_ambiguous",
    "threshold_applied_kop",
    "threshold_applicable",
)
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "segment",
    "regime_date",
    "buyer_id",
    VALUE_COLUMN,
    CURRENCY_COLUMN,
    DISCLOSURE_COLUMN,
    *_BAND_SOURCE_COLUMNS,
)
_DETAIL_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "violation_occurred",
    "violation_types",
    "conclusion_published_at",
)


@dataclass(slots=True, frozen=True)
class SupportInputPaths:
    """Вхідні файли кроку; заморожені входи звіряються з хешами реєстрації кандидатів."""

    silver: Path
    indicators: Path
    labels: Path
    label_details: Path
    audit_history_details: Path
    audit_violation_mapping: Path
    competition_mapping: Path
    candidates_config: Path

    def as_dict(self) -> dict[str, Path]:
        """Перелічує входи за іменами, під якими вони записані в реєстрації."""
        return {
            "silver": self.silver,
            "indicators": self.indicators,
            "labels": self.labels,
            "label_details": self.label_details,
            "audit_history_details": self.audit_history_details,
            "audit_violation_mapping": self.audit_violation_mapping,
            "competition_mapping": self.competition_mapping,
            "candidates_config": self.candidates_config,
        }


def _verified_digests(paths: SupportInputPaths, config: SupportCandidateConfig) -> dict[str, str]:
    """Хешує входи й зупиняє прогін, якщо будь-який зафіксований хеш розійшовся з фактичним."""
    files = {
        **paths.as_dict(),
        "reference_registry": config.reference.registry_path,
        "reference_spec": config.reference.spec_path,
    }
    absent = [f"{name}={path}" for name, path in files.items() if not path.exists()]
    if absent:
        raise IngestError(f"Support development: не знайдено вхідних файлів: {', '.join(absent)}")
    digests = {name: file_sha256(path) for name, path in files.items()}
    mismatched = [
        name for name, expected in config.input_sha256.items() if expected is not None and digests.get(name) != expected
    ]
    if mismatched:
        raise ScoringError(
            f"support: входи {', '.join(sorted(mismatched))} не відповідають хешам реєстрації {config.version}; "
            "прогін на інших даних - нова реєстрація, а не повтор"
        )
    return digests


def build_population_source(paths: SupportInputPaths, config: SupportCandidateConfig) -> PopulationSource:
    """Будує ліниву сукупність сегмента A: silver, смуги порога з silver, решта ознак із замороженого набору."""
    bands = frozenset(THRESHOLD_BAND_FEATURES)
    indicator_columns = [name for name in required_feature_columns(config) if name not in bands]

    silver = pl.scan_parquet(paths.silver)
    missing_silver = [name for name in _SILVER_COLUMNS if name not in silver.collect_schema().names()]
    if missing_silver:
        raise SchemaError(f"support: у {paths.silver.name} бракує колонок {', '.join(missing_silver)}")
    indicators = pl.scan_parquet(paths.indicators)
    missing_indicators = [
        name for name in ("tender_id", *indicator_columns) if name not in indicators.collect_schema().names()
    ]
    if missing_indicators:
        raise SchemaError(f"support: у {paths.indicators.name} бракує колонок {', '.join(missing_indicators)}")

    base = (
        silver.filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null())
        .select(
            pl.col("id").alias("tender_id"),
            "regime_date",
            "buyer_id",
            VALUE_COLUMN,
            CURRENCY_COLUMN,
            DISCLOSURE_COLUMN,
            *threshold_band_exprs(),
        )
        .join(indicators.select("tender_id", *indicator_columns), on="tender_id", how="inner")
    )
    conclusions = read_audit_history_conclusions(
        paths.audit_history_details, paths.silver, paths.audit_violation_mapping
    )
    # Коди організацій нормалізує PopulationSource для обох сторін з'єднання
    return PopulationSource(base, conclusions)


def _competition(paths: SupportInputPaths) -> pl.DataFrame:
    """Будує мітки конкуренції з тих самих висновків, що й основна мітка, за mapping v2."""
    details = pl.read_parquet(paths.label_details, columns=list(_DETAIL_COLUMNS))
    return build_competition_labels(details, load_competition_violation_types(paths.competition_mapping))


def build_support_development_report(
    paths: SupportInputPaths, config: SupportCandidateConfig
) -> SupportDevelopmentReport:
    """Звіряє входи, читає сукупність і виконує прогін на dev-фолдах."""
    digests = _verified_digests(paths, config)
    return run_support_development(
        build_population_source(paths, config),
        _read_protocol_labels(paths.labels, _PRIMARY_LABEL),
        _competition(paths),
        config=config,
        input_sha256=digests,
    )


def build_reused_report(
    paths: SupportInputPaths, config: SupportCandidateConfig, *, development_metrics: Path
) -> SupportReusedReport:
    """Оцінює на reused_2025 кандидата з записаного dev-звіту на тих самих входах, на яких його обрано."""
    selected = require_selected_candidate(development_metrics, config)
    digests = _verified_digests(paths, config)
    recorded = json.loads(development_metrics.read_text(encoding="utf-8")).get("input_sha256", {})
    changed = sorted(name for name, value in recorded.items() if digests.get(name) != value)
    if changed:
        raise ScoringError(f"support: входи {', '.join(changed)} змінилися після вибору кандидата")
    return run_reused_evaluation(
        build_population_source(paths, config),
        _read_protocol_labels(paths.labels, _PRIMARY_LABEL),
        _competition(paths),
        config=config,
        selected=selected,
        development_metrics_sha256=file_sha256(development_metrics),
        input_sha256=digests,
    )
