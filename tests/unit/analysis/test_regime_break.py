import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.unit.analysis.tables import bunching_row, bunching_table
from varta.core.exceptions import RegimeBreakError, SchemaError
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.regime_break import (
    ANCHOR_KOP,
    BEFORE_PRIMARY,
    IMPACT_PERIODS,
    PLACEBO_ANCHORS_KOP,
    ContrastKind,
    Period,
    RegimeBreakArtifact,
    compute_regime_break,
    guard_period,
)
from varta.services.etl.external import load_threshold_rows

_THRESHOLDS_CSV = Path(__file__).parents[3] / "data" / "external" / "thresholds.csv"

# Смуги якоря 100 тис. грн: [90 000, 100 000) під ним і [100 000, 110 000) над ним
_BELOW = 9_500_000
_ABOVE = 10_500_000

_EARLY_2022 = date(2022, 1, 15)  # у вікні before_primary і в before_robust
_LATE_2022 = date(2022, 2, 25)  # у before_primary, але поза before_robust (тиждень вторгнення)
_JAN_2023 = date(2023, 1, 20)
_JAN_2024 = date(2024, 1, 20)
_JAN_2025 = date(2025, 1, 20)


@pytest.fixture
def resolver() -> ThresholdResolver:
    return ThresholdResolver(load_threshold_rows(_THRESHOLDS_CSV))


def _synthetic_rows(*extra: ThresholdRow) -> list[ThresholdRow]:
    """Мінімальний довідник: усі вікна аналізу в режимі mandatory з порогами 50 і 100 тис."""
    rows = [ThresholdRow(date(2022, 1, 1), None, "all", "general", 0, "report", "mandatory", "test")]
    for category in ("goods", "services"):
        rows.append(ThresholdRow(date(2022, 1, 1), None, category, "general", 50_000, "report", "mandatory", "test"))
        rows.append(
            ThresholdRow(date(2022, 1, 1), None, category, "general", 100_000, "open_tender", "mandatory", "test")
        )
    return rows + list(extra)


def _rows(value_kop: int, day: date, count: int, **overrides: Any) -> list[dict[str, Any]]:
    """count однакових рядків silver із заданою сумою і датою режиму."""
    return [bunching_row(value_kop, regime_date=day, **overrides) for _ in range(count)]


def _write(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    """Матеріалізує синтетичний зріз silver у Parquet."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "tenders.parquet"
    bunching_table(rows).write_parquet(path)
    return path


def _experiment_rows() -> list[dict[str, Any]]:
    """Скупчення під 100 тис. увімкнене з 2023 року; на контрольних якорях смуги в обох періодах рівні."""
    rows = (
        _rows(_BELOW, _EARLY_2022, 36)
        + _rows(_ABOVE, _EARLY_2022, 36)
        + _rows(_BELOW, _LATE_2022, 4)
        + _rows(_ABOVE, _LATE_2022, 4)
    )
    for day in (_JAN_2023, _JAN_2024, _JAN_2025):
        rows += _rows(_BELOW, day, 70) + _rows(_ABOVE, day, 10)
    for anchor in PLACEBO_ANCHORS_KOP:
        for day in (_EARLY_2022, _JAN_2023):
            rows += _rows(anchor * 95 // 100, day, 5) + _rows(anchor * 105 // 100, day, 5)
    return rows


def _density(artifact: RegimeBreakArtifact, period: str, anchor_kop: int) -> Any:
    """Єдина клітинка щільності для пари період-якір."""
    matched = [item for item in artifact.densities if item.period.name == period and item.anchor_kop == anchor_kop]
    assert len(matched) == 1
    return matched[0]


def _contrast(artifact: RegimeBreakArtifact, kind: ContrastKind, anchor_kop: int, after: str) -> Any:
    """Єдиний контраст заданого виду для якоря і періоду «після»."""
    matched = [
        item
        for item in artifact.contrasts
        if item.kind == kind and item.anchor_kop == anchor_kop and item.after.period.name == after
    ]
    assert len(matched) == 1
    return matched[0]


# ── справжня пара: якір 100 тис. × дата 19.10.2022 ──────────────────────────


def test_compute_regime_break_when_bunching_switched_on_after_reform_then_contrast_is_positive(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    before = _density(artifact, "before_primary", ANCHOR_KOP)
    after = _density(artifact, "impact_2023", ANCHOR_KOP)
    contrast = _contrast(artifact, ContrastKind.PRIMARY, ANCHOR_KOP, "impact_2023")
    result = (
        (before.cell.n_below, before.cell.n_above, before.cell.density_ratio),
        (after.cell.n_below, after.cell.n_above, after.cell.density_ratio),
        contrast.value,
        contrast.is_signal,
    )
    # 40/40 = 1,0 до реформи проти 70/10 = 7,0 після неї; ln 7,0 - ln 1,0 = 1,9459101
    assert result == ((40, 40, 1.0), (70, 10, 7.0), pytest.approx(1.9459101, abs=1e-7), True)


def test_compute_regime_break_when_contrast_is_positive_then_interval_excludes_zero(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    contrast = _contrast(artifact, ContrastKind.PRIMARY, ANCHOR_KOP, "impact_2023")
    # se = sqrt((1/40 + 1/40) + (1/70 + 1/10)) = 0,4053217; 1,9459101 +- 1,96 * 0,4053217
    assert (contrast.standard_error, contrast.confidence_interval) == (
        pytest.approx(0.4053217, abs=1e-7),
        pytest.approx((1.1514795, 2.7403408), abs=1e-7),
    )


def test_compute_regime_break_when_every_impact_year_bunches_then_all_primary_pairs_signal(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    result = [
        (contrast.after.period.name, contrast.is_signal)
        for contrast in artifact.contrasts
        if contrast.kind == ContrastKind.PRIMARY
    ]
    assert result == [("impact_2023", True), ("impact_2024", True), ("impact_2025", True)]


# ── плацебо ────────────────────────────────────────────────────────────────


def test_compute_regime_break_when_control_anchors_unchanged_then_contrast_covers_zero(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    contrast = _contrast(artifact, ContrastKind.PLACEBO_ANCHOR, PLACEBO_ANCHORS_KOP[0], "impact_2023")
    result = (contrast.value, contrast.confidence_interval, contrast.is_signal)
    # 5/5 = 1,0 в обох періодах; se = sqrt(4 * 1/5) = 0,8944272, інтервал 0 +- 1,7530773
    assert result == (0.0, pytest.approx((-1.7530773, 1.7530773), abs=1e-7), False)


def test_compute_regime_break_when_all_control_anchors_compared_then_none_of_them_signals(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    result = [
        (contrast.anchor_kop, contrast.value, contrast.is_significant)
        for contrast in artifact.contrasts
        if contrast.kind == ContrastKind.PLACEBO_ANCHOR
    ]
    assert result == [
        (7_500_000, 0.0, False),
        (12_500_000, 0.0, False),
        (15_000_000, 0.0, False),
        (30_000_000, 0.0, False),
    ]


def test_compute_regime_break_when_both_periods_follow_reform_then_date_placebo_is_flat(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    artifact = compute_regime_break(path, resolver)

    contrast = _contrast(artifact, ContrastKind.PLACEBO_DATE, ANCHOR_KOP, "impact_2025")
    result = (contrast.before.period.name, contrast.value, contrast.confidence_interval, contrast.is_signal)
    # 70/10 = 7,0 і в 2024, і в 2025; se = sqrt(2 * (1/70 + 1/10)) = 0,4780914
    assert result == ("impact_2024", 0.0, pytest.approx((-0.9370592, 0.9370592), abs=1e-7), False)


def test_compute_regime_break_when_signal_only_on_true_pair_then_verdict_supported(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    verdict = compute_regime_break(path, resolver).as_metrics()["verdict"]

    result = (
        verdict["primary_pairs"],
        verdict["primary_signals"],
        verdict["placebo_pairs"],
        verdict["placebo_significant"],
        verdict["natural_experiment_supported"],
    )
    assert result == (3, 3, 5, 0, True)


def _small_significant_placebo_rows() -> list[dict[str, Any]]:
    """Справжня пара з сигналом плюс дрібний, але статистично значущий дрейф на якорі 75 тис."""
    rows = _rows(_BELOW, _EARLY_2022, 40) + _rows(_ABOVE, _EARLY_2022, 40)
    for day in (_JAN_2023, _JAN_2024, _JAN_2025):
        rows += _rows(_BELOW, day, 700) + _rows(_ABOVE, day, 100)
    drift = PLACEBO_ANCHORS_KOP[0]
    rows += _rows(drift * 95 // 100, _EARLY_2022, 200) + _rows(drift * 105 // 100, _EARLY_2022, 200)
    rows += _rows(drift * 95 // 100, _JAN_2023, 600) + _rows(drift * 105 // 100, _JAN_2023, 400)
    for anchor in PLACEBO_ANCHORS_KOP[1:]:
        for day in (_EARLY_2022, _JAN_2023):
            rows += _rows(anchor * 95 // 100, day, 5) + _rows(anchor * 105 // 100, day, 5)
    return rows


def test_verdict_when_placebo_is_significant_but_tiny_then_prereg_fails_and_magnitude_holds(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _small_significant_placebo_rows())

    verdict = compute_regime_break(path, resolver).as_metrics()["verdict"]

    # Попередньо зафіксоване правило падає через значущий плацебо; правило співмірності тримається,
    # бо нижня межа найслабшого справжнього контрасту у рази вища за стелю плацебо.
    assert verdict["placebo_significant"] == 1
    assert verdict["natural_experiment_supported"] is False
    assert verdict["natural_experiment_supported_magnitude"] is True
    # 40/40 -> 700/100 дає контраст 1,9459101 з інтервалом [1,4601283; 2,4316920];
    # плацебо 200/200 -> 600/400 дає 0,4054651 з інтервалом [0,1721784; 0,6387518]
    assert verdict["primary_contrast_floor"] == pytest.approx(1.4601283, abs=1e-7)
    assert verdict["placebo_contrast_ceiling"] == pytest.approx(0.6387518, abs=1e-7)
    assert verdict["placebo_magnitude_ratio"] == pytest.approx(2.2859088, abs=1e-7)
    # Очищений від дрейфу контраст: 1,9459101 - 0,4054651
    assert verdict["contrast_drift_corrected"] == pytest.approx(1.5404450, abs=1e-7)


def _dominant_placebo_rows() -> list[dict[str, Any]]:
    """Справжня пара з сигналом, але значущий плацебо на 75 тис. сильніший за неї."""
    rows = _rows(_BELOW, _EARLY_2022, 40) + _rows(_ABOVE, _EARLY_2022, 40)
    for day in (_JAN_2023, _JAN_2024, _JAN_2025):
        rows += _rows(_BELOW, day, 200) + _rows(_ABOVE, day, 100)
    drift = PLACEBO_ANCHORS_KOP[0]
    rows += _rows(drift * 95 // 100, _EARLY_2022, 100) + _rows(drift * 105 // 100, _EARLY_2022, 100)
    rows += _rows(drift * 95 // 100, _JAN_2023, 300) + _rows(drift * 105 // 100, _JAN_2023, 100)
    for anchor in PLACEBO_ANCHORS_KOP[1:]:
        for day in (_EARLY_2022, _JAN_2023):
            rows += _rows(anchor * 95 // 100, day, 5) + _rows(anchor * 105 // 100, day, 5)
    return rows


def test_verdict_when_significant_placebo_outweighs_primary_then_magnitude_rule_fails(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _dominant_placebo_rows())

    verdict = compute_regime_break(path, resolver).as_metrics()["verdict"]

    # 40/40 -> 200/100 дає нижню межу 0,1934433; плацебо 100/100 -> 300/100 дає стелю 1,4564577
    assert (verdict["primary_signals"], verdict["placebo_significant"]) == (3, 1)
    assert verdict["primary_contrast_floor"] == pytest.approx(0.1934433, abs=1e-7)
    assert verdict["placebo_contrast_ceiling"] == pytest.approx(1.4564577, abs=1e-7)
    assert verdict["placebo_magnitude_ratio"] == pytest.approx(0.1328176, abs=1e-7)
    assert verdict["contrast_drift_corrected"] == pytest.approx(-0.4054651, abs=1e-7)
    assert verdict["natural_experiment_supported_magnitude"] is False


def _negative_placebo_rows() -> list[dict[str, Any]]:
    """Справжня пара з сигналом плюс значущий плацебо протилежного знаку: скупчення на контролі впало."""
    rows = _rows(_BELOW, _EARLY_2022, 40) + _rows(_ABOVE, _EARLY_2022, 40)
    for day in (_JAN_2023, _JAN_2024, _JAN_2025):
        rows += _rows(_BELOW, day, 200) + _rows(_ABOVE, day, 100)
    drift = PLACEBO_ANCHORS_KOP[0]
    rows += _rows(drift * 95 // 100, _EARLY_2022, 300) + _rows(drift * 105 // 100, _EARLY_2022, 100)
    rows += _rows(drift * 95 // 100, _JAN_2023, 100) + _rows(drift * 105 // 100, _JAN_2023, 100)
    for anchor in PLACEBO_ANCHORS_KOP[1:]:
        for day in (_EARLY_2022, _JAN_2023):
            rows += _rows(anchor * 95 // 100, day, 5) + _rows(anchor * 105 // 100, day, 5)
    return rows


def test_verdict_when_significant_placebo_drifts_against_effect_then_ceiling_and_drift_agree(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _negative_placebo_rows())

    verdict = compute_regime_break(path, resolver).as_metrics()["verdict"]

    # Плацебо 300/100 -> 100/100 дає -1,0986123 [-1,4564577; -0,7407669]: значущий, але протилежного
    # знаку, тому в стелю не входить; обидва поля лишаються узгоджено додатними
    assert (verdict["placebo_significant"], verdict["natural_experiment_supported"]) == (1, False)
    assert verdict["placebo_contrast_ceiling"] is None
    assert verdict["contrast_drift_corrected"] == pytest.approx(0.6931472, abs=1e-7)
    assert verdict["natural_experiment_supported_magnitude"] is True


def _noisy_placebo_rows() -> list[dict[str, Any]]:
    """Той самий кадр, що й основний, але один незначущий плацебо зсунуто на один рядок угору."""
    rows = _experiment_rows()
    rows += _rows(PLACEBO_ANCHORS_KOP[-1] * 95 // 100, _JAN_2023, 1)
    return rows


def test_verdict_when_placebo_drifts_without_significance_then_ceiling_ignores_it(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _noisy_placebo_rows())

    verdict = compute_regime_break(path, resolver).as_metrics()["verdict"]

    # 6/5 проти 5/5 на якорі 300 тис. дає додатний, але незначущий контраст: у стелю він не входить
    assert verdict["placebo_significant"] == 0
    assert verdict["placebo_contrast_ceiling"] is None
    assert verdict["natural_experiment_supported_magnitude"] is True


# ── сукупність і метрики ───────────────────────────────────────────────────


def test_compute_regime_break_when_rows_are_foreign_or_off_category_then_population_narrowed(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(
        tmp_path,
        _rows(_BELOW, _JAN_2023, 1)
        + _rows(_BELOW, _JAN_2023, 1, currency="USD")
        + _rows(_BELOW, _JAN_2023, 1, category="works")
        + _rows(_BELOW, _JAN_2023, 1, category="services"),
    )

    artifact = compute_regime_break(path, resolver)

    cell = _density(artifact, "impact_2023", ANCHOR_KOP).cell
    assert (artifact.input_rows, artifact.retained_rows, cell.n_below, cell.n_total) == (4, 2, 2, 2)


def test_compute_regime_break_when_rows_lie_outside_every_window_then_not_retained(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # червень 2023 не входить у жодне вікно аналізу: такі рядки в сукупність розриву не входять
    path = _write(tmp_path, _rows(_BELOW, _JAN_2023, 1) + _rows(_BELOW, date(2023, 6, 1), 1000))

    artifact = compute_regime_break(path, resolver)

    assert (artifact.input_rows, artifact.retained_rows) == (1001, 1)


def test_as_metrics_when_artifact_built_then_robust_window_is_separate_row(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    metrics = compute_regime_break(path, resolver).as_metrics()

    robust = [row for row in metrics["density"] if row["period"] == "before_robust" and row["anchor_kop"] == 10_000_000]
    # 8 рядків 24-27.02.2022 відпадають разом із тижнем вторгнення: лишається 36/36
    assert [(row["n_below"], row["n_above"], row["density_ratio"], row["end"]) for row in robust] == [
        (36, 36, 1.0, "2022-02-23")
    ]


def test_as_metrics_when_periods_are_mandatory_then_both_disclosures_reported(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    metrics = compute_regime_break(path, resolver).as_metrics()

    result = {
        (row["disclosure_before"], row["disclosure_after"]) for row in metrics["contrasts"] if row["kind"] == "primary"
    }
    assert result == {("mandatory", "mandatory")}


def test_as_metrics_when_artifact_built_then_anchor_and_reform_date_reported(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    metrics = compute_regime_break(path, resolver).as_metrics()

    result = (metrics["anchor_kop"], metrics["reform_date"], metrics["placebo_anchors_kop"], bool(metrics["notes"]))
    assert result == (10_000_000, "2022-10-19", [7_500_000, 12_500_000, 15_000_000, 30_000_000], True)


def test_as_metrics_when_frames_differ_then_notes_block_is_identical(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Нотатки описують метод, а не прогін: інакше на іншому зрізі вони заперечували б сусідній блок contrasts
    first = compute_regime_break(_write(tmp_path / "a", _experiment_rows()), resolver).as_metrics()
    second = compute_regime_break(_write(tmp_path / "b", _dominant_placebo_rows()), resolver).as_metrics()

    result = (first["notes"] == second["notes"], first["contrasts"] == second["contrasts"])

    assert result == (True, False)


def test_as_metrics_when_verdict_blocks_written_then_notes_hold_no_measured_values(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _experiment_rows())

    metrics = compute_regime_break(path, resolver).as_metrics()

    # Посилання на норму (№ 1178) і переліки дозволені; десяткова оцінка - це вже число прогону
    result = {
        name: re.search(r"\d[,.]\d", metrics["notes"][name]) is not None
        for name in ("verdict", "magnitude", "round_number_drift", "placebo_independence")
    }
    assert result == dict.fromkeys(("verdict", "magnitude", "round_number_drift", "placebo_independence"), False)


def test_as_metrics_when_serialised_then_json_round_trips(tmp_path: Path, resolver: ThresholdResolver) -> None:
    path = _write(tmp_path, _experiment_rows())

    metrics = compute_regime_break(path, resolver).as_metrics()

    restored = json.loads(json.dumps(metrics, ensure_ascii=False))
    assert (len(restored["density"]), len(restored["contrasts"])) == (13, 8)


# ── вартовий режиму розкриття ──────────────────────────────────────────────


def test_guard_period_when_window_is_fully_mandatory_then_returns_mandatory(resolver: ThresholdResolver) -> None:
    result = guard_period(resolver, BEFORE_PRIMARY, ANCHOR_KOP)

    assert result == "mandatory"


def test_guard_period_when_window_reaches_into_deferred_then_refuses(resolver: ThresholdResolver) -> None:
    shifted = Period("impact_shifted", date(2022, 10, 1), date(2022, 11, 30))

    with pytest.raises(RegimeBreakError):
        guard_period(resolver, shifted, ANCHOR_KOP)


def test_compute_regime_break_when_reference_defers_impact_window_then_public_call_refuses(tmp_path: Path) -> None:
    # довідник, у якому з 2023 року розкриття відкладене: вікно impact_2023 рахувати не можна
    deferred_reference = ThresholdResolver(
        [
            ThresholdRow(date(2022, 1, 1), date(2022, 12, 31), "all", "general", 0, "report", "mandatory", "test"),
            ThresholdRow(date(2023, 1, 1), None, "all", "general", 0, "report", "deferred", "test"),
            *_synthetic_rows()[1:],
        ]
    )
    path = _write(tmp_path, _experiment_rows())

    with pytest.raises(RegimeBreakError):
        compute_regime_break(path, deferred_reference)


def test_guard_period_when_threshold_lies_inside_band_then_refuses() -> None:
    # поріг 95 тис. усередині смуги [90 000; 110 000) з іншим режимом розкриття: три точки його не бачать
    inside = ThresholdRow(date(2022, 1, 1), None, "goods", "general", 95_000, "report", "voluntary", "test")
    reference = ThresholdResolver(_synthetic_rows(inside))

    with pytest.raises(RegimeBreakError):
        guard_period(reference, BEFORE_PRIMARY, ANCHOR_KOP)


def test_guard_period_when_reference_has_no_inner_threshold_then_passes() -> None:
    reference = ThresholdResolver(_synthetic_rows())

    result = guard_period(reference, BEFORE_PRIMARY, ANCHOR_KOP)

    assert result == "mandatory"


def test_guard_period_when_window_spans_regime_change_then_refuses(resolver: ThresholdResolver) -> None:
    # обидва краї в режимі mandatory, але середина накриває вікно 169 і зміну режиму 19.10.2022
    spanning = Period("spanning", date(2022, 1, 1), date(2023, 1, 1))

    with pytest.raises(RegimeBreakError):
        guard_period(resolver, spanning, ANCHOR_KOP)


def test_guard_period_when_band_reaches_below_voluntary_floor_then_refuses(resolver: ThresholdResolver) -> None:
    # якір 50 тис.: нижня смуга починається з 45 тис., де з 19.10.2022 розкриття добровільне
    with pytest.raises(RegimeBreakError):
        guard_period(resolver, IMPACT_PERIODS[0], 5_000_000)


def test_compute_regime_break_when_upper_band_is_empty_then_ratio_and_contrast_undefined(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(
        tmp_path, _rows(_BELOW, _EARLY_2022, 10) + _rows(_ABOVE, _EARLY_2022, 10) + _rows(_BELOW, _JAN_2023, 10)
    )

    artifact = compute_regime_break(path, resolver)

    after = _density(artifact, "impact_2023", ANCHOR_KOP).cell
    contrast = _contrast(artifact, ContrastKind.PRIMARY, ANCHOR_KOP, "impact_2023")
    result = (after.n_above, after.density_ratio, contrast.value, contrast.confidence_interval, contrast.is_signal)
    assert result == (0, None, None, None, False)


def test_compute_regime_break_when_frame_lacks_column_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = tmp_path / "tenders.parquet"
    pl.DataFrame({"regime_date": [_JAN_2023]}, schema={"regime_date": pl.Date}).write_parquet(path)

    with pytest.raises(SchemaError):
        compute_regime_break(path, resolver)


def test_compute_regime_break_when_frame_is_missing_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    with pytest.raises(SchemaError):
        compute_regime_break(tmp_path / "absent.parquet", resolver)


def test_compute_regime_break_when_frame_is_not_parquet_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = tmp_path / "tenders.parquet"
    path.write_text("не parquet", encoding="utf-8")

    with pytest.raises(SchemaError):
        compute_regime_break(path, resolver)


# ── межі смуги і вікна ─────────────────────────────────────────────────────


def test_compute_regime_break_when_value_equals_anchor_then_counted_above_band(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _rows(9_999_999, _JAN_2023, 1) + _rows(10_000_000, _JAN_2023, 1))

    artifact = compute_regime_break(path, resolver)

    cell = _density(artifact, "impact_2023", ANCHOR_KOP).cell
    assert (cell.n_below, cell.n_above) == (1, 1)


def test_compute_regime_break_when_row_falls_on_last_day_of_before_window_then_included(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _rows(_BELOW, date(2022, 2, 27), 1) + _rows(_BELOW, date(2022, 2, 28), 1))

    artifact = compute_regime_break(path, resolver)

    cell = _density(artifact, "before_primary", ANCHOR_KOP).cell
    assert (cell.n_total, cell.n_below) == (1, 1)
