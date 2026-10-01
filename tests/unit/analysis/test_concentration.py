import hashlib
import hmac
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import SecretStr

from varta.core.exceptions import SchemaError
from varta.domain.identifiers import IdentifierClassifier
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.concentration import compute_concentration
from varta.services.etl.external import PlaceholderRule, load_edrpou_placeholders, load_edrpou_validation_rows

_UAH = "UAH"
_CPV5 = "45000"
_MANDATORY_DATE = date(2023, 1, 1)
_DEFERRED_DATE = date(2022, 5, 1)
_PEPPER = "test-pepper-not-a-secret"
_REAL_EXTERNAL = Path(__file__).resolve().parents[3] / "data" / "external"
_PLACEHOLDERS_CSV = _REAL_EXTERNAL / "edrpou_placeholders.csv"
_VALIDATION_CSV = _REAL_EXTERNAL / "edrpou_validation.csv"
_NO_PLACEHOLDERS: tuple[PlaceholderRule, ...] = ()


def _hash(code: str) -> str:
    """Той самий HMAC-SHA256, яким silver._with_pii хешує неюрособові коди - для симуляції вже-хешованого silver."""
    return hmac.new(_PEPPER.encode(), code.encode(), hashlib.sha256).hexdigest()


@pytest.fixture
def resolver() -> ThresholdResolver:
    """Мінімальна підлога режимів розкриття: mandatory до 27.02.2022, deferred до 18.10.2022, далі mandatory."""
    rows = (
        ThresholdRow(
            valid_from=date(2020, 1, 1),
            valid_to=date(2022, 2, 27),
            category="all",
            buyer_kind="general",
            threshold_uah=0,
            obligation="report",
            disclosure="mandatory",
            legal_source="test-floor-law922",
        ),
        ThresholdRow(
            valid_from=date(2022, 2, 28),
            valid_to=date(2022, 10, 18),
            category="all",
            buyer_kind="general",
            threshold_uah=0,
            obligation="report",
            disclosure="deferred",
            legal_source="test-floor-postanova169",
        ),
        ThresholdRow(
            valid_from=date(2022, 10, 19),
            valid_to=None,
            category="all",
            buyer_kind="general",
            threshold_uah=0,
            obligation="report",
            disclosure="mandatory",
            legal_source="test-floor-osoblyvosti1178",
        ),
    )
    return ThresholdResolver(rows)


@pytest.fixture
def classifier() -> IdentifierClassifier:
    return IdentifierClassifier(load_edrpou_validation_rows(_VALIDATION_CSV))


def _row(
    buyer_id: str,
    supplier_id: str | None,
    value_kop: int | None,
    regime_date: date | None = _MANDATORY_DATE,
    **overrides: Any,
) -> dict[str, Any]:
    """Мінімальний рядок silver, потрібний для індикатора концентрації."""
    base: dict[str, Any] = {
        "buyer_id": buyer_id,
        "supplier_id": supplier_id,
        "cpv5": _CPV5,
        "currency": _UAH,
        "award_value_kop": value_kop,
        "regime_date": regime_date,
    }
    base.update(overrides)
    return base


def _write(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    """Матеріалізує синтетичний зріз silver у Parquet зі схемою, узгодженою з services/analysis/concentration.py."""
    path = tmp_path / "tenders.parquet"
    frame = pl.DataFrame(
        rows,
        schema={
            "buyer_id": pl.String,
            "supplier_id": pl.String,
            "cpv5": pl.String,
            "currency": pl.String,
            "award_value_kop": pl.Int64,
            "regime_date": pl.Date,
        },
    )
    frame.write_parquet(path)
    return path


def _compute(path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier, placeholders: Any) -> Any:
    return compute_concentration(path, resolver, classifier, SecretStr(_PEPPER), placeholders)


def test_compute_concentration_when_frame_lacks_column_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    path = tmp_path / "tenders.parquet"
    pl.DataFrame({"buyer_id": ["B1"]}, schema={"buyer_id": pl.String}).write_parquet(path)

    with pytest.raises(SchemaError):
        _compute(path, resolver, classifier, _NO_PLACEHOLDERS)


def test_compute_concentration_when_frame_is_missing_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    with pytest.raises(SchemaError):
        _compute(tmp_path / "absent.parquet", resolver, classifier, _NO_PLACEHOLDERS)


def test_compute_concentration_when_known_shares_then_hhi_matches_expected(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # Один замовник, три постачальники на 600/300/100 (з 1000) -> HHI = 0.36 + 0.09 + 0.01 = 0.46
    path = _write(
        tmp_path,
        _row("00000001", "38351628", 600_00),
        _row("00000001", "42779505", 300_00),
        _row("00000001", "33152597", 100_00),
    )

    artifact = _compute(path, resolver, classifier, _NO_PLACEHOLDERS)

    assert artifact.report.retained_rows == 3
    portfolio = next(item for item in artifact.report.by_buyer if item.buyer_id == "00000001")
    assert portfolio.hhi == pytest.approx(0.46)
    assert portfolio.top_supplier_id == "38351628"
    assert portfolio.top_supplier_share == pytest.approx(0.6)


def test_compute_concentration_when_supplier_matches_real_placeholder_pattern_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # edrpou_placeholders.csv: ^0{8}$ - форма legal_entity, лишається сирою в silver, тому збіг напряму
    placeholder = "0" * 8
    path = _write(tmp_path, _row("00000002", placeholder, 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)
    assert any(rule.kind == "pattern" for rule in placeholders), "довідник мав містити хоча б один pattern-рядок"

    artifact = _compute(path, resolver, classifier, placeholders)

    assert artifact.report.retained_rows == 0
    assert artifact.report.by_buyer == ()


def test_compute_concentration_when_supplier_is_hashed_natural_person_placeholder_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # edrpou_placeholders.csv: ^0{10}$ - форма natural_person, silver._with_pii хешує "0000000000" HMAC-SHA256
    # ще до того, як рядок потрапляє в concentration. Синтетичний silver тут відтворює вже-хешоване значення,
    # а не сирий код: сирий рядок ніколи не проходить крізь реальний silver у такій формі.
    hashed = _hash("0" * 10)
    path = _write(tmp_path, _row("00000003", hashed, 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)

    artifact = _compute(path, resolver, classifier, placeholders)

    assert artifact.report.retained_rows == 0
    assert artifact.report.by_buyer == ()


def test_compute_concentration_when_supplier_is_confirmed_candidate_88888888_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # 88888888 лишається action=candidate у edrpou_placeholders.csv (провалений подвійний критерій -
    # частота+чексум - підтверджений лише в reports/metrics/profile.json, перевірка валідності), тому саме
    # _CONFIRMED_CANDIDATE_PLACEHOLDERS у services/analysis/concentration.py має виключити цей рядок,
    # а не сам довідник. Форма legal_entity (8 цифр) лишається сирою в silver.
    path = _write(tmp_path, _row("00000004", "88888888", 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)
    assert not any(rule.value == "88888888" and rule.action == "exclude" for rule in placeholders), (
        "88888888 не повинен бути action=exclude у самому довіднику - виключення тут явне, не з CSV"
    )

    artifact = _compute(path, resolver, classifier, placeholders)

    assert artifact.report.retained_rows == 0
    assert artifact.report.by_buyer == ()


def test_compute_concentration_when_supplier_is_unconfirmed_candidate_then_not_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # Негативний контроль: "11111111" лишається кандидатом без емпіричного підтвердження
    # (profile.json: decision=keep) - розширене правило виявлення плейсхолдерів не повинно виключати його самовільно.
    path = _write(tmp_path, _row("00000005", "11111111", 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)

    artifact = _compute(path, resolver, classifier, placeholders)

    assert artifact.report.retained_rows == 1
    assert artifact.report.by_buyer[0].buyer_id == "00000005"


def test_compute_concentration_when_supplier_is_real_edrpou_then_not_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    path = _write(tmp_path, _row("00000006", "38351628", 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)

    artifact = _compute(path, resolver, classifier, placeholders)

    assert artifact.report.retained_rows == 1
    assert artifact.report.by_buyer[0].buyer_id == "00000006"


def test_compute_concentration_when_regime_date_in_deferred_window_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # Вікно 28.02-18.10.2022: прямі договори не оприлюднювалися, склад портфеля непорівнянний з mandatory
    path = _write(tmp_path, _row("00000007", "38351628", 400_000, regime_date=_DEFERRED_DATE))

    artifact = _compute(path, resolver, classifier, _NO_PLACEHOLDERS)

    assert artifact.report.retained_rows == 0
    reason = next(item for item in artifact.report.exclusions if item.reason == "deferred_disclosure")
    assert reason.n_rows == 1


def test_compute_concentration_when_buyer_is_not_legal_entity_then_excluded_as_no_buyer(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    # РНОКПП-подібний buyer_id (10 цифр, форма natural_person) не має потрапляти у reports/ як є
    # (CLAUDE.md §4) - сервіс нормалізує його в None, домен виключає як no_buyer.
    path = _write(tmp_path, _row("1234567890", "38351628", 400_000))

    artifact = _compute(path, resolver, classifier, _NO_PLACEHOLDERS)

    assert artifact.report.retained_rows == 0
    reason = next(item for item in artifact.report.exclusions if item.reason == "no_buyer")
    assert reason.n_rows == 1


def test_compute_concentration_when_buyer_is_legal_entity_then_not_excluded(
    tmp_path: Path, resolver: ThresholdResolver, classifier: IdentifierClassifier
) -> None:
    path = _write(tmp_path, _row("38351628", "42779505", 400_000))

    artifact = _compute(path, resolver, classifier, _NO_PLACEHOLDERS)

    assert artifact.report.retained_rows == 1
    assert artifact.report.by_buyer[0].buyer_id == "38351628"
