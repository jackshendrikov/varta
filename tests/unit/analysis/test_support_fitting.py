from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from typing import Any

import polars as pl
import pytest

from varta.domain.scoring.support import ModelSupport
from varta.services.analysis.model_development.support import _fitting
from varta.services.analysis.model_development.support._preprocessor import SupportPreprocessor

_LOWER, _UPPER = Fraction(1, 100), Fraction(99, 100)


def _labeled(values: list[int], labels: list[int]) -> pl.DataFrame:
    """Мічені рядки зі строго зростаючими датами й мітками, зрілими задовго до межі навчання."""
    days = [date(2023, 1, 2) + timedelta(days=7 * index) for index in range(len(values))]
    return pl.DataFrame(
        {
            "tender_id": [f"t{index}" for index in range(len(values))],
            "regime_date": days,
            "buyer_id": [f"{index:08d}" for index in range(len(values))],
            "tender_value_kop": values,
            "currency": ["UAH"] * len(values),
            "disclosure": ["mandatory"] * len(values),
            "label": labels,
            "label_available_at": [datetime(day.year, day.month, day.day, tzinfo=UTC) for day in days],
        },
        schema_overrides={"tender_value_kop": pl.Int64, "label": pl.Int8},
    )


def _recorded_supports(monkeypatch: pytest.MonkeyPatch) -> list[ModelSupport]:
    """Перехоплює межі, з якими фітується кожен препроцесор, не змінюючи самого фіту."""
    supports: list[ModelSupport] = []
    original = _fitting.fit_support_preprocessor

    def spy(train: pl.DataFrame, names: Any, *, support: ModelSupport, block_id: str) -> SupportPreprocessor:
        supports.append(support)
        return original(train, names, support=support, block_id=block_id)

    monkeypatch.setattr(_fitting, "fit_support_preprocessor", spy)
    return supports


def test_search_c_when_inner_fold_then_support_bounds_from_inner_train_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: пізніша inner-validation має суми на порядки більші за inner-train
    labeled = _labeled([10, 20, 30, 40, 10, 30, 1000, 4000], [0, 1, 0, 1, 0, 1, 0, 1])
    supports = _recorded_supports(monkeypatch)

    # Act
    record = _fitting._search_support_c(
        labeled,
        feature_names=("log_amount",),
        lower_quantile=_LOWER,
        upper_quantile=_UPPER,
        c_grid=(1.0,),
        balanced=True,
        n_splits=2,
    )

    # Assert: p1/p99 'lower' з [10, 20, 30, 40] - це [10, 30], а не межі з усієї навчальної частини
    assert supports == [ModelSupport(min_value_kop=10, max_value_kop=30)]
    assert record["preprocessing"]["support"] == "inner_train_quantiles"
    assert record["fold_support"] == [{"min_value_kop": 10, "max_value_kop": 30}]
    assert record["trials"][0]["n_folds_scored"] == 1


def test_search_c_when_validation_outside_inner_support_then_fold_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: усі суми inner-validation поза межами inner-train, тож оцінювати C на фолді нема на чому
    labeled = _labeled([10, 20, 30, 40, 1000, 2000, 3000, 4000], [0, 1, 0, 1, 0, 1, 0, 1])
    supports = _recorded_supports(monkeypatch)

    # Act
    record = _fitting._search_support_c(
        labeled,
        feature_names=("log_amount",),
        lower_quantile=_LOWER,
        upper_quantile=_UPPER,
        c_grid=(1.0,),
        balanced=True,
        n_splits=2,
    )

    # Assert
    assert supports == []
    assert record["skipped"] is True
    assert record["trials"][0]["n_folds_scored"] == 0


def test_fit_support_model_when_labeled_given_then_final_fit_uses_outer_support_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    labeled = _labeled([10, 20, 30, 40, 10, 30, 1000, 4000], [0, 1, 0, 1, 0, 1, 0, 1])
    outer = ModelSupport(min_value_kop=10, max_value_kop=1000)
    supports = _recorded_supports(monkeypatch)

    # Act
    model = _fitting.fit_support_model(
        "c",
        labeled,
        ("log_amount",),
        support=outer,
        lower_quantile=_LOWER,
        upper_quantile=_UPPER,
        c_grid=(1.0,),
        balanced=True,
        n_splits=2,
        block_id="b",
    )

    # Assert: inner-фолд на власних межах, фінальний фіт - на рядках зовнішньої підтримки
    assert supports == [ModelSupport(10, 30), outer]
    assert model.y_train.size == 7
