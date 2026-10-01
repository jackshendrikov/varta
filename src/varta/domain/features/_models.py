from collections.abc import Mapping
from dataclasses import dataclass

from varta.core.exceptions import SchemaError

from ._enums import RESERVED_CATEGORY_CODES, CategoryState, FeatureDtype, FeatureGroup, FeatureSetVersion, FeatureSource

__all__ = ["CategoryVocabulary", "FeatureSpec", "RobustScalerParams"]


@dataclass(slots=True, frozen=True)
class FeatureSpec:
    """Опис контракту ознаки: група, джерело, тип даних, версіонування та прапорці фільтрації."""

    group: FeatureGroup
    source: FeatureSource
    dtype: FeatureDtype
    requires_enrichment: bool  # Доступна лише на збагаченому зрізі (Tier 2)
    may_be_label_source: bool  # Пов'язана з поведінкою проксі-мітки (ризик витоку)
    description: str
    deferred: bool = False  # Спроєктована в схемі, але конвеєр емітує тотожно NULL
    dating: str | None = None  # Непорожнє, якщо ознака датована проксі-подією
    since: FeatureSetVersion = FeatureSetVersion.V1


@dataclass(slots=True, frozen=True)
class CategoryVocabulary:
    """Словник категорійної ознаки для перетворення значень у цілочисельні коди станів."""

    version: str
    feature_name: str
    codes: Mapping[str, int]
    n_fit_rows: int  # Загальна кількість рядків у навчальній вибірці підбору
    n_observed: int  # Кількість непорожніх спостережень

    def encode(self, value: str | None, *, enriched: bool) -> int:
        """Кодує категорійне значення або повертає зарезервований код стану пропуску.

        Розрізняє структурну відсутність збагачення, відсутність значення в джерелі
        та невідому категорію поза підібраним словником.
        """
        if not enriched:
            if value is not None and value.strip():
                raise SchemaError(
                    f"features: ознака '{self.feature_name}' має значення '{value}' у незбагаченому рядку - "
                    f"поле там відсутнє структурно"
                )
            return RESERVED_CATEGORY_CODES[CategoryState.NOT_ENRICHED]

        if value is None or not value.strip():
            return RESERVED_CATEGORY_CODES[CategoryState.ABSENT]

        return self.codes.get(value, RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN])


@dataclass(slots=True, frozen=True)
class RobustScalerParams:
    """Параметри робастної нормалізації, зафіксовані на навчальному вікні й застосовні до будь-якого рядка."""

    version: str
    feature_names: tuple[str, ...]
    centers: Mapping[str, float]
    scales: Mapping[str, float]
    n_observed: Mapping[str, int]  # Кількість валідних спостережень по кожній ознаці
    n_fit_rows: int
