from collections.abc import Mapping

from varta.core.exceptions import SchemaError

from ._enums import _VERSION_ORDER, DEFAULT_FEATURE_SET_VERSION, FeatureSetVersion, FeatureSource, LabelProvenance
from ._models import FeatureSpec
from ._registry_data import FEATURES

__all__ = ["_released_versions", "feature_space", "label_source_names", "precomputed_names", "tier0_names"]


def _released_versions(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Повертає множину версій набору, випущених не пізніше вказаної."""
    try:
        idx = _VERSION_ORDER.index(version)
    except ValueError as exc:
        raise SchemaError(f"features: невідома версія набору ознак '{version}'") from exc
    return frozenset(_VERSION_ORDER[: idx + 1])


def feature_space(
    label: LabelProvenance,
    *,
    version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    registry: Mapping[str, FeatureSpec] = FEATURES,
) -> tuple[str, ...]:
    """Повертає валідний простір ознак для навчання під задану мітку та версію набору.

    Фільтрує ознаки реєстру за чотирма правилами:
    1. Виключає `PRECOMPUTED` (ризик витоку майбутнього з агрегатів за весь період).
    2. Виключає `deferred` (поля схеми, які конвеєр наразі повертає тотожно NULL).
    3. Виключає ознаки пізніших версій (`spec.since > version`).
    4. За умови `LabelProvenance.INTERNAL` виключає `may_be_label_source` (запобігання тавтологічному витоку).
    """
    drop_label_sources = label is LabelProvenance.INTERNAL
    released = _released_versions(version)
    return tuple(
        name
        for name, spec in registry.items()
        if spec.source is not FeatureSource.PRECOMPUTED
        and not spec.deferred
        and spec.since in released
        and not (drop_label_sources and spec.may_be_label_source)
    )


def label_source_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Повертає перелік ознак, що потенційно формують внутрішню проксі-мітку."""
    return tuple(name for name, spec in registry.items() if spec.may_be_label_source)


def precomputed_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Повертає перелік попередньо розрахованих ознак, заборонених для навчання."""
    return tuple(name for name, spec in registry.items() if spec.source is FeatureSource.PRECOMPUTED)


def tier0_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Повертає ознаки базового шару (Tier 0), наявні без збагачення та не відкладені."""
    return tuple(name for name, spec in registry.items() if not spec.requires_enrichment and not spec.deferred)
