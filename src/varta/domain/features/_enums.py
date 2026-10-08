from collections.abc import Mapping
from enum import StrEnum
from typing import Final


class FeatureGroup(StrEnum):
    """Тематичний блок ознаки; визначає, з якого індикатора вона походить."""

    THRESHOLD = "threshold"
    SPLITTING = "splitting"
    CONCENTRATION = "concentration"
    TEMPORAL = "temporal"
    COUNTERPARTY = "counterparty"
    PRICE = "price"
    CAUSE = "cause"
    CONTEXT = "context"
    SUPPLIER_HISTORY = "supplier_history"
    PAIR_HISTORY = "pair_history"
    AUDIT_HISTORY = "audit_history"


class FeatureSource(StrEnum):
    """Походження значення: перераховане у вікні до дати процедури, готовий агрегат Kaggle або зовнішнє джерело."""

    COMPUTED = "computed"
    PRECOMPUTED = "precomputed"
    EXTERNAL = "external"


class FeatureDtype(StrEnum):
    """Шкала ознаки; бінарні й категорійні ознаки нормалізації не підлягають."""

    CONTINUOUS = "continuous"
    COUNT = "count"
    BINARY = "binary"
    CATEGORICAL = "categorical"


class FeatureSetVersion(StrEnum):
    """Версія складу простору ознак."""

    V1 = "v1"
    V2 = "v2"
    V3 = "v3"
    V4 = "v4"


# Порядок випуску версій: ознака входить у простір версії, не ранішої за названу в її since.
_VERSION_ORDER: Final[tuple[FeatureSetVersion, ...]] = (
    FeatureSetVersion.V1,
    FeatureSetVersion.V2,
    FeatureSetVersion.V3,
    FeatureSetVersion.V4,
)
DEFAULT_FEATURE_SET_VERSION: Final = FeatureSetVersion.V1


class CategoryState(StrEnum):
    """Три різні причини, чому категорійна ознака не має значення; кожна дістає власний код."""

    UNKNOWN = "unknown"
    NOT_ENRICHED = "not_enriched"
    ABSENT = "absent"


RESERVED_CATEGORY_CODES: Final[Mapping[CategoryState, int]] = {
    CategoryState.UNKNOWN: 0,
    CategoryState.NOT_ENRICHED: 1,
    CategoryState.ABSENT: 2,
}
FIRST_FITTED_CATEGORY_CODE: Final = 3


class LabelProvenance(StrEnum):
    """Походження мітки, під яку добирається простір ознак: зовнішня, сконструйована з наших даних або відсутня."""

    EXTERNAL = "external"
    INTERNAL = "internal"
    NONE = "none"
