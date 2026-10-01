from collections.abc import Iterable, Mapping
from typing import Any, Final

from varta.core.exceptions import SchemaError

from ._enums import FIRST_FITTED_CATEGORY_CODE, RESERVED_CATEGORY_CODES
from ._models import CategoryVocabulary

__all__ = ["category_vocabulary_from_dict", "category_vocabulary_to_dict", "fit_category_vocabulary"]

_VOCABULARY_KEYS: Final[frozenset[str]] = frozenset(
    {"codes", "feature_name", "n_fit_rows", "n_observed", "reserved", "version"}
)
_EXPECTED_RESERVED: Final[dict[str, int]] = {str(state): code for state, code in RESERVED_CATEGORY_CODES.items()}


def fit_category_vocabulary(values: Iterable[str | None], *, feature_name: str, version: str) -> CategoryVocabulary:
    """Коди значень категорійної ознаки, підібрані на навчальному вікні."""
    observed = 0
    n_fit_rows = 0
    distinct: set[str] = set()

    for value in values:
        n_fit_rows += 1
        if value is not None and value.strip():
            observed += 1
            distinct.add(value)

    codes = {value: index for index, value in enumerate(sorted(distinct), start=FIRST_FITTED_CATEGORY_CODE)}

    return CategoryVocabulary(
        version=version, feature_name=feature_name, codes=codes, n_fit_rows=n_fit_rows, n_observed=observed
    )


def category_vocabulary_to_dict(vocabulary: CategoryVocabulary) -> dict[str, Any]:
    """Серіалізує словник категорій у JSON-сумісну структуру з картою зарезервованих кодів станів."""
    return {
        "codes": {value: vocabulary.codes[value] for value in sorted(vocabulary.codes)},
        "feature_name": vocabulary.feature_name,
        "n_fit_rows": vocabulary.n_fit_rows,
        "n_observed": vocabulary.n_observed,
        "reserved": _EXPECTED_RESERVED,
        "version": vocabulary.version,
    }


def category_vocabulary_from_dict(data: Mapping[str, Any]) -> CategoryVocabulary:
    """Відновлює словник категорій зі словника з валідацією колізій та зарезервованих станів."""
    missing = sorted(_VOCABULARY_KEYS - data.keys())
    if missing:
        raise SchemaError(f"features: у словнику категорій бракує ключів: {', '.join(missing)}")

    reserved = {str(state): int(code) for state, code in data["reserved"].items()}
    if reserved != _EXPECTED_RESERVED:
        raise SchemaError("features: словник категорій підібрано за іншою розкладкою кодів стану")

    codes = {str(value): int(code) for value, code in data["codes"].items()}
    collisions = sorted(value for value, code in codes.items() if code < FIRST_FITTED_CATEGORY_CODE)
    if collisions:
        raise SchemaError(f"features: коди значень {', '.join(collisions)} зарезервовані під стани пропуску")

    if len(set(codes.values())) != len(codes):
        raise SchemaError("features: коди значень у словнику категорій повторюються")

    return CategoryVocabulary(
        version=str(data["version"]),
        feature_name=str(data["feature_name"]),
        codes=codes,
        n_fit_rows=int(data["n_fit_rows"]),
        n_observed=int(data["n_observed"]),
    )
