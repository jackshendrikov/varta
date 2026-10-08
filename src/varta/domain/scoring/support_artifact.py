from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.enums import DisclosureRegime
from varta.domain.scoring.artifact import ScorerArtifact, category_column_name, deserialize_artifact, serialize_artifact
from varta.domain.scoring.explanation import SIGMOID_LINK, AdditiveExplainer, FeatureLayout
from varta.domain.scoring.support import ModelSupport

__all__ = [
    "SUPPORT_KEY",
    "SupportArtifact",
    "deserialize_support_artifact",
    "serialize_support_artifact",
    "support_explainer",
]

SUPPORT_KEY: Final = "support"
_OUTPUT_LINK_KEY: Final = "output_link"
_UAH: Final = "UAH"


@dataclass(slots=True, frozen=True)
class SupportArtifact:
    """Артефакт скорера області підтримки: параметри моделі та межі суми, за якими бал визначений."""

    scorer: ScorerArtifact
    support: ModelSupport


def serialize_support_artifact(artifact: SupportArtifact) -> dict[str, Any]:
    """Серіалізує артефакт у формат замороженого скорера з розширенням support і явним посиланням sigmoid."""
    return {
        **serialize_artifact(artifact.scorer),
        _OUTPUT_LINK_KEY: SIGMOID_LINK,
        SUPPORT_KEY: {
            "min_value_kop": artifact.support.min_value_kop,
            "max_value_kop": artifact.support.max_value_kop,
            "disclosure": DisclosureRegime.MANDATORY.value,
            "currency": _UAH,
        },
    }


def _bound(support: Mapping[str, Any], key: str) -> int:
    """Читає межу як ціле число копійок: дробове або булеве значення відхиляється, а не округлюється."""
    value = support.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"support artifact: support.{key} має бути цілим числом копійок, отримано {value!r}")
    return value


def deserialize_support_artifact(data: Mapping[str, Any]) -> SupportArtifact:
    """Відновлює артефакт зі словника; без support чи з іншим посиланням артефакт відхиляється."""
    if data.get(_OUTPUT_LINK_KEY) != SIGMOID_LINK:
        raise SchemaError(
            f"support artifact: output_link має бути {SIGMOID_LINK}, отримано {data.get(_OUTPUT_LINK_KEY)!r}"
        )
    support = data.get(SUPPORT_KEY)
    if not isinstance(support, Mapping):
        raise SchemaError("support artifact: бракує об'єкта support із межами суми")
    return SupportArtifact(
        scorer=deserialize_artifact(data),
        support=ModelSupport(
            min_value_kop=_bound(support, "min_value_kop"), max_value_kop=_bound(support, "max_value_kop")
        ),
    )


def support_explainer(artifact: ScorerArtifact) -> AdditiveExplainer:
    """Будує розкладку в log-odds без прапорців пропуску: їх у специфікації області підтримки немає."""
    numeric = frozenset(artifact.numeric_feature_names)
    layout = tuple(
        FeatureLayout(
            name=name,
            value_column=name if name in numeric else None,
            category_columns=tuple(
                (code, category_column_name(name, code)) for code in artifact.category_levels.get(name, ())
            ),
            presence_column=None,
        )
        for name in artifact.feature_names
    )
    covered = {column for item in layout for column in item.columns}
    if covered != set(artifact.output_feature_names):
        raise ScoringError("support artifact: колонки моделі не збігаються з колонками розкладки ознак")
    return AdditiveExplainer(
        model_id=artifact.model_id, intercept=artifact.intercept, coefficients=artifact.coefficients, layout=layout
    )
