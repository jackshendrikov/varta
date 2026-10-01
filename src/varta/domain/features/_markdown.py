from collections.abc import Mapping, Sequence

from ._enums import _VERSION_ORDER, DEFAULT_FEATURE_SET_VERSION, LabelProvenance
from ._models import FeatureSpec
from ._registry import _released_versions, feature_space, precomputed_names
from ._registry_data import FEATURES

__all__ = ["render_feature_registry"]

_TABLE_HEADERS = (
    "name",
    "group",
    "source",
    "dtype",
    "requires_enrichment",
    "deferred",
    "may_be_label_source",
    "dating",
    "since",
    "description",
)


def render_feature_registry(registry: dict[str, FeatureSpec] | None = None) -> str:
    """Генерує Markdown-документацію реєстру ознак `ind_tender`.

    Включає зведену таблицю специфікацій, правила фільтрації для навчання,
    а також підсумкові розміри просторів ознак для різних джерел міток і версій.
    """
    if registry is None:
        registry = FEATURES

    rows, dated_features, deferred_features, later_features = _collect_registry_subsets(registry)

    external = feature_space(LabelProvenance.EXTERNAL, registry=registry)
    internal = feature_space(LabelProvenance.INTERNAL, registry=registry)
    dropped_by_label = [name for name in external if name not in set(internal)]

    sections = [
        "# Реєстр ознак",
        "",
        "Контракт колонок `ind_tender`",
        "",
        *_markdown_table(_TABLE_HEADERS, rows),
        "",
        f"Колонка `dating`: ознака датована проксі-подією, а не власною. Стосується: {_listing(dated_features)}. "
        "Чутливість до осі та покриття виміряно діагностикою датування (`reports/metrics/dating_sensitivity.json`).",
        "",
        _render_exclusions(
            precomputed=precomputed_names(registry),
            deferred=deferred_features,
            dropped_by_label=dropped_by_label,
            later=later_features,
        ),
        "",
        _render_summary(external_len=len(external), internal_len=len(internal), registry=registry),
    ]
    return "\n".join(sections) + "\n"


def _collect_registry_subsets(
    registry: Mapping[str, FeatureSpec],
) -> tuple[list[list[str]], list[str], list[str], list[str]]:
    """Проходить реєстр за один цикл: готує рядки таблиці та виокремлює списки ознак за критеріями."""
    released = _released_versions(DEFAULT_FEATURE_SET_VERSION)
    rows: list[list[str]] = []
    dated: list[str] = []
    deferred: list[str] = []
    later: list[str] = []

    for name, spec in registry.items():
        rows.append(
            [
                name,
                spec.group.value,
                spec.source.value,
                spec.dtype.value,
                _flag(spec.requires_enrichment),
                _flag(spec.deferred),
                _flag(spec.may_be_label_source),
                spec.dating or "-",
                spec.since.value,
                spec.description,
            ]
        )
        if spec.dating is not None:
            dated.append(name)
        if spec.deferred:
            deferred.append(name)
        if spec.since not in released:
            later.append(name)

    return rows, dated, deferred, later


def _render_exclusions(
    *, precomputed: Sequence[str], deferred: Sequence[str], dropped_by_label: Sequence[str], later: Sequence[str]
) -> str:
    """Формує розділ опису правил виключення ознак із простору навчання."""
    return "\n".join(
        [
            "## Виключення з простору навчання",
            "",
            "- Правило 1: ознаки з `source = precomputed` не входять у простір навчання за жодного походження мітки, "
            "бо пораховані за весь період 2022-2025 і в рядку ранішої дати містять майбутнє. "
            f"Прибирає: {_listing(precomputed)}.",
            "- Правило 2: ознаки з `deferred = true` не входять у простір навчання "
            "за жодного походження мітки: колонка "
            "присутня в контракті `ind_tender`, але конвеєр емітує її як NULL, тож вона додала б вимір без інформації. "
            f"Прибирає: {_listing(deferred)}.",
            "- Правило 3: ознаки з `may_be_label_source = true` виключаються лише за `LabelProvenance.INTERNAL`, "
            "бо внутрішня проксі-мітка будується з тієї самої поведінки, яку ознака описує. "
            "Для `LabelProvenance.EXTERNAL` "
            "(моніторинг Держаудитслужби) і `LabelProvenance.NONE` вони лишаються. "
            f"Прибирає додатково: {_listing(dropped_by_label)}.",
            "- Правило 4: ознака входить у простір навчання лише з версії набору (з колонки `since`). "
            "Склад уже випущеної версії від появи нового запису в реєстрі не змінюється, "
            "бо метрики навчених моделей стали б непорівнянними. "
            f"Версія за замовчуванням - `{DEFAULT_FEATURE_SET_VERSION.value}`; прибирає з неї: {_listing(later)}.",
        ]
    )


def _render_summary(*, external_len: int, internal_len: int, registry: Mapping[str, FeatureSpec]) -> str:
    """Формує підсумок розмірностей просторів ознак за типами міток і версіями."""
    version_stats = "; ".join(
        f"{ver.value} - external {len(feature_space(LabelProvenance.EXTERNAL, version=ver, registry=registry))}, "
        f"internal {len(feature_space(LabelProvenance.INTERNAL, version=ver, registry=registry))}"
        for ver in _VERSION_ORDER
    )
    return (
        f"Розмір простору: external - {external_len}, internal - {internal_len}, none - {external_len}.\n\n"
        f"Розмір простору за версіями: {version_stats}."
    )


def _flag(value: bool) -> str:
    """Повертає текстове представлення булевого прапорця для звіту."""
    return "так" if value else "ні"


def _listing(names: Sequence[str]) -> str:
    """Форматує послідовність імен через кому або повертає прочерк для порожнього списку."""
    return ", ".join(names) if names else "-"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує рядки таблиці Markdown з заголовком, сепаратором і рядками даних."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]
