from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import median, quantiles
from typing import Any, Final

from varta.core.exceptions import SchemaError

# Квартилі потребують щонайменше двох точок; на одній statistics.quantiles кидає помилку.
_MIN_QUANTILE_POINTS: Final = 2
_SCALER_KEYS: Final[tuple[str, ...]] = ("centers", "feature_names", "n_fit_rows", "n_observed", "scales", "version")

# Віконні ознаки концентрації датуються regime_date процедури-award, а не датою підпису договору.
# Діагностика датування розділяє зміну часової осі й неповне покриття датами підпису.
_WINDOW_DATING: Final = "regime_date proxy; чутливість до осі та покриття виміряно діагностикою датування"


class FeatureGroup(StrEnum):
    """Тематичний блок ознаки; визначає, з якого індикатора вона походить."""

    THRESHOLD = "threshold"
    SPLITTING = "splitting"
    CONCENTRATION = "concentration"
    TEMPORAL = "temporal"
    COUNTERPARTY = "counterparty"
    PRICE = "price"
    CAUSE = "cause"


class FeatureSource(StrEnum):
    """Походження значення: перераховане у вікні до дати процедури, готовий агрегат Kaggle або зовнішнє джерело."""

    COMPUTED = "computed"
    PRECOMPUTED = "precomputed"
    EXTERNAL = "external"


class FeatureDtype(StrEnum):
    """Шкала ознаки; бінарні ознаки нормалізації не підлягають."""

    CONTINUOUS = "continuous"
    COUNT = "count"
    BINARY = "binary"


class LabelProvenance(StrEnum):
    """Походження мітки, під яку добирається простір ознак: зовнішня, сконструйована з наших даних або відсутня."""

    EXTERNAL = "external"
    INTERNAL = "internal"
    NONE = "none"


@dataclass(slots=True, frozen=True)
class FeatureSpec:
    """Опис однієї колонки простору ознак: блок, походження, шкала і два прапорці допустимості."""

    group: FeatureGroup
    source: FeatureSource
    dtype: FeatureDtype
    # Ознака рахується лише на збагаченому зрізі (ярус 2), тому на суцільній сукупності відсутня.
    requires_enrichment: bool
    # Ознака описує ту саму поведінку, з якої може будуватися внутрішня проксі-мітка
    may_be_label_source: bool
    description: str
    # Колонка вже є в контракті, але конвеєр емітує її тотожно NULL: спроєктована, ще не реалізована.
    deferred: bool = False
    # Непорожнє - ознака датована проксі (не власною подією); текст називає проксі й де виміряно зсув.
    dating: str | None = None


@dataclass(slots=True, frozen=True)
class RobustScalerParams:
    """Параметри робастної нормалізації, зафіксовані на навчальному вікні й застосовні до будь-якого рядка."""

    version: str
    feature_names: tuple[str, ...]
    centers: Mapping[str, float]
    scales: Mapping[str, float]
    # Скільки не-None значень пішло в підбір кожної ознаки: одне n_fit_rows на всіх приховало б, що
    # ознака зі збагаченого зрізу підібрана на сотнях значень, а не на сотнях тисяч поданих рядків.
    n_observed: Mapping[str, int]
    n_fit_rows: int


# Імена - стабільний контракт колонок ind_tender; порядок вставлення задає порядок простору ознак.
FEATURES: Final[dict[str, FeatureSpec]] = {
    "distance_to_salient_threshold": FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Відстань очікуваної вартості до найближчого зверху значущого порога, нормована на поріг.",
    ),
    "in_salient_band_1pct": FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Очікувана вартість потрапляє у смугу 1 % під значущим порогом.",
    ),
    "distance_to_category_threshold": FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=True,
        may_be_label_source=True,
        description=(
            "Те саме для порога, звуженого категорією предмета закупівлі; лише на збагаченому зрізі. "
            "Конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
    ),
    "in_category_band_1pct": FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=True,
        may_be_label_source=True,
        description=(
            "Належність до смуги 1 % під категорійним порогом; лише на збагаченому зрізі. "
            "Конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
    ),
    "local_density_loo_ratio": FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Локальна густина під порогом у формі leave-one-out: сам рядок у власний знаменник не входить. "
            "Конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
    ),
    "series_length": FeatureSpec(
        group=FeatureGroup.SPLITTING,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Кількість процедур серії того самого замовника й предмета у вікні 30 днів.",
    ),
    "series_sum_crosses_threshold": FeatureSpec(
        group=FeatureGroup.SPLITTING,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Сума серії перетинає поріг, якого жоден окремий договір серії не перетинає.",
    ),
    "buyer_hhi_window": FeatureSpec(
        group=FeatureGroup.CONCENTRATION,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="HHI портфеля замовника у шкалі 0..1, перерахований у вікні до дати процедури.",
        dating=_WINDOW_DATING,
    ),
    "top_supplier_share_window": FeatureSpec(
        group=FeatureGroup.CONCENTRATION,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Частка найбільшого постачальника в портфелі замовника у вікні до дати процедури.",
        dating=_WINDOW_DATING,
    ),
    "top_supplier_share_cpv5_window": FeatureSpec(
        group=FeatureGroup.CONCENTRATION,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Те саме в межах CPV5 у вікні до дати процедури.",
        dating=_WINDOW_DATING,
    ),
    "december_weight": FeatureSpec(
        group=FeatureGroup.TEMPORAL,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Перевищення грудневої активності замовника над медіаною попередніх місяців року.",
    ),
    "q4_weight": FeatureSpec(
        group=FeatureGroup.TEMPORAL,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Те саме для місяців четвертого кварталу.",
    ),
    "days_to_award": FeatureSpec(
        group=FeatureGroup.TEMPORAL,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=True,
        may_be_label_source=False,
        description=(
            "Кількість днів від дати процедури до дати договору; contract_date_signed заповнений лише "
            "на збагаченому зрізі, проксі-дати для нього немає. Із травня 2024 поле порожнє і там: "
            "API не віддає dateSigned в об'єкті contract, тому на 2024-2025 роках ознаки немає зовсім."
        ),
    ),
    "supplier_age_days": FeatureSpec(
        group=FeatureGroup.COUNTERPARTY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=True,
        may_be_label_source=False,
        description=(
            "Кількість днів від першої відомої появи постачальника до дати договору; спирається на "
            "contract_date_signed зі збагаченого зрізу, тому поділяє його обрив із травня 2024."
        ),
    ),
    "is_cross_region": FeatureSpec(
        group=FeatureGroup.COUNTERPARTY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=True,
        may_be_label_source=False,
        description=(
            "Регіон постачальника відрізняється від регіону замовника; supplier_region відомий лише "
            "на збагаченому зрізі."
        ),
    ),
    "competitive_rate": FeatureSpec(
        group=FeatureGroup.CONCENTRATION,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Частка конкурентних процедур контрагента, агрегат Kaggle за весь період 2022-2025.",
    ),
    "single_bidder_rate": FeatureSpec(
        group=FeatureGroup.CONCENTRATION,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Частка процедур з єдиним учасником, агрегат Kaggle за весь період 2022-2025.",
    ),
    "avg_discount_pct": FeatureSpec(
        group=FeatureGroup.PRICE,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Середня знижка контрагента, агрегат Kaggle за весь період 2022-2025.",
    ),
    "total_awards": FeatureSpec(
        group=FeatureGroup.COUNTERPARTY,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Кількість договорів контрагента, агрегат Kaggle за весь період 2022-2025.",
    ),
    "total_value": FeatureSpec(
        group=FeatureGroup.COUNTERPARTY,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Сумарна вартість договорів контрагента, агрегат Kaggle за весь період 2022-2025.",
    ),
    "total_bids": FeatureSpec(
        group=FeatureGroup.COUNTERPARTY,
        source=FeatureSource.PRECOMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description="Кількість поданих пропозицій контрагента, агрегат Kaggle за весь період 2022-2025.",
    ),
}


def feature_space(label: LabelProvenance, *, registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Імена ознак, допустимі для навчання під задане походження мітки, у порядку реєстру.

    Три правила. Перше безумовне: precomputed-агрегати Kaggle пораховані за весь період 2022-2025, тож у
    рядку ранішої дати містять майбутнє й виключаються за будь-якої мітки. Друге теж безумовне: deferred -
    це колонка контракту, яку конвеєр емітує тотожно NULL, і подавати її моделі означало б додати вимір
    без жодної інформації. Третє відносне: may_be_label_source прибирається лише за внутрішньої мітки, бо
    тоді ознака й мітка описують ту саму поведінку. Зовнішня мітка (моніторинг ДАСУ) і відсутність мітки
    такого збігу не мають, тому для них пороговий, дробильний і концентраційний блоки лишаються - інакше
    модель втратила б саме ті ознаки, заради яких будувалися індикатори.
    """
    drop_label_sources = label is LabelProvenance.INTERNAL
    return tuple(
        name
        for name, spec in registry.items()
        if spec.source is not FeatureSource.PRECOMPUTED
        and not spec.deferred
        and not (drop_label_sources and spec.may_be_label_source)
    )


def label_source_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Ознаки, з поведінки яких може бути сконструйована внутрішня проксі-мітка."""
    return tuple(name for name, spec in registry.items() if spec.may_be_label_source)


def precomputed_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Готові агрегати Kaggle; у реєстрі присутні як задокументована заборона, а не як кандидати."""
    return tuple(name for name, spec in registry.items() if spec.source is FeatureSource.PRECOMPUTED)


def tier0_names(registry: Mapping[str, FeatureSpec] = FEATURES) -> tuple[str, ...]:
    """Ознаки з наявними значеннями на суцільній сукупності: без збагачення і не відкладені.

    Це про наявність даних, а не про допустимість: precomputed-агрегати сюди входять, бо значення в них є.
    Допустимість вирішує лише feature_space, тому простір ознак яруса 1 - перетин двох переліків.
    """
    return tuple(name for name, spec in registry.items() if not spec.requires_enrichment and not spec.deferred)


def fit_robust_scaler(
    rows: Iterable[Mapping[str, float | None]], feature_names: Sequence[str], *, version: str
) -> RobustScalerParams:
    """Медіана як центр і міжквартильний розмах як масштаб для кожної названої ознаки.

    Медіана й IQR замість середнього й стандартного відхилення: розподіли індикаторів мають важкий правий
    хвіст (одна процедура на мільярд гривень зсунула б середнє), а квартилі до неї нечутливі. None не
    вважається нулем і в підбір параметрів не входить: відсутність ознаки має свою причину й нулем не є.
    Вироджені випадки дають масштаб 1.0, тобто ознака лише центрується: нульовий або невизначений розмах
    (менше двох значень, усі значення однакові) як дільник дав би нескінченність, а підміна його
    довільною сталою тихо змінила б шкалу лише цієї ознаки. Ознака, для якої немає жодного значення,
    лишається нейтральною (центр 0.0, масштаб 1.0) - зсувати нічого. Скільки значень насправді пішло в
    підбір, зберігається в n_observed окремо для кожної ознаки: n_fit_rows рахує подані рядки, а ознака
    зі збагаченого зрізу може бути підібрана на кількох сотнях значень з тих сотень тисяч рядків, і без
    n_observed контракт scaler_<version>.json подавав би це число як обсяг підбору всіх ознак. Рішення,
    які саме ознаки масштабувати, ухвалює виклик: бінарні шкалюванню не підлягають і не передаються.
    """
    names = tuple(feature_names)
    collected: dict[str, list[float]] = {name: [] for name in names}
    n_fit_rows = 0
    for row in rows:
        n_fit_rows += 1
        for name in names:
            value = row.get(name)
            if value is not None:
                collected[name].append(float(value))
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    n_observed: dict[str, int] = {}
    for name in names:
        centers[name], scales[name] = _center_scale(collected[name])
        n_observed[name] = len(collected[name])
    return RobustScalerParams(
        version=version,
        feature_names=names,
        centers=centers,
        scales=scales,
        n_observed=n_observed,
        n_fit_rows=n_fit_rows,
    )


def apply_robust_scaler(row: Mapping[str, float | None], params: RobustScalerParams) -> dict[str, float | None]:
    """Нормалізований рядок рівно з іменами params.feature_names; решта ключів не переноситься.

    Відсутній ключ і None дають None: пропуск лишається пропуском, щоб його обробила модель, а не
    імпутація нулем, яка приписала б рядку центр розподілу.
    """
    scaled: dict[str, float | None] = {}
    for name in params.feature_names:
        value = row.get(name)
        scaled[name] = None if value is None else (float(value) - params.centers[name]) / params.scales[name]
    return scaled


def robust_scaler_to_dict(params: RobustScalerParams) -> dict[str, Any]:
    """JSON-безпечний вигляд параметрів; ключі відсортовані, порядок feature_names збережений."""
    return {
        "centers": {name: params.centers[name] for name in sorted(params.centers)},
        "feature_names": list(params.feature_names),
        "n_fit_rows": params.n_fit_rows,
        "n_observed": {name: params.n_observed[name] for name in sorted(params.n_observed)},
        "scales": {name: params.scales[name] for name in sorted(params.scales)},
        "version": params.version,
    }


def robust_scaler_from_dict(data: Mapping[str, Any]) -> RobustScalerParams:
    """Відновлення параметрів із JSON; неповний або неузгоджений вміст - SchemaError, а не мовчазний дефолт."""
    missing = [key for key in _SCALER_KEYS if key not in data]
    if missing:
        raise SchemaError(f"features: у параметрах скейлера бракує ключів {', '.join(missing)}")
    names = tuple(str(name) for name in data["feature_names"])
    centers = {str(name): float(value) for name, value in data["centers"].items()}
    scales = {str(name): float(value) for name, value in data["scales"].items()}
    n_observed = {str(name): int(value) for name, value in data["n_observed"].items()}
    # Ознака без центру, масштабу чи лічильника зупинила б застосування на першому ж рядку - краще впасти тут.
    incomplete = [name for name in names if name not in centers or name not in scales or name not in n_observed]
    if incomplete:
        raise SchemaError(f"features: ознаки без центру, масштабу або лічильника: {', '.join(incomplete)}")
    return RobustScalerParams(
        version=str(data["version"]),
        feature_names=names,
        centers=centers,
        scales=scales,
        n_observed=n_observed,
        n_fit_rows=int(data["n_fit_rows"]),
    )


def render_feature_registry(registry: Mapping[str, FeatureSpec] = FEATURES) -> str:
    """Markdown-таблиця реєстру з трьома правилами виключення прописом і переліком ознак, які кожне прибирає."""
    rows = [
        [
            name,
            spec.group.value,
            spec.source.value,
            spec.dtype.value,
            _flag(spec.requires_enrichment),
            _flag(spec.deferred),
            _flag(spec.may_be_label_source),
            spec.dating or "-",
            spec.description,
        ]
        for name, spec in registry.items()
    ]
    dated = _listing(tuple(name for name, spec in registry.items() if spec.dating is not None))
    deferred = tuple(name for name, spec in registry.items() if spec.deferred)
    external = feature_space(LabelProvenance.EXTERNAL, registry=registry)
    internal = feature_space(LabelProvenance.INTERNAL, registry=registry)
    dropped_by_label = [name for name in external if name not in set(internal)]
    lines = [
        "# Реєстр ознак",
        "",
        "Контракт колонок вітрини `ind_tender`. Файл згенеровано кодом; правки вручну не зберігаються.",
        "",
        *_markdown_table(
            [
                "name",
                "group",
                "source",
                "dtype",
                "requires_enrichment",
                "deferred",
                "may_be_label_source",
                "dating",
                "description",
            ],
            rows,
        ),
        "",
        f"Колонка `dating`: ознака датована проксі-подією, а не власною. Стосується: {dated}. "
        "Чутливість до осі та покриття виміряно діагностикою датування "
        "(`reports/metrics/dating_sensitivity.json`); дати підпису відомі не для всього портфеля.",
        "",
        "## Виключення з простору навчання",
        "",
        "- Правило 1: ознаки з `source = precomputed` не входять у простір навчання за жодного походження "
        "мітки, бо пораховані за весь період 2022-2025 і в рядку ранішої дати містять майбутнє. "
        f"Прибирає: {_listing(precomputed_names(registry))}.",
        "- Правило 2: ознаки з `deferred = true` не входять у простір навчання за жодного походження мітки: "
        "колонка присутня в контракті `ind_tender`, але конвеєр емітує її тотожно NULL, тож вона додала б "
        f"вимір без інформації. Прибирає: {_listing(deferred)}.",
        "- Правило 3: ознаки з `may_be_label_source = true` виключаються лише за `LabelProvenance.INTERNAL`, "
        "бо внутрішня проксі-мітка будується з тієї самої поведінки, яку ознака описує. Для "
        "`LabelProvenance.EXTERNAL` (моніторинг Держаудитслужби) і `LabelProvenance.NONE` вони лишаються. "
        f"Прибирає додатково: {_listing(tuple(dropped_by_label))}.",
        "",
        f"Розмір простору: external - {len(external)}, internal - {len(internal)}, none - {len(external)}.",
    ]
    return "\n".join(lines) + "\n"


def _center_scale(values: list[float]) -> tuple[float, float]:
    """Центр і масштаб однієї ознаки; вироджений розмах замінюється на 1.0 (лише центрування).

    Масштаб 1.0 сам по собі не розрізняє порожню колонку і сталу: обидві дають (0.0, 1.0) або (c, 1.0).
    Розрізняє їх n_observed поруч: 0 - значень не було взагалі, більше нуля разом з масштабом 1.0 -
    значення були, але їхній міжквартильний розмах вироджений (стала або менше двох спостережень).
    """
    if not values:
        return 0.0, 1.0
    center = float(median(values))
    if len(values) < _MIN_QUANTILE_POINTS:
        return center, 1.0
    q25, _, q75 = quantiles(values, n=4, method="inclusive")
    scale = q75 - q25
    return center, scale if scale > 0.0 else 1.0


def _flag(value: bool) -> str:
    """Прапорець у вигляді, придатному для таблиці звіту."""
    return "так" if value else "ні"


def _listing(names: Sequence[str]) -> str:
    """Перелік імен через кому; порожній перелік позначається прочерком, а не порожнім місцем."""
    return ", ".join(names) if names else "-"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує рядки Markdown-таблиці із заголовком, роздільником і рядками даних."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]
