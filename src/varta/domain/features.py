from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import median, quantiles
from typing import Any, Final

from varta.core.exceptions import SchemaError

# Квартилі потребують щонайменше двох точок; на одній statistics.quantiles кидає помилку.
_MIN_QUANTILE_POINTS: Final = 2
_SCALER_KEYS: Final[tuple[str, ...]] = ("centers", "feature_names", "n_fit_rows", "n_observed", "scales", "version")
_VOCABULARY_KEYS: Final[tuple[str, ...]] = ("codes", "feature_name", "n_fit_rows", "n_observed", "reserved", "version")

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
    """Шкала ознаки; бінарні й категорійні ознаки нормалізації не підлягають.

    CATEGORICAL - цілий код зі словника CategoryVocabulary, а не сире значення й не порядкова величина:
    відстані між кодами змісту не мають, тому такі колонки не масштабуються. У матриці лишається число,
    бо три причини відсутності значення мають власні зарезервовані коди й не потребують NaN.
    """

    CONTINUOUS = "continuous"
    COUNT = "count"
    BINARY = "binary"
    CATEGORICAL = "categorical"


class FeatureSetVersion(StrEnum):
    """Версія складу простору ознак; випущена версія не змінюється від появи нових записів у реєстрі."""

    V1 = "v1"
    V2 = "v2"
    V3 = "v3"


# Порядок випуску версій: ознака входить у простір версії, не ранішої за названу в її since.
_VERSION_ORDER: Final[tuple[FeatureSetVersion, ...]] = (
    FeatureSetVersion.V1,
    FeatureSetVersion.V2,
    FeatureSetVersion.V3,
)
# Версія за замовчуванням змінюється тільки явним рішенням: інакше додавання запису в реєстр мовчки
# змінило б простір навчання всіх наявних моделей і зробило б їхні метрики непорівнянними.
DEFAULT_FEATURE_SET_VERSION: Final = FeatureSetVersion.V1


class CategoryState(StrEnum):
    """Три різні причини, чому категорійна ознака не має значення; кожна дістає власний код."""

    UNKNOWN = "unknown"
    NOT_ENRICHED = "not_enriched"
    ABSENT = "absent"


# Коди станів фіксовані й спільні для всіх категорійних ознак: значення зі словника починаються після них.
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
    # Версія набору, з якої ознака входить у простір навчання; ранішим версіям вона не належить.
    since: FeatureSetVersion = FeatureSetVersion.V1


@dataclass(slots=True, frozen=True)
class CategoryVocabulary:
    """Словник однієї категорійної ознаки, підібраний на навчальному вікні: значення - цілий код."""

    version: str
    feature_name: str
    codes: Mapping[str, int]
    # Скільки рядків подано в підбір і скільки з них мали непорожнє значення: словник із трьох значень,
    # підібраний на сотні рядків, і той самий словник на сотні тисяч - різної надійності.
    n_fit_rows: int
    n_observed: int

    def encode(self, value: str | None, *, enriched: bool) -> int:
        """Код значення або код стану; три причини відсутності значення розрізняються, а не зливаються в один пропуск.

        enriched описує сам рядок, а не поле: незбагачений рядок не має поля структурно, тому значення в
        ньому не існує за побудовою, і передане разом із enriched=False значення - розбіжність виклику,
        а не дані. Порожній рядок прирівнюється до відсутнього поля: пробіли категорією не є.
        """
        if not enriched:
            if value is not None and value.strip():
                raise SchemaError(
                    f"features: ознака '{self.feature_name}' має значення '{value}' у незбагаченому рядку - "
                    "поле там відсутнє структурно"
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
    "log_amount": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Логарифм очікуваної вартості: log1p суми у гривнях. Визначений лише для процедур у гривні - "
            "суми в різних валютах непорівнянні, і курс на дату процедури довіднику невідомий."
        ),
        since=FeatureSetVersion.V2,
    ),
    "amount_to_threshold_ratio": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Відношення очікуваної вартості до застосовного на дату порога. Визначене лише там, де поріг "
            "застосовний і додатний, поза режимом відкладеного розкриття: нульова підлога драбини дала б "
            "ділення на нуль, а не нескінченне відношення."
        ),
        since=FeatureSetVersion.V2,
    ),
    "category_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Категорія предмета закупівлі як код зі словника навчального вікна; на незбагачених рядках "
            "походить із дивізіону CPV, тому доступна на всій сукупності."
        ),
        since=FeatureSetVersion.V2,
    ),
    "cpv2_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Дивізіон CPV (дві цифри) як код зі словника навчального вікна.",
        since=FeatureSetVersion.V2,
    ),
    "cpv4_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Група CPV (чотири цифри) як код зі словника навчального вікна.",
        since=FeatureSetVersion.V2,
    ),
    "method_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Тип процедури (procurementMethodType) як код зі словника навчального вікна.",
        since=FeatureSetVersion.V2,
    ),
    "entity_kind_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Тип замовника як код зі словника навчального вікна. Поле приходить лише зі збагаченням, а "
            "перелік його значень відкритий, тому значення поза словником дістає код невідомого."
        ),
        since=FeatureSetVersion.V2,
    ),
    "disclosure_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Режим розкриття смуги на дату відліку (mandatory, voluntary, deferred) як код зі словника "
            "навчального вікна. Період чинності правил у предиктори не входить і зберігається окремо як "
            "ознака когорти, бо на наявних межах він сталий у межах кожного вікна оцінювання."
        ),
        since=FeatureSetVersion.V2,
    ),
    "month": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Календарний місяць процедури як код зі словника навчального вікна; береться з regime_date, "
            "яка вже виражена в київському календарі, бо бюджетний рік локальний."
        ),
        since=FeatureSetVersion.V2,
    ),
    "buyer_region_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Регіон замовника як код зі словника навчального вікна; поле відоме лише на збагаченому "
            "зрізі, тому решта рядків дістає код структурної відсутності."
        ),
        since=FeatureSetVersion.V2,
    ),
    "context_not_enriched": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Рядок не збагачений через API: поля збагаченого зрізу відсутні в ньому структурно, а не як "
            "пропуск значення. Відокремлює причину пропуску від самого пропуску."
        ),
        since=FeatureSetVersion.V2,
    ),
    "supplier_observed_age_days": FeatureSpec(
        group=FeatureGroup.SUPPLIER_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Дні від першої спостереженої появи постачальника в каркасі до ретроспективної дати відліку "
            "рядка. Попередні появи рахуються строго раніше за неї, тому величина описує спостережену "
            "участь, а не вік юридичної особи: до початку каркаса дані відсутні."
        ),
        since=FeatureSetVersion.V2,
    ),
    "supplier_history_support": FeatureSpec(
        group=FeatureGroup.SUPPLIER_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Кількість попередніх спостережень постачальника в каркасі строго до ретроспективної дати "
            "відліку рядка; відрізняє коротку історію від спостереженого нуля."
        ),
        since=FeatureSetVersion.V2,
    ),
    "supplier_left_censored": FeatureSpec(
        group=FeatureGroup.SUPPLIER_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Найраніша видима рядкові поява потрапляє у вікно від початку каркаса до кінця смуги "
            "відкладеного розкриття, тому вік постачальника є нижньою оцінкою."
        ),
        since=FeatureSetVersion.V2,
    ),
    "supplier_no_previous_history": FeatureSpec(
        group=FeatureGroup.SUPPLIER_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Постачальник до ретроспективної дати відліку в каркасі не спостерігався, тому вік не "
            "визначений; це інша причина пропуску, ніж відсутність збагачення."
        ),
        since=FeatureSetVersion.V2,
    ),
    "pair_prior_count_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Кількість попередніх взаємодій пари (замовник, постачальник) у вікні 90 днів до "
            "ретроспективної дати відліку; події того самого дня в історію рядка не входять."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_prior_value_kop_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Сума попередніх договорів пари у вікні 90 днів, цілі копійки. Додаються лише суми у гривні: "
            "події в іншій валюті або без суми лишаються в кількості, але не в сумі."
        ),
        since=FeatureSetVersion.V3,
    ),
    "supplier_share_in_buyer_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Частка суми пари в сумі портфеля замовника за вікно 90 днів. Портфель із нульовою сумою дає "
            "NULL, а не нуль: невідомі суми вікна не є спостереженою відсутністю постачальника."
        ),
        since=FeatureSetVersion.V3,
    ),
    "buyer_supplier_diversity_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Кількість різних постачальників замовника у вікні 90 днів до ретроспективної дати відліку.",
        since=FeatureSetVersion.V3,
    ),
    "supplier_buyer_diversity_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Кількість різних замовників постачальника у вікні 90 днів до ретроспективної дати відліку.",
        since=FeatureSetVersion.V3,
    ),
    "buyer_history_support_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Кількість попередніх подій замовника у вікні 90 днів; відрізняє коротку історію від "
            "спостереженого нуля в частці й різноманітності."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_window_censored_90d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Вікно 90 днів досягає початку каркаса або смуги відкладеного розкриття, тому нуль подій у "
            "ньому є нижньою оцінкою, а не спостереженою відсутністю взаємодії."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_prior_count_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Кількість попередніх взаємодій пари (замовник, постачальник) у вікні 365 днів до "
            "ретроспективної дати відліку; події того самого дня в історію рядка не входять."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_prior_value_kop_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Сума попередніх договорів пари у вікні 365 днів, цілі копійки. Додаються лише суми у гривні: "
            "події в іншій валюті або без суми лишаються в кількості, але не в сумі."
        ),
        since=FeatureSetVersion.V3,
    ),
    "supplier_share_in_buyer_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Частка суми пари в сумі портфеля замовника за вікно 365 днів. Портфель із нульовою сумою дає "
            "NULL, а не нуль: невідомі суми вікна не є спостереженою відсутністю постачальника."
        ),
        since=FeatureSetVersion.V3,
    ),
    "buyer_supplier_diversity_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Кількість різних постачальників замовника у вікні 365 днів до ретроспективної дати відліку.",
        since=FeatureSetVersion.V3,
    ),
    "supplier_buyer_diversity_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description="Кількість різних замовників постачальника у вікні 365 днів до ретроспективної дати відліку.",
        since=FeatureSetVersion.V3,
    ),
    "buyer_history_support_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Кількість попередніх подій замовника у вікні 365 днів; відрізняє коротку історію від "
            "спостереженого нуля в частці й різноманітності."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_window_censored_365d": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Вікно 365 днів досягає початку каркаса або смуги відкладеного розкриття, тому нуль подій у "
            "ньому є нижньою оцінкою, а не спостереженою відсутністю взаємодії."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_first_time": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Пара (замовник, постачальник) до ретроспективної дати відліку в допустимій історії не "
            "спостерігалася. Рахується на всій історії, а не у вікні: подія поза вікном робить пару "
            "знайомою, і нуль у вікні тоді описує паузу, а не початок взаємодії."
        ),
        since=FeatureSetVersion.V3,
    ),
    "pair_days_since_last": FeatureSpec(
        group=FeatureGroup.PAIR_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Дні від останньої попередньої взаємодії пари до ретроспективної дати відліку; NULL, якщо "
            "попередніх взаємодій пари немає."
        ),
        since=FeatureSetVersion.V3,
    ),
    "audit_known_outcomes_365d": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Кількість попередніх процедур замовника з відомим результатом моніторингу у вікні 365 днів "
            "до regime_date. Поточна процедура і висновки, опубліковані не раніше за неї, виключені. "
            "Значення рахує окремий pilot-білдер історії; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_positive_outcomes_365d": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Кількість попередніх процедур замовника з підтвердженим порушенням у тому самому вікні 365 "
            "днів. Критерій той самий, що й у target: конфлікт моніторингів однієї процедури дає одну "
            "позитивну подію. Значення рахує окремий pilot-білдер; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_laplace_rate_365d": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Згладжена за Лапласом частка підтверджених порушень замовника у вікні 365 днів: "
            "(positive + 1) / (known + 2). Згладжування не дає одній події дати частку 0 або 1. "
            "Значення рахує окремий pilot-білдер; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_published_conclusions_365d": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.COUNT,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Кількість попередніх процедур замовника з опублікованим висновком у вікні 365 днів, включно "
            "з тими, чий результат лишився невідомим: увага ДАСУ до замовника і її наслідок - різні речі. "
            "Значення рахує окремий pilot-білдер; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_days_since_last_conclusion": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Дні від останнього опублікованого висновку замовника до regime_date; рахується по всій "
            "попередній історії, а не лише у вікні, тому пауза довша за вікно теж спостережна. NULL, "
            "якщо попередніх висновків немає. Значення рахує окремий pilot-білдер; конвеєр - NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_no_prior_audit": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "У вікні 365 днів до regime_date замовник не має жодного відомого результату моніторингу, "
            "тому згладжена частка описує лише пріор, а не спостереження. Значення рахує окремий "
            "pilot-білдер; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
    ),
    "audit_history_365d_censored": FeatureSpec(
        group=FeatureGroup.AUDIT_HISTORY,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            "Початок вікна 365 днів передує найранішому спостереженому висновку цього замовника, тому "
            "нуль подій у вікні є нижньою оцінкою, а не спостереженою відсутністю моніторингу. Значення "
            "рахує окремий pilot-білдер; конвеєр емітує колонку тотожно NULL."
        ),
        deferred=True,
        since=FeatureSetVersion.V3,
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


def feature_space(
    label: LabelProvenance,
    *,
    version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    registry: Mapping[str, FeatureSpec] = FEATURES,
) -> tuple[str, ...]:
    """Імена ознак, допустимі для навчання під задане походження мітки й версію набору, у порядку реєстру.

    Чотири правила. Перше безумовне: precomputed-агрегати Kaggle пораховані за весь період 2022-2025, тож у
    рядку ранішої дати містять майбутнє й виключаються за будь-якої мітки. Друге теж безумовне: deferred -
    це колонка контракту, яку конвеєр емітує тотожно NULL, і подавати її моделі означало б додати вимір
    без жодної інформації. Третє відносне: may_be_label_source прибирається лише за внутрішньої мітки, бо
    тоді ознака й мітка описують ту саму поведінку. Зовнішня мітка (моніторинг ДАСУ) і відсутність мітки
    такого збігу не мають, тому для них пороговий, дробильний і концентраційний блоки лишаються - інакше
    модель втратила б саме ті ознаки, заради яких будувалися індикатори. Четверте відсікає майбутні версії:
    ознака входить у простір лише з версії, названої в since, тому поява нового запису в реєстрі не змінює
    складу вже випущеної версії й не робить метрики навчених на ній моделей непорівнянними.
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


def fit_category_vocabulary(values: Iterable[str | None], *, feature_name: str, version: str) -> CategoryVocabulary:
    """Коди значень категорійної ознаки, підібрані на навчальному вікні.

    Підбір іде тільки по навчальних значеннях: значення, яке вперше трапилося поза навчальним вікном, у
    словник не потрапляє й дістає код невідомого - інакше модель отримала б вимір, недоступний на момент
    навчання. Упорядкування лексикографічне, а не за частотою чи порядком появи: перестановка вхідних
    рядків не має міняти коди, бо словник зберігається поруч із моделлю й має відтворюватися дослівно.
    Порожні значення категорією не є й коду не отримують - їх покривають зарезервовані коди станів.
    """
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
    """JSON-безпечний вигляд словника; розкладка станів пишеться поруч, бо без неї коди не читаються."""
    return {
        "codes": {value: vocabulary.codes[value] for value in sorted(vocabulary.codes)},
        "feature_name": vocabulary.feature_name,
        "n_fit_rows": vocabulary.n_fit_rows,
        "n_observed": vocabulary.n_observed,
        "reserved": {str(state): code for state, code in RESERVED_CATEGORY_CODES.items()},
        "version": vocabulary.version,
    }


def category_vocabulary_from_dict(data: Mapping[str, Any]) -> CategoryVocabulary:
    """Відновлення словника з JSON; неузгоджений вміст - SchemaError, а не мовчазне перекодування."""
    missing = [key for key in _VOCABULARY_KEYS if key not in data]
    if missing:
        raise SchemaError(f"features: у словнику категорій бракує ключів {', '.join(missing)}")
    reserved = {str(state): int(code) for state, code in data["reserved"].items()}
    # Словник, підібраний за іншою розкладкою станів, мовчки переплутав би причини пропуску між собою.
    if reserved != {str(state): code for state, code in RESERVED_CATEGORY_CODES.items()}:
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
            spec.since.value,
            spec.description,
        ]
        for name, spec in registry.items()
    ]
    dated = _listing(tuple(name for name, spec in registry.items() if spec.dating is not None))
    deferred = tuple(name for name, spec in registry.items() if spec.deferred)
    external = feature_space(LabelProvenance.EXTERNAL, registry=registry)
    internal = feature_space(LabelProvenance.INTERNAL, registry=registry)
    dropped_by_label = [name for name in external if name not in set(internal)]
    released = _released_versions(DEFAULT_FEATURE_SET_VERSION)
    later = tuple(name for name, spec in registry.items() if spec.since not in released)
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
                "since",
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
        "- Правило 4: ознака входить у простір навчання лише з версії набору, названої в колонці `since`. "
        "Склад уже випущеної версії від появи нового запису в реєстрі не змінюється, інакше метрики "
        f"навчених на ній моделей стали б непорівнянними. Версія за замовчуванням - "
        f"`{DEFAULT_FEATURE_SET_VERSION.value}`; прибирає з неї: {_listing(later)}.",
        "",
        f"Розмір простору: external - {len(external)}, internal - {len(internal)}, none - {len(external)}.",
        "",
        "Розмір простору за версіями: "
        + "; ".join(
            f"{item.value} - external {len(feature_space(LabelProvenance.EXTERNAL, version=item, registry=registry))}, "
            f"internal {len(feature_space(LabelProvenance.INTERNAL, version=item, registry=registry))}"
            for item in _VERSION_ORDER
        )
        + ".",
    ]
    return "\n".join(lines) + "\n"


def _released_versions(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Версії, випущені не пізніше за задану; ознака належить простору, якщо її since серед них."""
    if version not in _VERSION_ORDER:
        raise SchemaError(f"features: невідома версія набору ознак '{version}'")
    return frozenset(_VERSION_ORDER[: _VERSION_ORDER.index(version) + 1])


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
