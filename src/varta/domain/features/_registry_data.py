from typing import Final

from ._enums import FeatureDtype, FeatureGroup, FeatureSetVersion, FeatureSource
from ._models import FeatureSpec

__all__ = ["FEATURES"]

_WINDOW_DATING: Final = "regime_date proxy; чутливість до осі та покриття виміряно діагностикою датування"


def _threshold_band(bounds: str) -> FeatureSpec:
    """Описує одну смугу відношення очікуваної вартості до застосовного порога."""
    return FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.BINARY,
        requires_enrichment=False,
        may_be_label_source=True,
        description=(
            f"Відношення очікуваної вартості до застосовного на дату порога лежить у смузі {bounds}. "
            "Невідомий або незастосовний поріг дає нуль у всіх смугах, а не окрему категорію."
        ),
        since=FeatureSetVersion.V4,
    )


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
        description="Очікувана вартість потрапляє у смугу 1% під значущим порогом.",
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
            "Належність до смуги 1% під категорійним порогом; лише на збагаченому зрізі. "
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
            "Регіон постачальника відрізняється від регіону замовника; supplier_region є лише на збагаченому зрізі."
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
            "застосовний і додатний, поза режимом відкладеного розкриття."
        ),
        since=FeatureSetVersion.V2,
    ),
    "threshold_band_lt_0_90": _threshold_band("[0; 0,9)"),
    "threshold_band_0_90_1_00": _threshold_band("[0,9; 1,0)"),
    "threshold_band_1_00_1_10": _threshold_band("[1,0; 1,1)"),
    "threshold_band_1_10_1_25": _threshold_band("[1,1; 1,25)"),
    "threshold_band_1_25_1_50": _threshold_band("[1,25; 1,5)"),
    "threshold_band_ge_1_50": _threshold_band("[1,5; +inf)"),
    "category_code": FeatureSpec(
        group=FeatureGroup.CONTEXT,
        source=FeatureSource.COMPUTED,
        dtype=FeatureDtype.CATEGORICAL,
        requires_enrichment=False,
        may_be_label_source=False,
        description=(
            "Категорія предмета закупівлі як код зі словника навчального вікна; на незбагачених рядках "
            "походить із CPV, тому доступна на всій сукупності."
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
            "Дні від першої спостереженої появи постачальника в каркасі. Попередні появи рахуються строго раніше за "
            "неї, тому величина описує спостережену участь, а не вік юридичної особи: до початку каркаса дані відсутні."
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
