import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from varta.core.exceptions import ScoringError

LOG_ODDS_SPACE: Final = "log_odds"
SIGMOID_LINK: Final = "sigmoid"
# Прапорець заповненості препроцесора несе 1.0 там, де значення ознаки Є (історична назва колонки
# <ознака>__missing читається навпаки, тому порівняння винесене в іменовану сталу).
_PRESENT: Final = 1.0
# Допуск інваріанта адитивності. Розкладка підсумовує внески за ознаками, а raw_score - усі колонки
# матриці одним проходом; у float64 два порядки додавання тих самих ~40 доданків розходяться в
# останніх знаках. Допуск відносний до модуля бала: log-odds на реальних ознаках сягає десятків.
_ADDITIVITY_TOLERANCE: Final = 1e-9


@dataclass(slots=True, frozen=True)
class FeatureContribution:
    """Внесок однієї ознаки контракту в бал: значення, доданок і те, чи було значення спостережене."""

    value: float | None
    contribution: float
    observed: bool


@dataclass(slots=True, frozen=True)
class ScoreExplanation:
    """Розкладка бала однієї процедури в шкалі, де модель адитивна.

    base_value - вільний член, тобто частина бала, не приписана жодній ознаці; raw_score - бал
    моделі до посилання. Бал вітрини виходить з raw_score застосуванням output_link, тому сама
    розкладка лишається в log-odds: у шкалі ймовірності доданки не сумуються.
    """

    model_id: str
    explanation_space: str
    base_value: float
    raw_score: float
    output_link: str
    contributions: Mapping[str, FeatureContribution]


@dataclass(slots=True, frozen=True)
class FeatureLayout:
    """Як одна ознака контракту представлена колонками матриці моделі.

    Числова ознака дає одну колонку значення, номінальна - блок one-hot з кодом кожного рівня.
    Прапорець заповненості належить тій самій ознаці, а не окремому псевдопредиктору: інакше сума
    внесків за ознаками не дорівнювала б балу моделі.
    """

    name: str
    value_column: str | None
    category_columns: tuple[tuple[int, str], ...]
    presence_column: str | None

    @property
    def columns(self) -> tuple[str, ...]:
        """Усі колонки матриці, внесок яких належить цій ознаці."""
        value = (self.value_column,) if self.value_column is not None else ()
        categories = tuple(column for _, column in self.category_columns)
        presence = (self.presence_column,) if self.presence_column is not None else ()
        return (*value, *categories, *presence)


@dataclass(slots=True, frozen=True)
class AdditiveExplainer:
    """Згортає колонки лінійної моделі назад у ознаки контракту й розкладає бал за ними.

    Модель рахує на розгорнутих колонках (числові, one-hot рівні, прапорці заповненості), а контракт
    вітрини говорить про ознаки реєстру. Внесок ознаки - сума доданків усіх її колонок; за лінійністю
    сума внесків дорівнює балу, тому агрегація не втрачає нічого, крім деталізації за рівнями.
    """

    model_id: str
    intercept: float
    coefficients: Mapping[str, float]
    layout: tuple[FeatureLayout, ...]

    def __post_init__(self) -> None:
        """Колонка поза коефіцієнтами або ознака-дублікат зламали б розкладку тихо, а не при виклику."""
        unknown = sorted({column for item in self.layout for column in item.columns} - set(self.coefficients))
        if unknown:
            raise ScoringError(f"scoring: розкладка називає колонки поза коефіцієнтами моделі: {', '.join(unknown)}")
        names = [item.name for item in self.layout]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise ScoringError(f"scoring: ознака повторюється в розкладці: {', '.join(duplicated)}")

    def explain(self, row: Mapping[str, float]) -> ScoreExplanation:
        """Розкладка одного рядка матриці, поданого як значення за іменами колонок моделі.

        raw_score рахується по всіх колонках коефіцієнтів, а не як сума внесків: інакше інваріант
        base + Σcontributions == raw_score виконувався б тотожно й не ловив би колонки, яка не
        потрапила в жодну ознаку.
        """
        values = {column: self._value(row, column) for column in self.coefficients}
        raw_score = self.intercept + math.fsum(
            coefficient * values[column] for column, coefficient in self.coefficients.items()
        )
        return ScoreExplanation(
            model_id=self.model_id,
            explanation_space=LOG_ODDS_SPACE,
            base_value=self.intercept,
            raw_score=raw_score,
            output_link=SIGMOID_LINK,
            contributions={item.name: self._contribution(item, values) for item in self.layout},
        )

    def _contribution(self, item: FeatureLayout, values: Mapping[str, float]) -> FeatureContribution:
        """Доданок ознаки, її значення в шкалі моделі й факт спостереження значення."""
        contribution = math.fsum(self.coefficients[column] * values[column] for column in item.columns)
        observed = item.presence_column is None or values[item.presence_column] == _PRESENT
        return FeatureContribution(
            value=self._feature_value(item, values), contribution=contribution, observed=observed
        )

    @staticmethod
    def _feature_value(item: FeatureLayout, values: Mapping[str, float]) -> float | None:
        """Значення ознаки: сама величина для числової, код активного рівня для номінальної."""
        if item.value_column is not None:
            return values[item.value_column]
        active = [code for code, column in item.category_columns if values[column] == 1.0]
        return float(active[0]) if active else None

    @staticmethod
    def _value(row: Mapping[str, float], column: str) -> float:
        """Значення колонки з рядка; пропуск і нескінченність тут вже неприйнятні - їх знімає препроцесор."""
        if column not in row:
            raise ScoringError(f"scoring: у рядку немає колонки моделі '{column}'")
        value = float(row[column])
        if not math.isfinite(value):
            raise ScoringError(f"scoring: колонка '{column}' має не скінченне значення {value}")
        return value


def explanation_probability(explanation: ScoreExplanation) -> float:
    """Бал вітрини з розкладки: єдине місце, де log-odds перетворюється на ймовірність.

    Гілки за знаком: пряме 1/(1+exp(-z)) на великому від'ємному z переповнює експоненту помилкою
    замість того, щоб дати нуль, а бал має лишатися визначеним на будь-якому вході.
    """
    if explanation.output_link != SIGMOID_LINK:
        raise ScoringError(f"scoring: розкладка називає невідоме посилання '{explanation.output_link}'")
    if explanation.raw_score >= 0.0:
        return 1.0 / (1.0 + math.exp(-explanation.raw_score))
    exponent = math.exp(explanation.raw_score)
    return exponent / (1.0 + exponent)


def verify_explanation(
    explanation: ScoreExplanation,
    *,
    feature_names: Sequence[str],
    score: float,
    tolerance: float = _ADDITIVITY_TOLERANCE,
) -> None:
    """Ворота перед gold: розкладка, що не сходиться з балом, у вітрину не потрапляє.

    Перевіряються чотири речі: шкала розкладки, склад ознак, скінченність усіх чисел і дві рівності -
    base + Σcontributions == raw_score та link(raw_score) == бал. Перша ловить колонку, що випала з
    ознак, друга - розбіжність між балом і тим, чим його пояснюють.
    """
    if explanation.explanation_space != LOG_ODDS_SPACE:
        raise ScoringError(f"scoring: розкладка подана в шкалі '{explanation.explanation_space}', очікувалася log_odds")
    expected, present = tuple(feature_names), tuple(explanation.contributions)
    if expected != present:
        raise ScoringError(
            f"scoring: склад розкладки розійшовся з ознаками моделі: очікувалося {', '.join(expected)}, "
            f"отримано {', '.join(present)}"
        )
    unfinite = [
        name
        for name, item in explanation.contributions.items()
        if not math.isfinite(item.contribution) or (item.value is not None and not math.isfinite(item.value))
    ]
    if unfinite or not math.isfinite(explanation.base_value) or not math.isfinite(explanation.raw_score):
        raise ScoringError(f"scoring: розкладка містить не скінченні значення: {', '.join(unfinite) or 'бал'}")
    total = explanation.base_value + math.fsum(item.contribution for item in explanation.contributions.values())
    bound = tolerance * max(1.0, abs(explanation.raw_score))
    if abs(total - explanation.raw_score) > bound:
        raise ScoringError(
            f"scoring: сума внесків {total} розійшлася з балом моделі {explanation.raw_score} більше ніж на {bound}"
        )
    if abs(explanation_probability(explanation) - score) > tolerance:
        raise ScoringError(
            f"scoring: бал {score} не дорівнює розкладці через посилання {explanation.output_link} "
            f"({explanation_probability(explanation)})"
        )


def explanation_to_dict(explanation: ScoreExplanation) -> dict[str, Any]:
    """JSON-безпечний вигляд розкладки для колонки indicators вітрини."""
    return {
        "model_id": explanation.model_id,
        "explanation_space": explanation.explanation_space,
        "base_value": explanation.base_value,
        "raw_score": explanation.raw_score,
        "output_link": explanation.output_link,
        "contributions": {
            name: {"value": item.value, "contribution": item.contribution, "observed": item.observed}
            for name, item in explanation.contributions.items()
        },
    }
