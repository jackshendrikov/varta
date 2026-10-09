from collections.abc import Mapping
from typing import Final, Literal

from varta.core.read_contract import JSON_SAFE_INTEGER_MAX

type CaseStatus = Literal["saved", "in_progress", "completed"]
type ReviewVerdict = Literal["risk_confirmed", "risk_not_confirmed", "insufficient_info"]
type ReviewCategory = Literal["competition", "procedure_splitting", "supplier_concentration", "other"]
type RubricVersion = Literal["varta-expert-review-v1"]

WORKSPACE_TEXT_MAX_LENGTH: Final = 5000
SAVED_SEARCH_NAME_MAX_LENGTH: Final = 120
EVIDENCE_MAX_COUNT: Final = 20
EVIDENCE_REFERENCE_MAX_LENGTH: Final = 2048
IDEMPOTENCY_KEY_MAX_LENGTH: Final = 256
WORKSPACE_CURSOR_NAMESPACE: Final = "workspace"
REVISION_HEADER_MAX_LENGTH: Final = len(str(JSON_SAFE_INTEGER_MAX)) + len('""')

RUBRIC_VERSION: Final[RubricVersion] = "varta-expert-review-v1"
REVIEW_CATEGORY_LABELS: Final[Mapping[ReviewCategory, str]] = {
    "competition": "Конкуренція",
    "procedure_splitting": "Можливе дроблення закупівель",
    "supplier_concentration": "Концентрація постачальників",
    "other": "Інше",
}
REVIEW_VERDICT_LABELS: Final[Mapping[ReviewVerdict, str]] = {
    "risk_confirmed": "Ризик підтверджено",
    "risk_not_confirmed": "Ризик не підтверджено",
    "insufficient_info": "Недостатньо інформації",
}
REVIEW_VERDICT_RULES: Final[Mapping[ReviewVerdict, str]] = {
    "risk_confirmed": (
        "Потрібні обґрунтування й щонайменше один доказ; висновок є думкою перевіряючого щодо сигналу, "
        "а не юридичним фактом."
    ),
    "risk_not_confirmed": "Обґрунтування обов'язкове: поясніть, чому сигнал не підтвердився.",
    "insufficient_info": "Обґрунтування обов'язкове: зазначте, якої саме інформації бракує для висновку.",
}
REVIEW_REASON_RULE: Final = (
    f"Обґрунтування - звичайний текст від 1 до {WORKSPACE_TEXT_MAX_LENGTH} символів; розмітка не інтерпретується."
)
REVIEW_EVIDENCE_RULE: Final = (
    f"До {EVIDENCE_MAX_COUNT} доказів: посилання http або https чи JSON Pointer на поле зафіксованого знімка перевірки."
)
REVIEW_CATEGORY_NOTE: Final = "Категорія позначає тему перевірки, а не доведене порушення."
