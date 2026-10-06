from typing import Final, Literal

from varta.core.read_contract import JSON_SAFE_INTEGER_MAX

type CaseStatus = Literal["saved", "in_progress", "completed"]
type ReviewVerdict = Literal["risk_confirmed", "risk_not_confirmed", "insufficient_info"]

WORKSPACE_TEXT_MAX_LENGTH: Final = 5000
SAVED_SEARCH_NAME_MAX_LENGTH: Final = 120
EVIDENCE_MAX_COUNT: Final = 20
EVIDENCE_REFERENCE_MAX_LENGTH: Final = 2048
IDEMPOTENCY_KEY_MAX_LENGTH: Final = 256
WORKSPACE_CURSOR_NAMESPACE: Final = "workspace"
REVISION_HEADER_MAX_LENGTH: Final = len(str(JSON_SAFE_INTEGER_MAX)) + len('""')
