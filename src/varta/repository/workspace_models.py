from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID

from varta.core.workspace_contract import CaseStatus, ReviewVerdict
from varta.repository._read import ReadConnection
from varta.repository.models import ReadQuery, Record, TextFilter

type SnapshotProvider = Callable[[ReadConnection, "CaseData"], Awaitable[Record]]


@dataclass(frozen=True, slots=True)
class SavedSearchData:
    """Передає валідовану назву та фільтри приватного запиту."""

    name: str
    filters: Record


@dataclass(frozen=True, slots=True)
class SearchPatch:
    """Передає лише змінені поля збереженого запиту."""

    name: str | None = None
    filters: Record | None = None


@dataclass(frozen=True, slots=True)
class CaseData:
    """Передає процедуру та початковий стан власної перевірки."""

    tender_id: str
    dataset_id: str
    status: CaseStatus = "saved"
    note: str = ""


@dataclass(frozen=True, slots=True)
class CasePatch:
    """Передає змінювані поля перевірки без зміни її доказів."""

    status: CaseStatus | None = None
    note: str | None = None


@dataclass(frozen=True, slots=True)
class ReviewData:
    """Передає нову незмінну редакцію експертного висновку."""

    verdict: ReviewVerdict
    reason: str
    category: str
    evidence: tuple[Record, ...]
    rubric_version: str
    supersedes_id: UUID | None
    expected_revision: int


class WorkspaceQuery(ReadQuery):
    """Обмежує приватну сторінку та дозволяє фільтр стану чи процедури в публікації."""

    status: CaseStatus | None = None
    tender_id: TextFilter | None = None
    dataset_id: TextFilter | None = None
