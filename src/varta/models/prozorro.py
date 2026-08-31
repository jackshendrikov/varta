from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(slots=True, frozen=True)
class RawTender:
    id: str
    status_code: int
    body: dict[str, Any] | None
    fetched_at: datetime
