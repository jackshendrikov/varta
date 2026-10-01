from dataclasses import dataclass
from typing import Any


@dataclass(slots=True, frozen=True)
class BulkCopyReport:
    """Підсумок завантаження: кількість рядків і тривалість етапів."""

    fact_tender_rows: int
    dim_cpv_rows: int
    dim_region_rows: int
    fact_tender_copy_duration_s: float
    copy_duration_s: float
    index_duration_s: float
    analyze_duration_s: float
    total_duration_s: float

    @property
    def rows_per_second(self) -> float:
        """Повертає швидкість COPY таблиці fact_tender у рядках за секунду."""
        if self.fact_tender_copy_duration_s <= 0:
            return 0.0
        return self.fact_tender_rows / self.fact_tender_copy_duration_s

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики у форматі звіту про завантаження."""
        return {
            "fact_tender_rows": self.fact_tender_rows,
            "dim_cpv_rows": self.dim_cpv_rows,
            "dim_region_rows": self.dim_region_rows,
            "fact_tender_copy_duration_s": self.fact_tender_copy_duration_s,
            "copy_duration_s": self.copy_duration_s,
            "index_duration_s": self.index_duration_s,
            "analyze_duration_s": self.analyze_duration_s,
            "total_duration_s": self.total_duration_s,
            "rows_per_second": self.rows_per_second,
        }
