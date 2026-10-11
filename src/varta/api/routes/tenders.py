from datetime import UTC, date, datetime, time
from typing import Annotated, Final
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask

from varta.api.dependencies import (
    ReadContext,
    get_detail_repository,
    get_export_limits,
    get_export_sessions,
    get_tender_repository,
    get_watchlist_repository,
    reject_repeated_params,
)
from varta.api.export import ExportLimits, ExportSessions, TenderExport, export_filename
from varta.api.presenters import coverage, explanation_data, mapping, metadata, tender_detail, tender_summary
from varta.api.routes.watchlist import load_card_indicators
from varta.core.exceptions import ApiError
from varta.models.api.common import DataResponse, Meta, Page
from varta.models.api.data import ExplanationData, Monitoring, RelatedTender, SortApplied, TenderDetail, TenderPage
from varta.models.api.queries import DatasetQuery, MonitoringParams, RelatedParams, TenderFilterParams, TenderParams
from varta.repository.models import NestedQuery, Record, TenderQuery
from varta.repository.protocols import DetailRepository, TenderRepository, WatchlistRepository

router = APIRouter(tags=["Procedures"])
type Tenders = Annotated[TenderRepository, Depends(get_tender_repository)]
type Details = Annotated[DetailRepository, Depends(get_detail_repository)]
type Indicators = Annotated[WatchlistRepository, Depends(get_watchlist_repository)]
type ExportSessionsDep = Annotated[ExportSessions, Depends(get_export_sessions)]
type ExportLimitsDep = Annotated[ExportLimits, Depends(get_export_limits)]
type TenderId = Annotated[str, Path(min_length=1, max_length=256)]


async def require_tender(repository: TenderRepository, identifier: str) -> Record:
    row = await repository.get(identifier)
    if row is None:
        raise ApiError(404, "resource_not_found", "Процедуру не знайдено в опублікованому наборі")
    return row


_SORT_NAMES: Final[dict[str, SortApplied]] = {
    "score": "score_desc",
    "percentile": "percentile_desc",
    "date": "date_desc",
}


def publication_query(query: TenderQuery, meta: Meta) -> tuple[TenderQuery, SortApplied]:
    """Узгоджує запит із можливостями публікації: без страт процентиль замінюється балом, групи недоступні."""
    if meta.ranking.stratified:
        return query, _SORT_NAMES[query.ordering]
    if query.priority_band is not None:
        raise ApiError(422, "unavailable_in_publication", "Група пріоритету недоступна в цій публікації")
    if query.sort == "percentile":
        query = query.model_copy(update={"sort": "score"})
    return query, _SORT_NAMES[query.ordering]


def parse_query(params: TenderFilterParams) -> TenderQuery:
    """Збирає запит із параметрів до будь-якого звернення до сховища."""
    try:
        return params.query()
    except ValidationError as exc:
        raise ApiError(422, "invalid_query", "Фільтри чи сортування несумісні; перевірте параметри відбору") from exc


def resolve_query(query: TenderQuery, meta: Meta) -> tuple[TenderQuery, SortApplied]:
    """Звіряє запит із опублікованим набором; спільне для стрічки й вивантаження."""
    query, sort_applied = publication_query(query, meta)
    if any(
        day is not None and not meta.period.from_date <= day <= meta.period.to
        for day in (query.from_date, query.to_date)
    ):
        raise ApiError(422, "invalid_query", "Період виходить за межі опублікованих даних")
    return query, sort_applied


@router.get("/tenders", response_model=TenderPage)
async def list_tenders(
    params: Annotated[TenderParams, Query()], repository: Tenders, context: ReadContext
) -> TenderPage:
    """Відбирає оцінені процедури або каталог зі стабільним підписаним курсором."""
    parsed = parse_query(params)
    meta = metadata(context[1])
    query, sort_applied = resolve_query(parsed, meta)
    page = await repository.list(query)
    return TenderPage(
        items=[tender_summary(row, meta) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=meta,
        sort_applied=sort_applied,
    )


@router.get(
    "/tenders/export",
    response_class=StreamingResponse,
    dependencies=[Depends(reject_repeated_params)],
    responses={
        200: {
            "description": "CSV з UTF-8 BOM: заголовки українською, суми десятковими рядками, дати ISO",
            "content": {"text/csv": {"schema": {"type": "string"}}},
            "headers": {
                "X-Export-Per-Buyer-Dropped": {
                    "description": "true, якщо обмеження за замовником не застосовано через вартість запиту",
                    "schema": {"type": "string"},
                }
            },
        }
    },
)
async def export_tenders(
    params: Annotated[TenderFilterParams, Query()], sessions: ExportSessionsDep, limits: ExportLimitsDep
) -> StreamingResponse:
    """Вивантажує відбір у CSV потоком: сторінки за курсором, ліміт рядків, до двох вивантажень одночасно."""
    parsed = parse_query(params)
    export = TenderExport(
        sessions, lambda meta: resolve_query(parsed, meta)[0], limits, requested_dataset=params.dataset_id
    )
    await export.open()
    headers = {"Content-Disposition": f'attachment; filename="{export_filename(datetime.now(UTC))}"'}
    if export.per_buyer_dropped:
        headers["X-Export-Per-Buyer-Dropped"] = "true"
    # Фонове звільнення страхує слот, якщо клієнт обірвав з'єднання до першого читання потоку
    return StreamingResponse(
        export.chunks(),
        media_type="text/csv; charset=utf-8",
        headers=headers,
        background=BackgroundTask(export.release),
    )


@router.get("/tenders/{id}", response_model=DataResponse[TenderDetail])
async def get_tender(
    id: TenderId,
    _params: Annotated[DatasetQuery, Query()],
    repository: Tenders,
    details: Details,
    indicators: Indicators,
    context: ReadContext,
) -> DataResponse[TenderDetail]:
    row = await require_tender(repository, id)
    features = await details.features(id)
    card = await load_card_indicators(indicators, row)
    meta = metadata(context[1])
    return DataResponse(
        data=tender_detail(row, mapping(features.get("features", {})), meta, context[1], card), meta=meta
    )


@router.get("/tenders/{id}/explanation", response_model=DataResponse[ExplanationData])
async def get_explanation(
    id: TenderId, _params: Annotated[DatasetQuery, Query()], repository: Tenders, details: Details, context: ReadContext
) -> DataResponse[ExplanationData]:
    row = await require_tender(repository, id)
    features = await details.features(id)
    meta = metadata(context[1])
    names = context[1].manifest["feature_names"]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ApiError(503, "dataset_unavailable", "Метадані моделі недоступні")
    return DataResponse(data=explanation_data(row, mapping(features.get("features", {})), meta, names), meta=meta)


@router.get("/tenders/{id}/monitorings", response_model=Page[Monitoring])
async def get_monitorings(
    id: TenderId,
    params: Annotated[MonitoringParams, Query()],
    repository: Tenders,
    details: Details,
    context: ReadContext,
) -> Page[Monitoring]:
    focal = await require_tender(repository, id)
    meta = metadata(context[1])
    query = NestedQuery(tender_id=id, scope=params.scope, limit=params.limit, cursor=params.cursor)
    page = await details.monitorings(query, focal.get("buyer_id"))
    day = tender_summary(focal, meta).regime_date
    items = monitoring_summaries(page.items, params.scope, day)
    return Page(
        items=items, next_cursor=page.next_cursor, has_more=page.has_more, dataset_id=page.dataset_id, meta=meta
    )


@router.get("/tenders/{id}/related", response_model=Page[RelatedTender])
async def get_related(
    id: TenderId, params: Annotated[RelatedParams, Query()], repository: Tenders, details: Details, context: ReadContext
) -> Page[RelatedTender]:
    focal = await require_tender(repository, id)
    meta = metadata(context[1])
    query = NestedQuery(tender_id=id, relation=params.relation, limit=params.limit, cursor=params.cursor)
    page = await details.related(query, focal)
    return Page(
        items=[
            RelatedTender(
                tender=tender_summary(row, meta),
                relation=params.relation,
                series_id=str(row["series_id"]) if row["series_id"] else None,
            )
            for row in page.items
        ],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=meta,
    )


def monitoring_summaries(rows: list[Record], scope: str, day: date) -> list[Monitoring]:
    """Зберігає статус і час висновку окремо від доступності історії моделі."""
    midnight = datetime.combine(day, time(), ZoneInfo("Europe/Kyiv")).astimezone(UTC)
    items = []
    known_statuses = {"active", "addressed", "declined", "completed", "closed", "stopped", "cancelled", "draft"}
    for row in rows:
        conclusion_at = row["conclusion_published_at"]
        before = conclusion_at < midnight if isinstance(conclusion_at, datetime) else None
        items.append(
            Monitoring.model_validate(
                {
                    "id": row["monitoring_id"],
                    "tender_id": row["tender_id"],
                    "tender_code": row.get("tender_code"),
                    "scope": scope,
                    "raw_status": row["status"],
                    "status": row["status"] if row["status"] in known_statuses else "unknown",
                    "conclusion": {
                        "violation_occurred": row["violation_occurred"],
                        "violation_types": row["violation_types"] or [],
                    }
                    if conclusion_at is not None or row["violation_occurred"] is not None or row["violation_types"]
                    else None,
                    "conclusion_published_at": conclusion_at,
                    "observed_at": row["api_observed_at"],
                    "modified_at": row["api_date_modified"],
                    "focal_date": day,
                    "temporal_relation": "unknown"
                    if before is None
                    else ("before_focal" if before else "on_or_after_focal"),
                    "available_to_model": before if scope == "buyer_history" else row["available_before_tender"],
                    "coverage": coverage(int(row["api_observed_at"] is not None), 1, unit="source_observations"),
                }
            )
        )
    return items
