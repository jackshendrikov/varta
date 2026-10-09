from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query
from pydantic import ValidationError

from varta.api.buyer_presenters import (
    activity_data,
    buyer_summary,
    concentration_data,
    months,
    next_month,
    series_summary,
    supplier_amounts,
    supplier_summary,
)
from varta.api.dependencies import ReadContext, get_buyer_repository
from varta.api.presenters import metadata
from varta.api.routes.tenders import Details, monitoring_summaries
from varta.core.exceptions import ApiError
from varta.core.read_contract import (
    CONCENTRATION_WINDOW_DAYS,
    IDENTIFIER_MAX_LENGTH,
    MAX_BUYER_ACTIVITY_ROWS,
    MAX_BUYER_CHART_MONTHS,
)
from varta.models.api.buyers import BuyerActivity, BuyerConcentration, BuyerSummary, Series, SupplierPage
from varta.models.api.common import DataResponse, Page, Period
from varta.models.api.data import Monitoring
from varta.models.api.queries import (
    BuyerActivityParams,
    BuyerChartParams,
    BuyerParams,
    BuyerProfileParams,
    BuyerSeriesParams,
    NestedParams,
    SupplierParams,
)
from varta.repository.models import BuyerTabQuery, NestedQuery, Record
from varta.repository.protocols import BuyerRepository

router = APIRouter(tags=["Buyers"])
type Buyers = Annotated[BuyerRepository, Depends(get_buyer_repository)]
type BuyerId = Annotated[str, Path(min_length=1, max_length=IDENTIFIER_MAX_LENGTH)]


async def require_buyer(repository: BuyerRepository, identifier: str) -> Record:
    row = await repository.get(identifier)
    if row is None:
        raise ApiError(404, "resource_not_found", "Замовника не знайдено в опублікованому наборі")
    return row


def chart_range(params: BuyerChartParams, period: Period, *, concentration: bool = False) -> tuple[date, date]:
    """Обмежує місячні точки без прихованої обрізки календарного дня."""
    upper = next_month(period.to) if concentration else period.to
    lower = period.from_date.replace(day=1) if concentration else period.from_date
    start, end = params.date_from or lower, params.date_to or upper
    if params.date_from is None and params.date_to is None and len(months(start, end)) > MAX_BUYER_CHART_MONTHS:
        start = months(start, end)[-MAX_BUYER_CHART_MONTHS]
    if not lower <= start <= end <= upper or len(months(start, end)) > MAX_BUYER_CHART_MONTHS:
        raise ApiError(
            422,
            "invalid_query",
            f"Оберіть період у межах опублікованих даних, не більше {MAX_BUYER_CHART_MONTHS} місяців",
        )
    if concentration:
        if start.day != 1 or end.day != 1:
            raise ApiError(422, "invalid_query", "Точки концентрації датовані початком місяця")
    elif (start != period.from_date and start.day != 1) or (end != period.to and (end + timedelta(days=1)).day != 1):
        raise ApiError(422, "invalid_query", "Місячні проєкції підтримують цілі місяці або межі опублікованого періоду")
    return start, end


@router.get(
    "/buyers",
    response_model=Page[BuyerSummary],
    description="Агрегати за весь опублікований каталог і всі валюти; "
    "довільні period/region/CPV/currency-зрізи не підготовлено (422).",
)
async def list_buyers(
    params: Annotated[BuyerParams, Query()], repository: Buyers, context: ReadContext
) -> Page[BuyerSummary]:
    try:
        query = params.query()
    except ValidationError as exc:
        raise ApiError(422, "invalid_query", "Сортування чи фільтри несумісні з обраною сукупністю") from exc
    page = await repository.list(query)
    amounts = await repository.amounts([str(row["buyer_id"]) for row in page.items]) if page.items else []
    return Page(
        items=[buyer_summary(row, amounts) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=metadata(context[1]),
    )


@router.get(
    "/buyers/{id}",
    response_model=DataResponse[BuyerSummary],
    description="Профіль за обраним періодом/CPV5/валютою. Без фільтрів: весь каталог; суми розділено за валютами.",
)
async def get_buyer(
    id: BuyerId, params: Annotated[BuyerProfileParams, Query()], repository: Buyers, context: ReadContext
) -> DataResponse[BuyerSummary]:
    row = await require_buyer(repository, id)
    meta = metadata(context[1])
    if any(value is not None for value in (params.date_from, params.date_to, params.currency, params.cpv)):
        start, end = params.date_from or meta.period.from_date, params.date_to or meta.period.to
        if not meta.period.from_date <= start <= end <= meta.period.to:
            raise ApiError(422, "invalid_query", "Період виходить за межі опублікованих даних")
        counts, amounts = await repository.profile(
            BuyerTabQuery(buyer_id=id, date_from=start, date_to=end, currency=params.currency, cpv=params.cpv)
        )
        summary = buyer_summary({**row, **counts}, amounts).model_copy(
            update={
                "scope": "filtered_catalog",
                "date_from": start,
                "date_to": end,
                "currency": params.currency,
                "cpv": params.cpv,
            }
        )
    else:
        summary = buyer_summary(row, await repository.amounts([id]))
    return DataResponse(data=summary, meta=meta)


@router.get(
    "/buyers/{id}/activity",
    response_model=DataResponse[BuyerActivity],
    description=f"Місячні партиції без CPV-зрізу; default: останні {MAX_BUYER_CHART_MONTHS} місяців. "
    "Фактичні межі повертаються в data.",
)
async def get_activity(
    id: BuyerId, params: Annotated[BuyerActivityParams, Query()], repository: Buyers, context: ReadContext
) -> DataResponse[BuyerActivity]:
    await require_buyer(repository, id)
    meta = metadata(context[1])
    start, end = chart_range(params, meta.period)
    rows = await repository.timeline(
        BuyerTabQuery(buyer_id=id, currency=params.currency, date_from=start.replace(day=1), date_to=end)
    )
    if len(rows) > MAX_BUYER_ACTIVITY_ROWS:
        raise ApiError(503, "dataset_unavailable", "Кількість місячних партицій перевищує підтримувану межу")
    return DataResponse(
        data=activity_data(rows, start, end, params.currency, comparable=params.comparison == "comparable"), meta=meta
    )


@router.get(
    "/buyers/{id}/concentration",
    response_model=DataResponse[BuyerConcentration],
    description=f"Готовий UAH-портфель [as_of−{CONCENTRATION_WINDOW_DAYS} днів, as_of), "
    "без CPV-зрізу та валютної конвертації; "
    f"максимум {MAX_BUYER_CHART_MONTHS} точок, включно з початком місяця після кінця каталогу. "
    f"Default: останні {MAX_BUYER_CHART_MONTHS} точок.",
)
async def get_concentration(
    id: BuyerId, params: Annotated[BuyerChartParams, Query()], repository: Buyers, context: ReadContext
) -> DataResponse[BuyerConcentration]:
    if params.currency != "UAH":
        raise ApiError(422, "invalid_query", "Концентрація підготовлена лише для гривневого портфеля")
    await require_buyer(repository, id)
    meta = metadata(context[1])
    start, end = chart_range(params, meta.period, concentration=True)
    rows = await repository.timeline(
        BuyerTabQuery(buyer_id=id, date_from=start.replace(day=1), date_to=end), concentration=True
    )
    return DataResponse(data=concentration_data(rows, start, end), meta=meta)


@router.get(
    "/buyers/{id}/suppliers",
    response_model=SupplierPage,
    description="Підготовлений портфель однієї валюти за весь опублікований період; "
    "period/CPV-зрізи повертають 422. Підсумок незалежний від сторінки.",
)
async def get_suppliers(
    id: BuyerId, params: Annotated[SupplierParams, Query()], repository: Buyers, context: ReadContext
) -> SupplierPage:
    await require_buyer(repository, id)
    query = BuyerTabQuery(buyer_id=id, currency=params.currency, limit=params.limit, cursor=params.cursor)
    page = await repository.suppliers(query)
    summary = supplier_amounts(await repository.supplier_amounts(query), id, params.currency)
    return SupplierPage(
        items=[supplier_summary(row, summary, params.currency) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=metadata(context[1]),
        summary=summary,
    )


@router.get("/buyers/{id}/series", response_model=Page[Series])
async def get_series(
    id: BuyerId, params: Annotated[BuyerSeriesParams, Query()], repository: Buyers, context: ReadContext
) -> Page[Series]:
    await require_buyer(repository, id)
    meta = metadata(context[1])
    end = params.as_of or meta.period.to
    if not meta.period.from_date <= end <= meta.period.to:
        raise ApiError(422, "invalid_query", "Дата перегляду виходить за межі опублікованих даних")
    query = BuyerTabQuery(
        buyer_id=id,
        currency=params.currency,
        limit=params.limit,
        cursor=params.cursor,
        date_from=max(meta.period.from_date, end - timedelta(days=params.view_days - 1)),
        date_to=end,
        cpv=params.cpv,
    )
    page = await repository.series(query)
    return Page(
        items=[series_summary(row, context[1]) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=meta,
    )


@router.get("/buyers/{id}/monitorings", response_model=Page[Monitoring])
async def get_monitorings(
    id: BuyerId, params: Annotated[NestedParams, Query()], repository: Buyers, details: Details, context: ReadContext
) -> Page[Monitoring]:
    await require_buyer(repository, id)
    # Ідентифікатор замовника входить у контекст курсора, не в SQL-ідентифікатор.
    query = NestedQuery(tender_id=f"buyer:{id}", scope="buyer_history", limit=params.limit, cursor=params.cursor)
    page = await details.monitorings(query, id)
    return Page(
        items=[
            monitoring_summaries([row], "buyer_history", date.fromisoformat(str(row["focal_date"])))[0]
            for row in page.items
        ],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=metadata(context[1]),
    )
