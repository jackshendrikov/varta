from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from varta.api.dependencies import ReadContext, get_detail_repository, get_stats_repository
from varta.api.presenters import coverage, metadata, money
from varta.core.exceptions import ApiError
from varta.models.api.common import DataResponse
from varta.models.api.data import Exclusion, MonthlyPoint, RegionStats, StatsData, StatsGroup, StatsOverview
from varta.models.api.queries import StatsFilters, StatsParams
from varta.repository.models import Record, StatsQuery
from varta.repository.protocols import DetailRepository, StatsRepository

router = APIRouter(tags=["Statistics"])
type Stats = Annotated[StatsRepository, Depends(get_stats_repository)]
type Details = Annotated[DetailRepository, Depends(get_detail_repository)]


def select_totals(rows: list[Record], query: StatsQuery) -> tuple[list[Record], list[Exclusion]]:
    excluded = [row for row in rows if query.comparable and not row["comparable"]]
    return [row for row in rows if row not in excluded], [
        Exclusion(reason=f"{row['disclosure']}: виключено з порівнянної сукупності", count=int(str(row["n_catalog"])))
        for row in excluded
    ]


@router.get("/stats/overview", response_model=DataResponse[StatsOverview])
async def overview(
    params: Annotated[StatsFilters, Query()], details: Details, context: ReadContext
) -> DataResponse[StatsOverview]:
    query = params.query("overview")
    if query.comparable and query.disclosure == "deferred":
        raise ApiError(422, "invalid_query", "Відкладене розкриття не входить до порівнянної сукупності")
    rows, exclusions = select_totals(await details.stats_totals(query), query)
    counts = {
        name: sum(int(str(row[name])) for row in rows) for name in ("n_catalog", "n_scored", "n_top_1pct", "n_amount")
    }
    known = [row for row in rows if row["total_value"] is not None]
    amount = sum((Decimal(str(row["total_value"])) for row in known), Decimal(0))
    amounts = [money(amount, params.currency)] if known else []
    return DataResponse(
        data=StatsOverview(
            n_catalog=counts["n_catalog"],
            n_scored=counts["n_scored"],
            n_top_1pct=counts["n_top_1pct"],
            amounts=[value for value in amounts if value is not None],
            money_coverage=coverage(counts["n_amount"], counts["n_catalog"]),
            exclusions=exclusions,
        ),
        meta=metadata(context[1]),
    )


@router.get("/stats/regions", response_model=DataResponse[list[RegionStats]])
async def regions(
    params: Annotated[StatsFilters, Query()], repository: Stats, context: ReadContext
) -> DataResponse[list[RegionStats]]:
    """Підсумовує процедури за регіоном замовника в поточному знімку та обраній валюті."""
    query = params.query("overview")
    if query.comparable and query.disclosure == "deferred":
        raise ApiError(422, "invalid_query", "Відкладене розкриття не входить до порівнянної сукупності")
    rows = await repository.regions(query)
    return DataResponse(
        data=[
            RegionStats(
                region=str(row["region"]) if row["region"] is not None else None,
                n_catalog=int(str(row["n_catalog"])),
                n_scored=int(str(row["n_scored"])),
                n_top_1pct=int(str(row["n_top_1pct"])),
                amounts=[value] if (value := money(row["total_value"], params.currency)) is not None else [],
                money_coverage=coverage(int(str(row["n_amount"])), int(str(row["n_catalog"]))),
                exclusions=[],
            )
            for row in rows
        ],
        meta=metadata(context[1]),
    )


async def stats_data(
    dimension: Literal["monthly", "disclosure", "cpv"],
    params: StatsParams,
    repository: StatsRepository,
    details: DetailRepository,
    context: ReadContext,
) -> DataResponse[StatsData]:
    """Показує кожну disclosure-партицію окремо без з'єднання цензурованих проміжків."""
    query = params.query(dimension)
    if query.comparable and query.disclosure == "deferred":
        raise ApiError(422, "invalid_query", "Відкладене розкриття не входить до порівнянної сукупності")
    totals, exclusions = select_totals(await details.stats_totals(query), query)
    denominator = sum(int(str(row["n_catalog"])) for row in totals)
    page = await repository.list(query)
    points, groups = [], []
    for row in page.items:
        n = int(str(row["n_catalog"]))
        money_coverage = coverage(int(str(row["n_amount"])), n)
        if dimension == "monthly":
            censored = row["disclosure"] == "deferred"
            points.append(
                MonthlyPoint(
                    month=str(row["key"]),
                    count=None if censored else n,
                    amount=None if censored else money(row["total_value"], row["currency"]),
                    disclosure=str(row["disclosure"]),
                    state="censored" if censored else "observed",
                    reason="Відкладене розкриття; спостережені дані не відображають повну сукупність"
                    if censored
                    else (
                        "Добровільне розкриття; самовідібрана сукупність" if row["disclosure"] == "voluntary" else None
                    ),
                    coverage=money_coverage,
                )
            )
        else:
            groups.append(
                StatsGroup(
                    key=str(row["key"]),
                    label=str(row["key"]),
                    disclosure=str(row["disclosure"]),
                    numerator=n,
                    denominator=denominator,
                    count=n,
                    amount=money(row["total_value"], row["currency"]),
                    coverage=money_coverage,
                )
            )
    return DataResponse(
        data=StatsData(
            points=points, groups=groups, exclusions=exclusions, next_cursor=page.next_cursor, has_more=page.has_more
        ),
        meta=metadata(context[1]),
    )


@router.get(
    "/stats/monthly",
    response_model=DataResponse[StatsData],
    description="Місячні зрізи за regime_date, валютою та disclosure. "
    "Порівнянний режим виключає voluntary/deferred. Довільний period, segment, population чи CPV не підтримуються. "
    "Кожна сторінка обмежена limit; пропущені місяці не є нулями.",
)
async def monthly(
    params: Annotated[StatsParams, Query()], repository: Stats, details: Details, context: ReadContext
) -> DataResponse[StatsData]:
    return await stats_data("monthly", params, repository, details, context)


@router.get("/stats/disclosure", response_model=DataResponse[StatsData])
async def disclosure(
    params: Annotated[StatsParams, Query()], repository: Stats, details: Details, context: ReadContext
) -> DataResponse[StatsData]:
    return await stats_data("disclosure", params, repository, details, context)


@router.get(
    "/stats/cpv",
    response_model=DataResponse[StatsData],
    description="Опубліковані CPV2-дивізіони. Знаменник: усі процедури відібраної валюти/disclosure, "
    "незалежно від сторінки. Довільні період, segment, population чи CPV не підтримуються.",
)
async def cpv(
    params: Annotated[StatsParams, Query()], repository: Stats, details: Details, context: ReadContext
) -> DataResponse[StatsData]:
    return await stats_data("cpv", params, repository, details, context)
