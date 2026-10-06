from typing import Annotated

from fastapi import APIRouter, Depends, Query

from varta.api.dependencies import ReadContext, get_detail_repository
from varta.api.presenters import coverage, metadata
from varta.domain.features import FEATURES, FeatureDtype
from varta.models.api.common import DataResponse
from varta.models.api.data import FilterDimension, FiltersData, FilterValue
from varta.models.api.queries import DatasetQuery, StatsParams, TenderParams
from varta.repository.models import PUBLISHED_INDICATORS
from varta.repository.protocols import DetailRepository

router = APIRouter(tags=["Filters"])


@router.get("/filters", response_model=DataResponse[FiltersData])
async def get_filters(
    _params: Annotated[DatasetQuery, Query()],
    context: ReadContext,
    repository: Annotated[DetailRepository, Depends(get_detail_repository)],
) -> DataResponse[FiltersData]:
    """Віддає опубліковані довідники та явну область підтримуваних HTTP-фільтрів."""
    dimensions = await repository.dimensions()
    items = [
        FilterDimension(
            id="cpv" if key == "cpv5" else key,
            label="CPV" if key == "cpv5" else "Регіон",
            values=[
                FilterValue(
                    value=str(row["value"]),
                    label=str(row["name_uk"] or row["value"]),
                    coverage=coverage(int(bool(row["known"])), 1, unit="dictionary_entries"),
                )
                for row in rows
            ],
        )
        for key, rows in dimensions.items()
    ]
    items.append(
        FilterDimension(
            id="indicator",
            label="Індикатор",
            values=[
                FilterValue(
                    value=name, label=FEATURES[name].description, coverage=coverage(1, 1, unit="dictionary_entries")
                )
                for name in sorted(PUBLISHED_INDICATORS)
            ],
        )
    )
    items.append(
        FilterDimension(
            id="binary_indicator",
            label="Індикатор із правилом 0/1",
            values=[
                FilterValue(
                    value=name, label=FEATURES[name].description, coverage=coverage(1, 1, unit="dictionary_entries")
                )
                for name in sorted(PUBLISHED_INDICATORS)
                if FEATURES[name].dtype is FeatureDtype.BINARY
            ],
        )
    )
    return DataResponse(
        data=FiltersData(
            dimensions=items,
            supported_filters={"tenders": list(TenderParams.model_fields), "stats": list(StatsParams.model_fields)},
            supported_sorts={"scored": ["score_desc"], "catalog": ["date_desc"]},
        ),
        meta=metadata(context[1]),
    )
