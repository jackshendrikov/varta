from typing import Annotated

from fastapi import APIRouter, Query

from varta.api.dependencies import ReadContext
from varta.api.presenters import mapping, metadata
from varta.models.api.common import DataResponse
from varta.models.api.data import DatasetMeta, ModelMeta
from varta.models.api.queries import DatasetQuery

router = APIRouter(tags=["Metadata"])


@router.get("/meta/dataset", response_model=DataResponse[DatasetMeta])
async def get_dataset(_params: Annotated[DatasetQuery, Query()], context: ReadContext) -> DataResponse[DatasetMeta]:
    meta = metadata(context[1])
    manifest = context[1].manifest
    data = DatasetMeta.model_validate(
        {
            **meta.model_dump(),
            "scope_description": (
                "Каталог завершених процедур і прийнята оцінена сукупність; це не всі закупівлі чи платежі"
            ),
            "completed_only": manifest["completed_only"],
            "sources": sorted(mapping(manifest["source_sha256"])),
        }
    )
    return DataResponse(data=data, meta=meta)


@router.get("/meta/model", response_model=DataResponse[ModelMeta])
async def get_model(_params: Annotated[DatasetQuery, Query()], context: ReadContext) -> DataResponse[ModelMeta]:
    meta = metadata(context[1])
    manifest = context[1].manifest
    data = ModelMeta.model_validate(
        {
            "model_id": meta.model_id,
            "artifact_sha256": meta.model_artifact_sha256,
            "feature_names": manifest["feature_names"],
            "training_period": {"from": manifest["training_start"], "to": manifest["training_end"]},
            "limitations": [
                "Бал визначає пріоритет перевірки, а не ймовірність порушення",
                "Модель не встановлює юридичних фактів і не оцінює переплату",
                "Оцінка є лише для процедур опублікованого набору; без значення ознаки модель підставляє типове",
            ],
        }
    )
    return DataResponse(data=data, meta=meta)
