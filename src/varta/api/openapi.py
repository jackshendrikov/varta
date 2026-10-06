from typing import Any

from fastapi import FastAPI
from pydantic.json_schema import models_json_schema

from varta.models.api.buyers import BuyerSummary
from varta.models.api.common import DataResponse, ErrorResponse, Meta, Money, Page


def build_openapi(app: FastAPI) -> dict[str, Any]:
    """Додає спільні DTO та зберігає явні null у прикладах відповіді."""
    schema = app.openapi()
    _, shared = models_json_schema(
        [(model, "serialization") for model in (Money, Meta, Page, DataResponse, ErrorResponse, BuyerSummary)],
        ref_template="#/components/schemas/{model}",
    )
    schema.setdefault("components", {}).setdefault("schemas", {}).update(shared["$defs"])
    return schema
