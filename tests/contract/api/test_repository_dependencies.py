from typing import Annotated

from fastapi import Depends
from httpx import ASGITransport, AsyncClient

from varta.api.app import create_app
from varta.api.dependencies import get_tender_repository
from varta.api.settings import ApiSettings
from varta.repository.protocols import TenderRepository


async def test_repository_when_no_session_then_denied_before_pool_or_secret_resolution():
    app = create_app(ApiSettings(_env_file=None, cursor_secret=None))

    @app.get("/repository-test")
    async def endpoint(repository: Annotated[TenderRepository, Depends(get_tender_repository)]):
        return {"items": await repository.get("missing")}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/repository-test")
    assert response.status_code == 401
    assert response.json()["code"] == "session_required"
