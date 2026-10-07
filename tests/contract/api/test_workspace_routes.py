from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from varta.api.app import create_app
from varta.api.dependencies import require_session
from varta.api.settings import ApiSettings
from varta.api.workspace import get_workspace_repository
from varta.repository.models import ReadPage
from varta.services.auth.models import AuthUser


class RecordingWorkspace:
    """Фіксує запит до приватної черги без звернення до сховища."""

    def __init__(self) -> None:
        self.queries = []

    async def list_cases(self, owner, query):
        self.queries.append((owner, query))
        return ReadPage([], None, "workspace")


def signed_in_app(repository):
    app = create_app(ApiSettings(_env_file=None))
    user = AuthUser(id=uuid4(), email="one@example.test", onboarding_completed=True, preferences_revision=0)
    app.dependency_overrides[require_session] = lambda: user
    app.dependency_overrides[get_workspace_repository] = lambda: repository
    return app, user


async def test_rubric_when_session_then_returns_review_vocabulary():
    app, _ = signed_in_app(RecordingWorkspace())

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/reviews/rubric")

    body = response.json()
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert body["version"] == "varta-expert-review-v1"
    assert body["categories"] == [
        {"code": "competition", "label": "Конкуренція"},
        {"code": "procedure_splitting", "label": "Можливе дроблення закупівель"},
        {"code": "supplier_concentration", "label": "Концентрація постачальників"},
        {"code": "other", "label": "Інше"},
    ]
    assert [(item["code"], item["label"]) for item in body["verdicts"]] == [
        ("risk_confirmed", "Ризик підтверджено"),
        ("risk_not_confirmed", "Ризик не підтверджено"),
        ("insufficient_info", "Недостатньо інформації"),
    ]
    assert all(item["rule"].strip() for item in body["verdicts"])
    assert "5000" in body["reason_rule"] and "20" in body["evidence_rule"]
    assert body["category_note"].strip()


async def test_rubric_when_anonymous_then_session_required():
    app = create_app(ApiSettings(_env_file=None))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/reviews/rubric")

    assert response.status_code == 401
    assert response.json()["code"] == "session_required"


async def test_cases_when_tender_and_dataset_given_then_lookup_reaches_repository_for_session_owner():
    repository = RecordingWorkspace()
    app, user = signed_in_app(repository)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(
            "/api/v1/cases", params={"tender_id": "synthetic-tender", "dataset_id": "synthetic-dataset", "limit": 1}
        )

    assert response.status_code == 200
    assert response.json() == {"items": [], "next_cursor": None, "has_more": False}
    [(owner, query)] = repository.queries
    assert owner == user.id
    assert (query.tender_id, query.dataset_id, query.limit) == ("synthetic-tender", "synthetic-dataset", 1)


@pytest.mark.parametrize("lookup", [{"tender_id": "synthetic-tender"}, {"dataset_id": "synthetic-dataset"}])
async def test_cases_when_only_one_lookup_key_then_validation_error(lookup):
    repository = RecordingWorkspace()
    app, _ = signed_in_app(repository)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/cases", params=lookup)

    details = response.json()["details"]
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert details and all(detail["reason"] == "value_error" for detail in details)
    assert repository.queries == []
