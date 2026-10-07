from typing import Annotated

from fastapi import Depends, Request
from psycopg import sql

from varta.api.dependencies import SignedCursors, get_pool, require_session
from varta.api.presenters import explanation_data, mapping, metadata, tender_detail
from varta.core.exceptions import ApiError
from varta.models.api.data import ExplanationData
from varta.models.api.workspace import EvidenceSnapshot, FrozenArtifact
from varta.repository._read import ReadConnection, fetch_records
from varta.repository.detail_repo import PostgresDetailRepository
from varta.repository.models import DatasetSnapshot, Record
from varta.repository.review_repo import PostgresWorkspaceRepository, WorkspaceRepository
from varta.repository.tender_repo import PostgresTenderRepository
from varta.repository.workspace_models import CaseData
from varta.services.auth.models import AuthUser

type CurrentUser = Annotated[AuthUser, Depends(require_session)]


def get_workspace_repository(request: Request, codec: SignedCursors) -> WorkspaceRepository:
    """Передає приватне сховище через той самий керований пул."""
    if len(request.query_params) != len(request.query_params.multi_items()):
        raise ApiError(422, "invalid_query", "Параметри запиту не можуть повторюватися")
    return PostgresWorkspaceRepository(get_pool(request), codec)


type Workspace = Annotated[WorkspaceRepository, Depends(get_workspace_repository)]


class CaseSnapshot:
    """Фіксує дозволені докази під блокуванням перемикання активної публікації."""

    def __init__(self, codec: SignedCursors) -> None:
        self._codec = codec

    async def __call__(self, connection: ReadConnection, data: CaseData) -> Record:
        publications = await fetch_records(
            connection,
            sql.SQL(
                "SELECT p.dataset_id,p.manifest,p.model_artifact,p.category_vocabulary "
                "FROM active_dataset a JOIN dataset_publication p USING(dataset_id) FOR SHARE OF a"
            ),
            [],
        )
        if not publications:
            raise ApiError(503, "dataset_unavailable", "Набір даних ще не опубліковано")
        publication = publications[0]
        if publication["dataset_id"] != data.dataset_id:
            raise ApiError(409, "dataset_changed", "Набір даних оновлено; відкрийте актуальну процедуру")
        snapshot = DatasetSnapshot(
            str(publication["dataset_id"]),
            mapping(publication["manifest"]),
            mapping(publication["model_artifact"]),
            mapping(publication["category_vocabulary"]),
        )
        tender = await PostgresTenderRepository(connection, snapshot, self._codec).get(data.tender_id)
        if tender is None:
            raise ApiError(404, "resource_not_found", "Процедуру не знайдено в опублікованому наборі")
        features = await PostgresDetailRepository(connection, snapshot, self._codec).features(data.tender_id)
        raw = mapping(features.get("features", {}))
        meta = metadata(snapshot)
        detail = tender_detail(tender, raw, meta, snapshot)
        names = snapshot.manifest["feature_names"]
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ApiError(503, "dataset_unavailable", "Метадані моделі недоступні")
        try:
            explanation = explanation_data(tender, raw, meta, names)
        except ApiError as error:
            if error.code != "explanation_unavailable":
                raise
            explanation = ExplanationData(explanation=None, unavailable_reason=error.code)
        return EvidenceSnapshot(
            tender_code=detail.code,
            score=detail.score,
            model_id=meta.model_id,
            model_artifact_sha256=meta.model_artifact_sha256,
            artifact=FrozenArtifact(tender=detail, explanation=explanation),
        ).model_dump(mode="json")


def get_case_snapshot(codec: SignedCursors) -> CaseSnapshot:
    """Передає відтворюване читання доказів без окремого пулу чи нового скорингу."""
    return CaseSnapshot(codec)


type Snapshot = Annotated[CaseSnapshot, Depends(get_case_snapshot)]
