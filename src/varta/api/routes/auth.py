from datetime import UTC, datetime
from typing import Annotated, cast

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response

from varta.api.dependencies import (
    csrf_binding,
    get_auth_repository,
    get_auth_security,
    get_auth_settings,
    require_csrf,
    require_session,
)
from varta.core.config import AuthSettings
from varta.core.exceptions import ApiError
from varta.models.api.auth import (
    ChallengeResponse,
    CsrfResponse,
    EmailStart,
    EmailVerify,
    PreferenceUpdate,
    UserIdentity,
    UserProfile,
    VerifyResponse,
)
from varta.models.api.common import ErrorResponse
from varta.repository.auth_repo import PostgresAuthRepository
from varta.services.auth.models import AuthUser, OtpMailer
from varta.services.auth.service import AuthDelivery

router = APIRouter(
    prefix="/api/v1",
    tags=["Auth"],
    responses={status: {"model": ErrorResponse} for status in (401, 403, 409, 422, 429, 503)},
)
type AuthRepository = Annotated[PostgresAuthRepository, Depends(get_auth_repository)]
type CurrentUser = Annotated[AuthUser, Depends(require_session)]
type AuthConfiguration = Annotated[AuthSettings, Depends(get_auth_settings)]


def _cookie(response: Response, request: Request, name: str, value: str, ttl: int) -> None:
    response.set_cookie(
        name,
        value,
        max_age=ttl,
        httponly=True,
        secure=request.app.state.api_environment == "production",
        samesite="lax",
        path="/",
    )


def _rate_error(retry: int) -> None:
    if retry:
        raise HTTPException(429, "Забагато запитів", headers={"Retry-After": str(retry)})


def _ip(request: Request) -> str:
    # Forwarded-заголовкам довіряє лише окремо налаштований ASGI reverse proxy.
    return request.client.host if request.client else "unknown"


def _profile(user: AuthUser) -> UserProfile:
    return UserProfile(
        id=user.id,
        email=user.email,
        onboarding_completed=user.onboarding_completed,
        preferences_revision=user.preferences_revision,
    )


@router.get("/auth/csrf", response_model=CsrfResponse)
async def csrf(request: Request, response: Response, settings: AuthConfiguration) -> CsrfResponse:
    """Видає захист браузера до входу та оновлює його після ротації сесії."""
    security = get_auth_security(request)
    if not request.cookies.get("varta_session") and not request.cookies.get("varta_browser"):
        browser = security.token()
        _cookie(response, request, "varta_browser", browser, settings.csrf_ttl_s)
        binding = f"browser:{browser}"
    else:
        binding = csrf_binding(request)
        if not request.cookies.get("varta_session"):
            _cookie(response, request, "varta_browser", request.cookies["varta_browser"], settings.csrf_ttl_s)
    now = datetime.now(UTC)
    return CsrfResponse(
        csrf_token=security.csrf(binding, now, settings.csrf_ttl_s),
        expires_at=datetime.fromtimestamp(int(now.timestamp()) + settings.csrf_ttl_s, UTC),
    )


@router.post(
    "/auth/email/start", status_code=202, response_model=ChallengeResponse, dependencies=[Depends(require_csrf)]
)
async def email_start(
    body: EmailStart, request: Request, tasks: BackgroundTasks, repository: AuthRepository, settings: AuthConfiguration
) -> ChallengeResponse:
    """Реєструє запит коду з однаковою відповіддю для всіх валідних адрес."""
    code = get_auth_security(request).code()
    challenge, deliver, retry = await repository.start(body.email, _ip(request), csrf_binding(request), code)
    _rate_error(retry)
    if deliver:
        mailer = cast("OtpMailer", request.app.state.otp_mailer)
        tasks.add_task(AuthDelivery(repository, mailer).deliver, challenge.id, body.email, code, settings.otp_ttl_s)
    return ChallengeResponse(
        challenge_id=challenge.id, expires_at=challenge.expires_at, retry_after_seconds=challenge.retry_after_seconds
    )


@router.post("/auth/email/verify", response_model=VerifyResponse, dependencies=[Depends(require_csrf)])
async def email_verify(
    body: EmailVerify, request: Request, response: Response, repository: AuthRepository, settings: AuthConfiguration
) -> VerifyResponse:
    """Замінює успішно перевірений код новою непрозорою серверною сесією."""
    token = get_auth_security(request).token()
    user, retry = await repository.verify(
        body.challenge_id, body.code, csrf_binding(request), _ip(request), token, request.cookies.get("varta_session")
    )
    _rate_error(retry)
    if user is None:
        raise ApiError(401, "code_invalid", "Код недійсний або вже використаний; запитайте новий")
    _cookie(response, request, "varta_session", token, settings.session_ttl_s)
    response.delete_cookie(
        "varta_browser", secure=request.app.state.api_environment == "production", httponly=True, samesite="lax"
    )
    return VerifyResponse(user=UserIdentity(id=user.id), onboarding_completed=user.onboarding_completed)


@router.post("/auth/logout", status_code=204, dependencies=[Depends(require_session)])
async def logout(request: Request, repository: AuthRepository) -> Response:
    """Відкликає поточну сесію та очищає її браузерну cookie."""
    await repository.logout(request.cookies["varta_session"])
    response = Response(status_code=204)
    response.delete_cookie(
        "varta_session", secure=request.app.state.api_environment == "production", httponly=True, samesite="lax"
    )
    return response


@router.get("/me", response_model=UserProfile)
async def me(user: CurrentUser) -> UserProfile:
    return _profile(user)


@router.patch("/me/preferences", response_model=UserProfile)
async def preferences(body: PreferenceUpdate, user: CurrentUser, repository: AuthRepository) -> UserProfile:
    """Змінює налаштування лише власника перевіреної сесії."""
    return _profile(await repository.preferences(user, body.onboarding_completed, body.expected_revision))
