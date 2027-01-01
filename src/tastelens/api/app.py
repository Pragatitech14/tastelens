"""FastAPI application factory."""

from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.staticfiles import StaticFiles

from tastelens.api.rate_limit import RateLimiter
from tastelens.api.schemas import (
    FeedbackInput,
    HealthResponse,
    ProfileResponse,
    RecommendationResponse,
    RecommendationsResponse,
    RecommendInput,
    ReviewsInput,
)
from tastelens.bootstrap import Application, build_application
from tastelens.config import Settings, get_settings
from tastelens.data.store import normalise_title
from tastelens.domain import Game
from tastelens.feedback import FeedbackStore

_MAX_SEARCH_RESULTS = 8


def create_app(settings: Settings | None = None, application: Application | None = None) -> FastAPI:
    """Create the server. Tests can pass a ready-made application."""
    settings = settings or get_settings()
    application = application or build_application(settings)
    app = FastAPI(title="TasteLens", version="0.1.0")
    app.include_router(
        _build_router(
            application,
            FeedbackStore(settings.state_dir / "feedback.sqlite3"),
            RateLimiter(settings.requests_per_minute),
        ),
        prefix="/api",
    )
    if settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app


def _build_router(
    application: Application, feedback: FeedbackStore, limiter: RateLimiter
) -> APIRouter:
    router = APIRouter()
    catalogue, recommender = application.catalogue, application.recommender
    search_index = [(normalise_title(game.title), game) for game in catalogue.games]

    def limit_rate(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests. Try again in a minute."
            )

    def require_known(game_id: str) -> None:
        if game_id not in catalogue:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown game: {game_id}")

    @router.get("/health")
    def health() -> HealthResponse:
        """Report that the service is ready."""
        return HealthResponse(status="ok", games=len(catalogue))

    @router.get("/games")
    def search_games(q: Annotated[str, Query(min_length=2, max_length=80)]) -> list[Game]:
        """Find games by title, with prefix matches and shorter titles first."""
        needle = normalise_title(q)
        if not needle:
            return []
        matches = [
            (not title.startswith(needle), len(title), game)
            for title, game in search_index
            if needle in title
        ]
        matches.sort(key=lambda match: match[:2])
        return [game for _, _, game in matches[:_MAX_SEARCH_RESULTS]]

    @router.post("/profile", dependencies=[Depends(limit_rate)])
    async def create_profile(body: ReviewsInput) -> ProfileResponse:
        """Turn reviews into an editable taste profile."""
        for review in body.reviews:
            require_known(review.game_id)
        outcome = await recommender.profile(body.to_domain())
        return ProfileResponse(profile=outcome.value, used_llm=outcome.used_llm)

    @router.post("/recommendations", dependencies=[Depends(limit_rate)])
    async def create_recommendations(body: RecommendInput) -> RecommendationsResponse:
        """Recommend games for a profile, which the visitor may have edited."""
        for review in body.reviews:
            require_known(review.game_id)
        outcome = await recommender.recommend(
            body.to_domain(), body.profile.to_domain(), body.limit, body.mode
        )
        return RecommendationsResponse(
            recommendations=tuple(
                RecommendationResponse(game=r.game, reason=r.reason, evidence=r.evidence)
                for r in outcome.value
            ),
            used_llm=outcome.used_llm,
        )

    @router.post(
        "/feedback", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(limit_rate)]
    )
    def add_feedback(body: FeedbackInput) -> None:
        """Store an anonymous rating."""
        require_known(body.game_id)
        feedback.add(body.game_id, helpful=body.helpful, used_llm=body.used_llm)

    return router
