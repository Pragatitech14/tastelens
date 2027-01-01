"""Request and response bodies. Limits here bound both abuse and LLM cost."""

from typing import Annotated

from pydantic import Field

from tastelens.domain import (
    Evidence,
    FrozenModel,
    Game,
    Mode,
    Review,
    Sentiment,
    TasteProfile,
    TasteSignal,
)

GameId = Annotated[str, Field(min_length=1, max_length=20)]
Tag = Annotated[str, Field(min_length=1, max_length=60)]


class ReviewInput(FrozenModel):
    """A review typed by a visitor."""

    game_id: GameId
    text: Annotated[str, Field(max_length=1_000)] = ""
    recommended: bool = True


class ReviewsInput(FrozenModel):
    """A visitor's review history."""

    reviews: Annotated[tuple[ReviewInput, ...], Field(min_length=1, max_length=30)]

    def to_domain(self) -> tuple[Review, ...]:
        """Convert to domain reviews."""
        return tuple(Review(**review.model_dump()) for review in self.reviews)


class SignalInput(FrozenModel):
    """A taste signal, possibly edited by the visitor."""

    label: Annotated[str, Field(min_length=1, max_length=80)]
    sentiment: Sentiment
    tags: Annotated[tuple[Tag, ...], Field(max_length=4)] = ()
    evidence: Evidence | None = None


class ProfileInput(FrozenModel):
    """A taste profile, possibly edited by the visitor."""

    summary: Annotated[str, Field(max_length=600)] = ""
    signals: Annotated[tuple[SignalInput, ...], Field(max_length=20)] = ()

    def to_domain(self) -> TasteProfile:
        """Convert to a domain profile."""
        return TasteProfile(
            summary=self.summary,
            signals=tuple(TasteSignal(**signal.model_dump()) for signal in self.signals),
        )


class RecommendInput(ReviewsInput):
    """Everything needed to recommend games. The server keeps no session."""

    profile: ProfileInput
    limit: Annotated[int, Field(ge=1, le=20)] = 10
    mode: Mode = Mode.BALANCED


class FeedbackInput(FrozenModel):
    """A visitor's rating of one recommendation."""

    game_id: GameId
    helpful: bool
    used_llm: bool


class ProfileResponse(FrozenModel):
    """A taste profile and how it was made."""

    profile: TasteProfile
    used_llm: bool


class RecommendationResponse(FrozenModel):
    """One recommendation."""

    game: Game
    reason: str
    evidence: Evidence | None


class RecommendationsResponse(FrozenModel):
    """Ranked recommendations and how they were made."""

    recommendations: tuple[RecommendationResponse, ...]
    used_llm: bool


class HealthResponse(FrozenModel):
    """Service status."""

    status: str
    games: int
