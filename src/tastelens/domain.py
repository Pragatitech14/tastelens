"""Core domain types shared by every layer. This module has no I/O and no framework imports."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FrozenModel(BaseModel):
    """Immutable base model that rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Game(FrozenModel):
    """A game in the catalogue."""

    id: str
    title: str
    tags: tuple[str, ...]
    release_year: int | None = None
    developer: str | None = None


class Review(FrozenModel):
    """One user's opinion of one game."""

    game_id: str
    text: str
    recommended: bool


class Sentiment(StrEnum):
    """Direction of a taste signal."""

    LIKE = "like"
    DISLIKE = "dislike"


class Mode(StrEnum):
    """What a user wants from recommendations."""

    BALANCED = "balanced"
    DISCOVERY = "discovery"


class Evidence(FrozenModel):
    """A quote from a user's own review that supports a claim about them."""

    game_id: str
    quote: str


class TasteSignal(FrozenModel):
    """One thing a user likes or dislikes, expressed in words and catalogue tags."""

    label: str
    sentiment: Sentiment
    tags: tuple[str, ...] = ()
    evidence: Evidence | None = None


class TasteProfile(FrozenModel):
    """A readable, editable description of a user's taste."""

    summary: str
    signals: tuple[TasteSignal, ...] = ()

    def tags(self, sentiment: Sentiment, *, include_inferred: bool = True) -> tuple[str, ...]:
        """Return the distinct tags of signals with the given sentiment.

        Signals with evidence were inferred by an LLM. The others were added by the user or
        counted directly from game tags.
        """
        tags = (
            tag
            for signal in self.signals
            if signal.sentiment is sentiment and (include_inferred or signal.evidence is None)
            for tag in signal.tags
        )
        return tuple(dict.fromkeys(tags))


class TasteQuery(FrozenModel):
    """Everything a retriever may use to score the catalogue for one user."""

    liked_ids: tuple[str, ...] = ()
    disliked_ids: tuple[str, ...] = ()
    liked_tags: tuple[str, ...] = ()
    disliked_tags: tuple[str, ...] = ()

    @classmethod
    def from_user(
        cls,
        reviews: tuple[Review, ...],
        profile: TasteProfile | None = None,
        *,
        include_inferred: bool = False,
    ) -> "TasteQuery":
        """Build a query from review history and, optionally, a taste profile.

        Tags inferred by an LLM are left out by default because they lowered retrieval quality on
        the dev split. They still reach the ranker through the profile.
        """
        profile = profile or TasteProfile(summary="")
        return cls(
            liked_ids=tuple(r.game_id for r in reviews if r.recommended),
            disliked_ids=tuple(r.game_id for r in reviews if not r.recommended),
            liked_tags=profile.tags(Sentiment.LIKE, include_inferred=include_inferred),
            disliked_tags=profile.tags(Sentiment.DISLIKE, include_inferred=include_inferred),
        )


class Recommendation(FrozenModel):
    """A recommended game with a reason and, when available, supporting evidence."""

    game: Game
    reason: str
    evidence: Evidence | None = None


class EvalUser(FrozenModel):
    """A user whose liked games are partly hidden so that rankings can be scored."""

    user_id: str
    visible_reviews: tuple[Review, ...]
    held_out_ids: tuple[str, ...] = Field(min_length=1)
