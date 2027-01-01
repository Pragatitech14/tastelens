"""The ranker interface."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from tastelens.domain import Game, Recommendation, Review, TasteProfile


@dataclass(frozen=True, slots=True)
class RankingContext:
    """What a ranker knows about the user."""

    profile: TasteProfile
    reviews: tuple[Review, ...]


class Ranker(Protocol):
    """Anything that can pick and explain the best candidates."""

    async def rank(
        self, context: RankingContext, candidates: Sequence[Game], limit: int
    ) -> list[Recommendation]:
        """Return up to `limit` recommendations, best first, chosen only from `candidates`."""
        ...
