"""Keeps retrieval order and explains each pick from shared tags. Uses no LLM."""

from collections.abc import Sequence

from tastelens.data.store import Catalogue
from tastelens.domain import Game, Recommendation
from tastelens.ranking.base import RankingContext


class TemplateRanker:
    """Free ranker used without an API key, as a fallback, and to fill short LLM answers."""

    def __init__(self, catalogue: Catalogue) -> None:
        self._catalogue = catalogue

    async def rank(
        self, context: RankingContext, candidates: Sequence[Game], limit: int
    ) -> list[Recommendation]:
        """Return the first `limit` candidates with a tag-based reason."""
        return [self.explain(context, game) for game in candidates[:limit]]

    def explain(self, context: RankingContext, game: Game) -> Recommendation:
        """Describe the overlap with the liked game that shares the largest part of its tags."""
        liked = [
            self._catalogue[r.game_id]
            for r in context.reviews
            if r.recommended and r.game_id in self._catalogue
        ]
        overlaps = [(other, [t for t in game.tags if t in other.tags]) for other in liked]
        closest, shared = max(
            overlaps, key=lambda pair: len(pair[1]) / len(pair[0].tags), default=(None, [])
        )
        if closest is None or not shared:
            return Recommendation(game=game, reason="Popular with players overall.")
        return Recommendation(
            game=game,
            reason=f"Shares {', '.join(shared[:3])} with {closest.title}, which you liked.",
        )
