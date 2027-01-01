"""A free, deterministic profiler used without an API key and as a fallback."""

import math
from collections import Counter

from tastelens.data.store import Catalogue
from tastelens.domain import Review, Sentiment, TasteProfile, TasteSignal
from tastelens.profiling.base import ProfileResult


class KeywordProfiler:
    """Describes taste by the tags that are unusually common among a user's games."""

    def __init__(self, catalogue: Catalogue, *, max_likes: int = 6, max_dislikes: int = 3) -> None:
        self._catalogue = catalogue
        self._limits = {Sentiment.LIKE: max_likes, Sentiment.DISLIKE: max_dislikes}
        self._tag_counts = Counter(tag for game in catalogue.games for tag in game.tags)

    async def build(self, reviews: tuple[Review, ...]) -> ProfileResult:
        """Return distinctive liked tags, and disliked tags that are not also liked."""
        liked = self._distinctive_tags(reviews, recommended=True)
        disliked = [t for t in self._distinctive_tags(reviews, recommended=False) if t not in liked]
        signals = tuple(
            TasteSignal(label=tag, sentiment=sentiment, tags=(tag,))
            for sentiment, tags in ((Sentiment.LIKE, liked), (Sentiment.DISLIKE, disliked))
            for tag in tags[: self._limits[sentiment]]
        )
        top = ", ".join(liked[:3]) or "no clear pattern yet"
        profile = TasteProfile(summary=f"Most distinctive interests: {top}.", signals=signals)
        return ProfileResult(profile, len(signals), len(signals))

    def _distinctive_tags(self, reviews: tuple[Review, ...], *, recommended: bool) -> list[str]:
        counts = Counter(
            tag
            for review in reviews
            if review.recommended is recommended and review.game_id in self._catalogue
            for tag in self._catalogue[review.game_id].tags
        )
        total = len(self._catalogue)
        weights = {t: n * math.log(total / self._tag_counts[t]) for t, n in counts.items()}
        return sorted(weights, key=lambda tag: (-weights[tag], tag))
