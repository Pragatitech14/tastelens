"""The production pipeline: profile, retrieve, then rank, with a fallback for each LLM step."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from tastelens.data.store import Catalogue
from tastelens.domain import Mode, Recommendation, Review, TasteProfile, TasteQuery
from tastelens.llm.base import LLMError
from tastelens.profiling.base import Profiler
from tastelens.ranking.base import Ranker, RankingContext
from tastelens.retrieval.base import Retriever, rank

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Stage[T]:
    """A preferred implementation and the free one to use if the preferred one fails."""

    fallback: T
    preferred: T | None = None


@dataclass(frozen=True, slots=True)
class Outcome[T]:
    """A result and whether an LLM produced it."""

    value: T
    used_llm: bool


class Recommender:
    """Coordinates the pipeline. An LLM failure lowers quality but never breaks a request."""

    def __init__(
        self,
        catalogue: Catalogue,
        retrievers: Mapping[Mode, Retriever],
        profiler: Stage[Profiler],
        ranker: Stage[Ranker],
        *,
        candidate_pool: int = 50,
    ) -> None:
        self._catalogue = catalogue
        self._retrievers = retrievers
        self._profiler = profiler
        self._ranker = ranker
        self._candidate_pool = candidate_pool

    async def profile(self, reviews: tuple[Review, ...]) -> Outcome[TasteProfile]:
        """Describe a user's taste."""
        if self._profiler.preferred and any(review.text for review in reviews):
            try:
                result = await self._profiler.preferred.build(reviews)
                if result.profile.signals:
                    return Outcome(result.profile, used_llm=True)
            except LLMError as error:
                logger.warning("LLM profiling failed, using keywords: %s", error)
        fallback = await self._profiler.fallback.build(reviews)
        return Outcome(fallback.profile, used_llm=False)

    async def recommend(
        self,
        reviews: tuple[Review, ...],
        profile: TasteProfile,
        limit: int,
        mode: Mode = Mode.BALANCED,
    ) -> Outcome[list[Recommendation]]:
        """Recommend games the user has not reviewed."""
        scores = self._retrievers[mode].score(TasteQuery.from_user(reviews, profile))
        seen = [review.game_id for review in reviews]
        ids = rank(scores, self._catalogue, seen, self._candidate_pool)
        candidates = [self._catalogue[game_id] for game_id in ids]
        context = RankingContext(profile=profile, reviews=reviews)
        if self._ranker.preferred:
            try:
                ranked = await self._ranker.preferred.rank(context, candidates, limit)
                return Outcome(ranked, used_llm=True)
            except LLMError as error:
                logger.warning("LLM ranking failed, using retrieval order: %s", error)
        return Outcome(await self._ranker.fallback.rank(context, candidates, limit), used_llm=False)
