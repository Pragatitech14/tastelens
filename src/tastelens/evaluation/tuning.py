"""Choose retrieval parameters on the dev split."""

import itertools
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from tastelens.data.store import Catalogue
from tastelens.domain import EvalUser, TasteQuery
from tastelens.evaluation.runner import evaluate
from tastelens.evaluation.systems import RetrieverSystem
from tastelens.retrieval.base import Retriever, Scores
from tastelens.retrieval.collaborative import CollaborativeRetriever
from tastelens.retrieval.content import ContentRetriever
from tastelens.retrieval.fusion import FusionRetriever, FusionWeights
from tastelens.retrieval.popularity import PopularityRetriever

_CONTENT_WEIGHTS = (0.0, 0.1, 0.5, 1.0)
_POPULARITY_WEIGHTS = (0.0, 0.5, 1.0)


class _Memoised:
    """Caches scores so that each retriever runs once per user across the whole grid."""

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever
        self._scores: dict[TasteQuery, Scores] = {}

    def score(self, query: TasteQuery) -> Scores:
        if query not in self._scores:
            self._scores[query] = self._retriever.score(query)
        return self._scores[query]


@dataclass(frozen=True, slots=True)
class Trial:
    """One parameter setting and its dev results."""

    weights: FusionWeights
    recall: float
    ndcg: float
    tail_recall: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""
        return asdict(self)


async def tune_fusion(
    catalogue: Catalogue,
    train_likes: Sequence[Sequence[str]],
    users: Sequence[EvalUser],
    popular_ids: frozenset[str],
) -> list[Trial]:
    """Try every weight combination and return trials sorted by dev NDCG."""
    collaborative = _Memoised(CollaborativeRetriever(catalogue, train_likes))
    content = _Memoised(ContentRetriever(catalogue))
    popularity = PopularityRetriever(catalogue, train_likes)
    trials = []
    for content_weight, popularity_weight in itertools.product(
        _CONTENT_WEIGHTS, _POPULARITY_WEIGHTS
    ):
        weights = FusionWeights(1.0, content_weight, popularity_weight)
        retriever = FusionRetriever(
            [
                (collaborative, weights.collaborative),
                (content, weights.content),
                (popularity, weights.popularity),
            ]
        )
        result = await evaluate("trial", RetrieverSystem(catalogue, retriever), users, popular_ids)
        tail = result.tail_recall
        trials.append(
            Trial(weights, result.recall.value, result.ndcg.value, tail.value if tail else 0.0)
        )
    return sorted(trials, key=lambda trial: -trial.ndcg)
