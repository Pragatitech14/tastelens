"""Combine several retrievers into one ranking."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tastelens.data.store import Catalogue
from tastelens.domain import Mode, TasteQuery
from tastelens.retrieval.base import Retriever, Scores
from tastelens.retrieval.collaborative import CollaborativeRetriever
from tastelens.retrieval.content import ContentRetriever
from tastelens.retrieval.popularity import PopularityRetriever


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Relative trust in each signal."""

    collaborative: float
    content: float
    popularity: float


# Chosen on the dev split; see reports/tuning.json. Balanced is within 0.0002 NDCG of the best
# trial and finds more long-tail games. Discovery maximises long-tail recall.
MODE_WEIGHTS = {
    Mode.BALANCED: FusionWeights(collaborative=1.0, content=0.5, popularity=1.0),
    Mode.DISCOVERY: FusionWeights(collaborative=1.0, content=1.0, popularity=0.0),
}


class FusionRetriever:
    """Weighted reciprocal rank fusion, which needs no score calibration across retrievers."""

    def __init__(self, parts: Sequence[tuple[Retriever, float]], *, smoothing: int = 60) -> None:
        self._parts = tuple((retriever, weight) for retriever, weight in parts if weight > 0)
        self._smoothing = smoothing

    def score(self, query: TasteQuery) -> Scores:
        """Return the weighted sum of reciprocal ranks over all retrievers."""
        return sum(
            (weight * self._reciprocal_ranks(part.score(query)) for part, weight in self._parts),
            start=np.zeros(1),
        )

    def _reciprocal_ranks(self, scores: Scores) -> Scores:
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        return np.where(scores > 0, 1 / (self._smoothing + ranks), 0.0)


class HybridFactory:
    """Builds fusion retrievers that share one set of fitted parts."""

    def __init__(self, catalogue: Catalogue, train_likes: Sequence[Sequence[str]]) -> None:
        self._collaborative = CollaborativeRetriever(catalogue, train_likes)
        self._content = ContentRetriever(catalogue)
        self._popularity = PopularityRetriever(catalogue, train_likes)

    def build(self, weights: FusionWeights) -> FusionRetriever:
        """Create a retriever with the given weights."""
        return FusionRetriever(
            [
                (self._collaborative, weights.collaborative),
                (self._content, weights.content),
                (self._popularity, weights.popularity),
            ]
        )

    def build_modes(self) -> dict[Mode, FusionRetriever]:
        """Create one retriever for each user-facing mode."""
        return {mode: self.build(weights) for mode, weights in MODE_WEIGHTS.items()}
