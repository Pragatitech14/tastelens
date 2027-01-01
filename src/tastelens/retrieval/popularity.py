"""Non-personalised baseline: recommend what most people like."""

from collections import Counter
from collections.abc import Iterable

import numpy as np

from tastelens.data.store import Catalogue
from tastelens.domain import TasteQuery
from tastelens.retrieval.base import Scores


def count_fans(train_likes: Iterable[Iterable[str]]) -> Counter[str]:
    """Count how many training users liked each game."""
    return Counter(game_id for likes in train_likes for game_id in likes)


class PopularityRetriever:
    """Scores games by how many training users liked them."""

    def __init__(self, catalogue: Catalogue, train_likes: Iterable[Iterable[str]]) -> None:
        self._counts: Scores = np.zeros(len(catalogue), dtype=np.float64)
        for likes in train_likes:
            self._counts[catalogue.rows(likes)] += 1

    def score(self, query: TasteQuery) -> Scores:  # noqa: ARG002 - not personalised
        """Return the same like counts for everyone."""
        return self._counts
