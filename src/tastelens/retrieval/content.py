"""Content-based retrieval over game tags."""

from collections.abc import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tastelens.data.store import Catalogue
from tastelens.domain import TasteQuery
from tastelens.retrieval.base import Scores


def _identity(tags: list[str]) -> list[str]:
    return tags


class ContentRetriever:
    """Matches games whose TF-IDF weighted tags resemble what the user likes."""

    def __init__(
        self, catalogue: Catalogue, *, tag_weight: float = 0.5, dislike_weight: float = 0.25
    ) -> None:
        self._catalogue = catalogue
        self._tag_weight = tag_weight
        self._dislike_weight = dislike_weight
        self._vectorizer = TfidfVectorizer(analyzer=_identity)
        self._matrix = self._vectorizer.fit_transform(
            [[tag.casefold() for tag in game.tags] for game in catalogue.games]
        ).tocsr()

    def score(self, query: TasteQuery) -> Scores:
        """Return similarity to liked content minus a fraction of similarity to disliked."""
        liked = self._vector(query.liked_ids, query.liked_tags)
        disliked = self._vector(query.disliked_ids, query.disliked_tags)
        return np.asarray(self._matrix @ (liked - self._dislike_weight * disliked))

    def _vector(self, game_ids: Iterable[str], tags: Iterable[str]) -> Scores:
        vector: Scores = np.zeros(self._matrix.shape[1], dtype=np.float64)
        rows = self._catalogue.rows(game_ids)
        if rows:
            vector += np.asarray(self._matrix[rows].mean(axis=0)).ravel()
        folded = [tag.casefold() for tag in tags]
        if folded:
            vector += self._tag_weight * self._vectorizer.transform([folded]).toarray().ravel()
        return vector
