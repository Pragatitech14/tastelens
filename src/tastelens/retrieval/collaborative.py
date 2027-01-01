"""Item-to-item collaborative filtering."""

from collections.abc import Iterable

import numpy as np
from scipy import sparse

from tastelens.data.store import Catalogue
from tastelens.domain import TasteQuery
from tastelens.retrieval.base import Scores


class CollaborativeRetriever:
    """Finds games liked by the same training users, using shrunken cosine similarity."""

    def __init__(
        self, catalogue: Catalogue, train_likes: Iterable[Iterable[str]], *, shrinkage: float = 10.0
    ) -> None:
        self._catalogue = catalogue
        user_rows = [catalogue.rows(likes) for likes in train_likes]
        columns = np.fromiter((c for row in user_rows for c in row), dtype=np.int64)
        users = np.repeat(np.arange(len(user_rows)), [len(row) for row in user_rows])
        likes_matrix = sparse.csr_matrix(
            (np.ones(len(columns)), (users, columns)), shape=(len(user_rows), len(catalogue))
        )
        counts = np.asarray(likes_matrix.sum(axis=0)).ravel()
        shared = (likes_matrix.T @ likes_matrix).tocoo()
        off_diagonal = shared.row != shared.col
        rows, cols = shared.row[off_diagonal], shared.col[off_diagonal]
        # Shrinkage stops pairs seen together only once or twice from looking like perfect matches.
        similarity = shared.data[off_diagonal] / (np.sqrt(counts[rows] * counts[cols]) + shrinkage)
        self._similarity = sparse.csr_matrix((similarity, (rows, cols)), shape=shared.shape)

    def score(self, query: TasteQuery) -> Scores:
        """Return the summed similarity of each game to the user's liked games."""
        rows = self._catalogue.rows(query.liked_ids)
        return np.asarray(self._similarity[rows].sum(axis=0), dtype=np.float64).ravel()
