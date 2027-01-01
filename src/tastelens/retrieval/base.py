"""The retriever interface and shared ranking helper."""

from collections.abc import Iterable
from typing import Protocol

import numpy as np
import numpy.typing as npt

from tastelens.data.store import Catalogue
from tastelens.domain import TasteQuery

Scores = npt.NDArray[np.float64]


class Retriever(Protocol):
    """Scores every game for a user. Zero or below means "no evidence for this game"."""

    def score(self, query: TasteQuery) -> Scores:
        """Return one score per catalogue row, higher meaning a better match."""
        ...


def rank(scores: Scores, catalogue: Catalogue, exclude: Iterable[str], limit: int) -> list[str]:
    """Return the top game IDs, skipping excluded games. Ties keep catalogue order."""
    masked = scores.copy()
    masked[catalogue.rows(exclude)] = -np.inf
    order = np.argsort(-masked, kind="stable")[:limit]
    return [catalogue.games[row].id for row in order if np.isfinite(masked[row])]
