"""Deterministic checks that quotes really come from the user's reviews."""

import re
import unicodedata
from collections.abc import Iterable

from tastelens.domain import Evidence, Review

_MIN_QUOTE_CHARS = 4


def _normalise(text: str) -> str:
    """Ignore differences in case, whitespace, and Unicode form, such as curly quotes."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = folded.translate(str.maketrans("\u2018\u2019\u201c\u201d", "''\"\""))
    return re.sub(r"\s+", " ", folded).strip()


def is_supported(evidence: Evidence, reviews: Iterable[Review]) -> bool:
    """Return whether the quote appears word for word in the user's review of that game."""
    quote = _normalise(evidence.quote)
    return len(quote) >= _MIN_QUOTE_CHARS and any(
        quote in _normalise(review.text) for review in reviews if review.game_id == evidence.game_id
    )
