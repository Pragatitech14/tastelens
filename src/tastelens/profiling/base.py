"""The profiler interface."""

from dataclasses import dataclass
from typing import Protocol

from tastelens.domain import Review, TasteProfile


@dataclass(frozen=True, slots=True)
class ProfileResult:
    """A profile plus counts that show how much of the model's draft was supported."""

    profile: TasteProfile
    proposed_signals: int
    supported_signals: int


class Profiler(Protocol):
    """Anything that can describe a user's taste."""

    async def build(self, reviews: tuple[Review, ...]) -> ProfileResult:
        """Return a taste profile based only on the given reviews."""
        ...
