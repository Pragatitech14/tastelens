"""The LLM interface used by the rest of the application."""

from dataclasses import dataclass
from typing import Protocol

from tastelens.domain import FrozenModel


class LLMError(RuntimeError):
    """Base class for all LLM failures."""


class LLMResponseError(LLMError):
    """The model answered, but the answer was refused, cut off, or invalid."""


class LLMUnavailableError(LLMError):
    """The provider could not be reached or rejected the request."""


class BudgetExceededError(LLMError):
    """A call was blocked because it could exceed the spending cap."""


@dataclass(frozen=True, slots=True)
class Prompt:
    """Trusted instructions kept separate from untrusted user content."""

    instructions: str
    content: str


class LLMClient(Protocol):
    """Anything that can turn a prompt into a validated object."""

    async def generate[T: FrozenModel](self, prompt: Prompt, schema: type[T]) -> T:
        """Return an instance of `schema`, or raise an `LLMError`."""
        ...
