"""Model prices used to enforce the spending cap."""

from dataclasses import dataclass
from decimal import Decimal

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens billed for one call. Output includes reasoning tokens."""

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """US dollars per million tokens."""

    input: Decimal
    cached_input: Decimal
    output: Decimal

    def cost(self, usage: TokenUsage) -> Decimal:
        """Return the cost of a call in US dollars."""
        fresh = usage.input_tokens - usage.cached_input_tokens
        total = (
            fresh * self.input
            + usage.cached_input_tokens * self.cached_input
            + usage.output_tokens * self.output
        )
        return total / _MILLION


# Standard tier, read on 2027-01-01 from https://developers.openai.com/api/docs/pricing
_PRICES = {
    "gpt-6-luna": ModelPrice(Decimal("0.10"), Decimal("0.01"), Decimal("0.50")),
    "gpt-6.1-terra": ModelPrice(Decimal("1.00"), Decimal("0.05"), Decimal("5.00")),
}


def price_for(model: str) -> ModelPrice:
    """Return a model's price. Unknown models are rejected because they cannot be capped."""
    try:
        return _PRICES[model]
    except KeyError:
        known = ", ".join(sorted(_PRICES))
        raise ValueError(f"No price is configured for {model!r}. Known models: {known}") from None
