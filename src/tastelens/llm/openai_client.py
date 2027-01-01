"""OpenAI implementation of the LLM interface."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from openai import APIError, APIStatusError, AsyncOpenAI
from openai.types.responses import Response
from pydantic import ValidationError

from tastelens.config import ReasoningEffort
from tastelens.domain import FrozenModel
from tastelens.llm.base import LLMResponseError, LLMUnavailableError, Prompt
from tastelens.llm.pricing import TokenUsage, price_for
from tastelens.llm.storage import BudgetLedger, ResponseCache

_REQUEST_OVERHEAD_TOKENS = 200


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Parameters that affect model output, and therefore the cache key."""

    model: str
    reasoning_effort: ReasoningEffort
    max_output_tokens: int


class OpenAIClient:
    """Calls the Responses API with Structured Outputs, a cache, and a spending cap."""

    def __init__(
        self,
        client: AsyncOpenAI,
        config: ModelConfig,
        ledger: BudgetLedger,
        cache: ResponseCache | None,
        *,
        concurrency: int = 8,
    ) -> None:
        self._client = client
        self._config = config
        self._price = price_for(config.model)
        self._ledger = ledger
        self._cache = cache
        self._slots = asyncio.Semaphore(concurrency)

    async def generate[T: FrozenModel](self, prompt: Prompt, schema: type[T]) -> T:
        """Return a validated object, reusing a cached answer when one exists."""
        json_schema = schema.model_json_schema()
        key = self._cache_key(prompt, json_schema)
        cached = self._cache.get(key) if self._cache else None
        if cached is not None:
            return schema.model_validate_json(cached)

        async with self._slots:
            body = await self._call(prompt, schema.__name__, json_schema)
        try:
            result = schema.model_validate_json(body)
        except ValidationError as error:
            raise LLMResponseError(f"Answer does not match {schema.__name__}") from error
        if self._cache:
            self._cache.put(key, body)
        return result

    async def _call(self, prompt: Prompt, name: str, json_schema: dict[str, Any]) -> str:
        reservation = self._ledger.reserve(self._worst_case_cost(prompt, json_schema))
        try:
            response = await self._client.responses.create(
                model=self._config.model,
                instructions=prompt.instructions,
                input=prompt.content,
                reasoning={"effort": self._config.reasoning_effort},
                max_output_tokens=self._config.max_output_tokens,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": name,
                        "schema": json_schema,
                        "strict": True,
                    }
                },
                store=False,
            )
        except APIStatusError as error:
            self._ledger.settle(reservation, Decimal(0))
            raise LLMUnavailableError(f"OpenAI returned HTTP {error.status_code}") from error
        except APIError as error:
            # After a timeout we cannot know whether the call was billed, so keep the reservation.
            raise LLMUnavailableError("Could not reach OpenAI") from error
        if response.usage:
            self._ledger.settle(reservation, self._price.cost(_usage(response)))
        return _text(response)

    def _worst_case_cost(self, prompt: Prompt, json_schema: dict[str, Any]) -> Decimal:
        # A token covers at least one UTF-8 byte, so the byte count is a true upper bound.
        text = prompt.instructions + prompt.content + json.dumps(json_schema)
        return self._price.cost(
            TokenUsage(
                input_tokens=len(text.encode()) + _REQUEST_OVERHEAD_TOKENS,
                output_tokens=self._config.max_output_tokens,
            )
        )

    def _cache_key(self, prompt: Prompt, json_schema: dict[str, Any]) -> str:
        parts = [
            self._config.model,
            self._config.reasoning_effort,
            self._config.max_output_tokens,
            prompt.instructions,
            prompt.content,
            json_schema,
        ]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _usage(response: Response) -> TokenUsage:
    if response.usage is None:
        raise LLMResponseError("Response has no usage data")
    return TokenUsage(
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cached_input_tokens=response.usage.input_tokens_details.cached_tokens,
    )


def _text(response: Response) -> str:
    """Extract the answer, turning refusals and cut-off answers into errors."""
    if response.status != "completed":
        details = response.incomplete_details
        raise LLMResponseError(f"Response incomplete: {details.reason if details else 'unknown'}")
    for item in response.output:
        if item.type == "message" and any(part.type == "refusal" for part in item.content):
            raise LLMResponseError("The model refused the request")
    if not response.output_text:
        raise LLMResponseError("The model returned no text")
    return response.output_text
