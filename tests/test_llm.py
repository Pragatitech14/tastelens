import json
from decimal import Decimal

import httpx
import pytest
from openai import AsyncOpenAI

from tastelens.domain import FrozenModel
from tastelens.llm.base import BudgetExceededError, LLMResponseError, LLMUnavailableError, Prompt
from tastelens.llm.openai_client import ModelConfig, OpenAIClient
from tastelens.llm.pricing import TokenUsage, price_for
from tastelens.llm.storage import BudgetLedger, ResponseCache
from tastelens.profiling.llm import ProfileDraft
from tastelens.ranking.llm import RankingDraft

PROMPT = Prompt("Be brief.", "Hello")


class Answer(FrozenModel):
    word: str


def response(text='{"word": "hi"}', status="completed", kind="output_text") -> httpx.Response:
    part = (
        {"type": kind, "annotations": [], "text": text}
        if kind == "output_text"
        else {"type": "refusal", "refusal": text}
    )
    return httpx.Response(
        200,
        json={
            "id": "r",
            "object": "response",
            "created_at": 0,
            "model": "gpt-6-luna",
            "status": status,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "incomplete_details": {"reason": "max_output_tokens"}
            if status != "completed"
            else None,
            "output": [
                {
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "status": status,
                    "content": [part],
                }
            ],
            "usage": {
                "input_tokens": 1_000,
                "output_tokens": 200,
                "total_tokens": 1_200,
                "input_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 100},
            },
        },
    )


class Harness:
    """An OpenAI client whose network is replaced by a function."""

    def __init__(self, tmp_path, reply, limit="1") -> None:
        self.requests: list[dict] = []
        self.ledger = BudgetLedger(tmp_path / "ledger.sqlite3", Decimal(limit))

        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(json.loads(request.content))
            if isinstance(reply, Exception):
                raise reply
            return reply

        self.client = OpenAIClient(
            AsyncOpenAI(
                api_key="test",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            ),
            ModelConfig("gpt-6-luna", "low", 1_000),
            self.ledger,
            ResponseCache(tmp_path / "cache.sqlite3"),
        )


async def test_success_is_validated_billed_and_cached(tmp_path):
    harness = Harness(tmp_path, response())
    assert await harness.client.generate(PROMPT, Answer) == Answer(word="hi")
    # 500 fresh + 500 cached input + 200 output tokens at Luna prices.
    assert harness.ledger.spent_usd() == Decimal("0.000155")
    assert await harness.client.generate(PROMPT, Answer) == Answer(word="hi")
    assert len(harness.requests) == 1
    assert harness.requests[0]["store"] is False
    assert harness.requests[0]["text"]["format"]["strict"] is True


@pytest.mark.parametrize(
    "reply",
    [
        response(status="incomplete"),
        response("No.", kind="refusal"),
        response("not json"),
        response('{"other": 1}'),
        response(""),
    ],
)
async def test_bad_answers_are_billed_but_not_cached(tmp_path, reply):
    harness = Harness(tmp_path, reply)
    for _ in range(2):
        with pytest.raises(LLMResponseError):
            await harness.client.generate(PROMPT, Answer)
    assert len(harness.requests) == 2
    assert harness.ledger.spent_usd() == Decimal("0.00031")


async def test_rejected_request_is_not_billed(tmp_path):
    harness = Harness(tmp_path, httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(LLMUnavailableError, match="401"):
        await harness.client.generate(PROMPT, Answer)
    assert harness.ledger.spent_usd() == 0


async def test_timeout_keeps_the_reservation(tmp_path):
    harness = Harness(tmp_path, httpx.ReadTimeout("slow"))
    with pytest.raises(LLMUnavailableError):
        await harness.client.generate(PROMPT, Answer)
    assert harness.ledger.spent_usd() > 0


async def test_cap_blocks_the_call_before_it_is_sent(tmp_path):
    harness = Harness(tmp_path, response(), limit="0.0001")
    with pytest.raises(BudgetExceededError):
        await harness.client.generate(PROMPT, Answer)
    assert harness.requests == []


def test_ledger_survives_restarts(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    first = BudgetLedger(path, Decimal(1))
    first.settle(first.reserve(Decimal("0.9")), Decimal("0.6"))
    second = BudgetLedger(path, Decimal(1))
    assert second.spent_usd() == Decimal("0.6")
    with pytest.raises(BudgetExceededError):
        second.reserve(Decimal("0.41"))


def test_unknown_models_cannot_bypass_the_cap():
    with pytest.raises(ValueError, match="No price"):
        price_for("mystery-model")


def test_price_arithmetic():
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert price_for("gpt-6.1-terra").cost(usage) == Decimal(6)


@pytest.mark.parametrize("schema", [ProfileDraft, RankingDraft])
def test_schemas_follow_structured_output_rules(schema):
    """Every object must forbid extra keys and require all of its properties."""
    document = schema.model_json_schema()
    for node in [document, *document["$defs"].values()]:
        if node["type"] == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
