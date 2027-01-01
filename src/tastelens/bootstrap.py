"""Composition root: the one place where settings become concrete objects."""

from dataclasses import dataclass

from openai import AsyncOpenAI

from tastelens.config import Settings
from tastelens.data.store import Catalogue, ProcessedData
from tastelens.llm.openai_client import ModelConfig, OpenAIClient
from tastelens.llm.storage import BudgetLedger, ResponseCache
from tastelens.profiling.base import Profiler
from tastelens.profiling.keyword import KeywordProfiler
from tastelens.profiling.llm import LLMProfiler
from tastelens.ranking.base import Ranker
from tastelens.ranking.llm import LLMRanker
from tastelens.ranking.template import TemplateRanker
from tastelens.recommender import Recommender, Stage
from tastelens.retrieval.fusion import HybridFactory
from tastelens.retrieval.popularity import count_fans


@dataclass(frozen=True, slots=True)
class Application:
    """The objects a running server needs."""

    catalogue: Catalogue
    recommender: Recommender


def build_ledger(settings: Settings) -> BudgetLedger:
    """Open the spending ledger."""
    return BudgetLedger(settings.state_dir / "ledger.sqlite3", settings.budget_usd)


def build_llm(settings: Settings, *, use_cache: bool) -> OpenAIClient | None:
    """Create the LLM client, or return None when no API key is configured."""
    if settings.openai_api_key is None:
        return None
    return OpenAIClient(
        AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value(), timeout=90, max_retries=3),
        ModelConfig(settings.llm_model, settings.reasoning_effort, settings.max_output_tokens),
        build_ledger(settings),
        ResponseCache(settings.state_dir / "cache.sqlite3") if use_cache else None,
        concurrency=settings.llm_concurrency,
    )


def build_application(settings: Settings) -> Application:
    """Load data and wire the production pipeline."""
    data = ProcessedData(settings.processed_dir)
    catalogue = data.catalogue()
    train_likes = data.train_likes()
    # Visitors' reviews are personal, so the public app does not write answers to disk.
    llm = build_llm(settings, use_cache=False)
    profiler: Stage[Profiler] = Stage(
        fallback=KeywordProfiler(catalogue),
        preferred=LLMProfiler(llm, catalogue) if llm else None,
    )
    ranker: Stage[Ranker] = Stage(
        fallback=TemplateRanker(catalogue),
        preferred=LLMRanker(llm, catalogue, fans=count_fans(train_likes)) if llm else None,
    )
    recommender = Recommender(
        catalogue,
        HybridFactory(catalogue, train_likes).build_modes(),
        profiler,
        ranker,
        candidate_pool=settings.candidate_pool,
    )
    return Application(catalogue, recommender)
