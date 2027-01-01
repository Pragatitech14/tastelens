"""Define the systems compared in the evaluation, from simplest to most complex."""

from collections.abc import Sequence

from tastelens.data.store import Catalogue
from tastelens.domain import Mode
from tastelens.evaluation.systems import (
    PipelineSystem,
    RetrieverSystem,
    SinglePromptSystem,
    System,
)
from tastelens.llm.base import LLMClient
from tastelens.profiling.llm import LLMProfiler
from tastelens.ranking.llm import LLMRanker
from tastelens.retrieval.collaborative import CollaborativeRetriever
from tastelens.retrieval.content import ContentRetriever
from tastelens.retrieval.fusion import HybridFactory
from tastelens.retrieval.popularity import PopularityRetriever, count_fans

REFERENCE = "popularity"
# Chosen by dev NDCG before the test split was used.
FINAL_SYSTEM = "llm_v4_no_inferred_tags"
FINAL_RIVALS = ("llm_single_prompt", "llm_v1_rank", "hybrid", REFERENCE)
HEAD_SIZE = 50
TAIL_DEFINITION = (
    f"Tail recall counts only hidden games outside the {HEAD_SIZE} most liked in training data."
)


def popular_games(train_likes: Sequence[Sequence[str]]) -> frozenset[str]:
    """Return the head of the popularity distribution, measured on training users only."""
    return frozenset(game_id for game_id, _ in count_fans(train_likes).most_common(HEAD_SIZE))


def build_systems(
    catalogue: Catalogue,
    train_likes: Sequence[Sequence[str]],
    llm: LLMClient | None,
    *,
    candidate_pool: int,
) -> dict[str, System]:
    """Create every system. LLM systems are included only when a client is given."""
    modes = HybridFactory(catalogue, train_likes).build_modes()
    systems: dict[str, System] = {
        REFERENCE: RetrieverSystem(catalogue, PopularityRetriever(catalogue, train_likes)),
        "content": RetrieverSystem(catalogue, ContentRetriever(catalogue)),
        "collaborative": RetrieverSystem(catalogue, CollaborativeRetriever(catalogue, train_likes)),
        "hybrid": RetrieverSystem(catalogue, modes[Mode.BALANCED]),
        "hybrid_discovery": RetrieverSystem(catalogue, modes[Mode.DISCOVERY]),
    }
    if llm is None:
        return systems

    profiler = LLMProfiler(llm, catalogue)
    fans = count_fans(train_likes)
    blended = LLMRanker(llm, catalogue, fans=fans)

    def pipeline(
        ranker: LLMRanker, *, mode: Mode = Mode.BALANCED, include_inferred: bool = False
    ) -> PipelineSystem:
        return PipelineSystem(
            catalogue,
            modes[mode],
            profiler,
            ranker,
            candidate_pool=candidate_pool,
            include_inferred=include_inferred,
        )

    first_ranker = LLMRanker(llm, catalogue, retrieval_weight=0)
    fan_aware_ranker = LLMRanker(llm, catalogue, fans=fans, retrieval_weight=0)
    return systems | {
        "llm_single_prompt": SinglePromptSystem(llm, catalogue),
        "llm_v1_rank": pipeline(first_ranker, include_inferred=True),
        "llm_v2_add_fans": pipeline(fan_aware_ranker, include_inferred=True),
        "llm_v3_blend": pipeline(blended, include_inferred=True),
        FINAL_SYSTEM: pipeline(blended),
        "llm_v4_discovery": pipeline(blended, mode=Mode.DISCOVERY),
    }
