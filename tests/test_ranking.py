import pytest

from tastelens.domain import Evidence, Mode, Sentiment, TasteProfile, TasteQuery, TasteSignal
from tastelens.llm.base import LLMResponseError
from tastelens.profiling.keyword import KeywordProfiler
from tastelens.profiling.llm import LLMProfiler, ProfileDraft
from tastelens.ranking.base import RankingContext
from tastelens.ranking.llm import LLMRanker, Pick, RankingDraft
from tastelens.ranking.template import TemplateRanker
from tastelens.recommender import Recommender, Stage
from tastelens.retrieval.fusion import HybridFactory
from tests.conftest import FakeLLM

EVIDENCE = Evidence(game_id="1", quote="Loved surviving")
PROFILE = TasteProfile(
    summary="",
    signals=(TasteSignal(label="Fear", sentiment=Sentiment.LIKE, evidence=EVIDENCE),),
)


def picks(*numbers, signal=1):
    return RankingDraft(
        picks=tuple(Pick(candidate=n, signal=signal, reason="Because") for n in numbers)
    )


@pytest.fixture
def context(reviews):
    return RankingContext(PROFILE, reviews)


async def ranked_ids(ranker, context, catalogue, limit=3):
    candidates = [catalogue[i] for i in ("2", "4", "5")]
    return [r.game.id for r in await ranker.rank(context, candidates, limit)]


async def test_llm_order_wins_without_blending(catalogue, context):
    ranker = LLMRanker(FakeLLM(picks(3, 1)), catalogue, retrieval_weight=0)
    assert await ranked_ids(ranker, context, catalogue) == ["5", "2", "4"]


async def test_blending_respects_both_orders(catalogue, context):
    ranker = LLMRanker(FakeLLM(picks(2, 1, 3)), catalogue, retrieval_weight=5)
    assert await ranked_ids(ranker, context, catalogue) == ["2", "4", "5"]


async def test_invalid_and_repeated_numbers_are_ignored(catalogue, context):
    ranker = LLMRanker(FakeLLM(picks(0, 99, -1, 3, 3)), catalogue, retrieval_weight=0)
    assert await ranked_ids(ranker, context, catalogue) == ["5", "2", "4"]


async def test_evidence_comes_only_from_a_verified_signal(catalogue, context):
    for number, expected in ((1, EVIDENCE), (7, None), (0, None), (None, None)):
        ranker = LLMRanker(FakeLLM(picks(1, signal=number)), catalogue)
        result = await ranker.rank(context, [catalogue["2"]], 1)
        assert result[0].evidence == expected


async def test_no_candidates_means_no_call(catalogue, context):
    llm = FakeLLM()
    assert await LLMRanker(llm, catalogue).rank(context, [], 5) == []
    assert llm.prompts == []


async def test_template_explains_shared_tags(catalogue, context):
    result = await TemplateRanker(catalogue).rank(context, [catalogue["2"], catalogue["5"]], 2)
    assert result[0].reason == "Shares Horror, Survival with Dark Cave, which you liked."
    assert result[1].reason == "Popular with players overall."


def make_recommender(catalogue, train_likes, llm=None):
    return Recommender(
        catalogue,
        HybridFactory(catalogue, train_likes).build_modes(),
        Stage(KeywordProfiler(catalogue), LLMProfiler(llm, catalogue) if llm else None),
        Stage(TemplateRanker(catalogue), LLMRanker(llm, catalogue) if llm else None),
    )


@pytest.mark.parametrize("mode", list(Mode))
async def test_pipeline_works_without_an_llm(catalogue, train_likes, reviews, mode):
    recommender = make_recommender(catalogue, train_likes)
    profile = await recommender.profile(reviews)
    result = await recommender.recommend(reviews, profile.value, 2, mode)
    assert not result.used_llm
    assert len(result.value) == 2
    assert not {"1", "3"} & {r.game.id for r in result.value}


async def test_pipeline_falls_back_when_the_llm_fails(catalogue, train_likes, reviews):
    llm = FakeLLM(LLMResponseError("refused"), LLMResponseError("refused"))
    recommender = make_recommender(catalogue, train_likes, llm)
    profile = await recommender.profile(reviews)
    result = await recommender.recommend(reviews, profile.value, 2)
    assert (profile.used_llm, result.used_llm) == (False, False)
    assert result.value


async def test_pipeline_falls_back_when_no_signal_is_supported(catalogue, train_likes, reviews):
    llm = FakeLLM(ProfileDraft(summary="Empty", signals=()))
    profile = await make_recommender(catalogue, train_likes, llm).profile(reviews)
    assert not profile.used_llm
    assert profile.value.signals


async def test_fan_counts_are_shown_only_when_given(catalogue, context):
    for fans, expected in ((None, False), ({"2": 7}, True)):
        llm = FakeLLM(picks(1))
        await LLMRanker(llm, catalogue, fans=fans).rank(context, [catalogue["2"]], 1)
        assert ('"fans": 7' in llm.prompts[0].content) is expected
        assert ('"fans"' in llm.prompts[0].instructions) is expected


def test_inferred_tags_are_kept_out_of_retrieval_by_default(reviews):
    inferred = TasteSignal(
        label="Fear", sentiment=Sentiment.LIKE, tags=("Horror",), evidence=EVIDENCE
    )
    added = TasteSignal(label="Stealth", sentiment=Sentiment.LIKE, tags=("Stealth",))
    profile = TasteProfile(summary="", signals=(inferred, added))
    assert TasteQuery.from_user(reviews, profile).liked_tags == ("Stealth",)
    query = TasteQuery.from_user(reviews, profile, include_inferred=True)
    assert query.liked_tags == ("Horror", "Stealth")
