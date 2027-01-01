import pytest

from tastelens.domain import Evidence, Sentiment
from tastelens.profiling.evidence import is_supported
from tastelens.profiling.keyword import KeywordProfiler
from tastelens.profiling.llm import LLMProfiler, ProfileDraft, SignalDraft
from tests.conftest import FakeLLM


@pytest.mark.parametrize(
    ("game_id", "quote", "expected"),
    [
        ("1", 'the dark made me "JUMP"', True),
        ("1", "the dark made me laugh", False),
        ("3", "The dark made me", False),
        ("9", "The dark made me", False),
        ("1", "me", False),
        ("1", "   ", False),
    ],
)
def test_quotes_must_come_from_the_right_review(reviews, game_id, quote, expected):
    assert is_supported(Evidence(game_id=game_id, quote=quote), reviews) is expected


def signal(quote, tags=("Horror",)):
    return SignalDraft(
        label="Scary games",
        sentiment=Sentiment.LIKE,
        tags=tags,
        evidence=Evidence(game_id="1", quote=quote),
    )


async def test_llm_profiler_drops_invented_quotes_and_tags(catalogue, reviews):
    llm = FakeLLM(
        ProfileDraft(
            summary="You like fear.",
            signals=(signal("Loved surviving", ("horror", "Made Up")), signal("best game ever")),
        )
    )
    result = await LLMProfiler(llm, catalogue).build(reviews)
    assert (result.proposed_signals, result.supported_signals) == (2, 1)
    assert result.profile.signals[0].tags == ("Horror",)


async def test_reviews_stay_out_of_the_instructions(catalogue, reviews):
    llm = FakeLLM(ProfileDraft(summary="", signals=()))
    await LLMProfiler(llm, catalogue).build(reviews)
    assert "Watering crops" in llm.prompts[0].content
    assert "Watering crops" not in llm.prompts[0].instructions


async def test_keyword_profiler_separates_likes_from_dislikes(catalogue, reviews):
    profile = (await KeywordProfiler(catalogue).build(reviews)).profile
    assert set(profile.tags(Sentiment.LIKE)) == {"Horror", "Survival"}
    assert set(profile.tags(Sentiment.DISLIKE)) == {"Farming", "Casual"}


async def test_keyword_profiler_handles_no_reviews(catalogue):
    profile = (await KeywordProfiler(catalogue).build(())).profile
    assert profile.signals == ()
    assert "no clear pattern" in profile.summary
