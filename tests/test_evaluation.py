from decimal import Decimal

import pytest

from tastelens.domain import EvalUser, Evidence, Sentiment
from tastelens.evaluation.experiment import (
    FINAL_RIVALS,
    FINAL_SYSTEM,
    REFERENCE,
    build_systems,
    popular_games,
)
from tastelens.evaluation.metrics import ndcg_at_k, recall_at_k
from tastelens.evaluation.report import RunInfo, build_report, to_markdown, write_report
from tastelens.evaluation.runner import evaluate, score_user
from tastelens.evaluation.stats import bootstrap_mean, wilson_interval
from tastelens.evaluation.systems import SinglePromptSystem, TitleList
from tastelens.evaluation.tuning import tune_fusion
from tastelens.llm.base import BudgetExceededError, LLMResponseError
from tastelens.profiling.llm import ProfileDraft, SignalDraft
from tastelens.ranking.llm import Pick, RankingDraft
from tests.conftest import FakeLLM


@pytest.fixture
def user(reviews):
    return EvalUser(user_id="u", visible_reviews=reviews, held_out_ids=("2", "4"))


def test_recall_counts_hits_in_the_top_k():
    assert recall_at_k(["a", "b", "c"], ["b", "c"], 2) == 0.5
    assert recall_at_k([], ["b"], 2) == 0


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k(["a", "b"], ["a", "b"], 10) == pytest.approx(1)
    assert ndcg_at_k(["x", "a"], ["a"], 10) == pytest.approx(0.63093, abs=1e-5)
    assert ndcg_at_k(["x", "x", "a"], ["a"], 2) == 0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
def test_metrics_reject_users_without_answers(metric):
    with pytest.raises(ValueError, match="relevant"):
        metric(["a"], [], 1)


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = [0.0, 1.0] * 50
    first = bootstrap_mean(values)
    assert first == bootstrap_mean(values)
    assert first.low < first.value == 0.5 < first.high
    assert first.excludes_zero
    assert not bootstrap_mean([-1.0, 1.0] * 50).excludes_zero


def test_wilson_matches_a_known_value():
    estimate = wilson_interval(8, 10)
    assert (estimate.low, estimate.high) == pytest.approx((0.490, 0.943), abs=1e-3)
    with pytest.raises(ValueError, match="total"):
        wilson_interval(0, 0)


def test_tail_recall_ignores_popular_games():
    scores = score_user(["head", "tail"], ["head", "other"], frozenset({"head"}))
    assert (scores.recall, scores.tail_recall) == (0.5, 0)
    assert score_user(["head"], ["head"], frozenset({"head"})).tail_recall is None


async def test_single_prompt_counts_titles_that_do_not_exist(catalogue, user):
    llm = FakeLLM(TitleList(titles=("Deep Cave", "Invented Game", "Dark Cave", "deep cave")))
    output = await SinglePromptSystem(llm, catalogue).run(user)
    assert output.ranked == ["2"]
    assert output.counters == {"titles_proposed": 4, "titles_not_in_catalogue": 1}


async def test_unusable_answers_score_zero(catalogue, user):
    system = SinglePromptSystem(FakeLLM(LLMResponseError("refused")), catalogue)
    result = await evaluate("x", system, [user], frozenset())
    assert (result.failures, result.recall.value) == (1, 0)


async def test_budget_errors_stop_the_run(catalogue, user):
    system = SinglePromptSystem(FakeLLM(BudgetExceededError("cap")), catalogue)
    with pytest.raises(ExceptionGroup):
        await evaluate("x", system, [user], frozenset())


async def test_full_experiment_and_report(catalogue, train_likes, user, tmp_path):
    draft = ProfileDraft(
        summary="",
        signals=(
            SignalDraft(
                label="Fear",
                sentiment=Sentiment.LIKE,
                tags=("Horror",),
                evidence=Evidence(game_id="1", quote="Loved surviving"),
            ),
        ),
    )
    ranking = RankingDraft(picks=(Pick(candidate=1, signal=1, reason="Scary"),))
    llm = FakeLLM(TitleList(titles=("Deep Cave",)), *[draft, ranking] * 5)
    systems = build_systems(catalogue, train_likes, llm, candidate_pool=10)
    results = [await evaluate(n, s, [user], frozenset({"5"})) for n, s in systems.items()]
    assert not llm.answers
    info = RunInfo("dev", 1, REFERENCE, "Tail note.", "fake", "low", Decimal("0.01"), {})
    report = build_report(info, results, FINAL_SYSTEM, FINAL_RIVALS)
    path = write_report(report, tmp_path, "run")
    assert path.read_text() == to_markdown(report)
    assert [c["rival"] for c in report["final_comparisons"]] == list(FINAL_RIVALS)
    assert all(f"| {name} |" in path.read_text() for name in systems)
    assert report["systems"][-1]["counters"]["signals_supported"] == 1


def test_llm_systems_need_a_client(catalogue, train_likes):
    systems = build_systems(catalogue, train_likes, None, candidate_pool=10)
    assert not [name for name in systems if name.startswith("llm")]


def test_popular_games_use_training_counts(train_likes):
    assert popular_games(train_likes) == {"1", "2", "3", "4", "5"}


async def test_tuning_sorts_trials_by_ndcg(catalogue, train_likes, user):
    trials = await tune_fusion(catalogue, train_likes, [user], frozenset())
    assert len(trials) == 12
    assert [t.ndcg for t in trials] == sorted((t.ndcg for t in trials), reverse=True)
