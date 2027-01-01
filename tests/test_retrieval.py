import numpy as np
import pytest

from tastelens.domain import Mode, TasteQuery
from tastelens.retrieval.base import rank
from tastelens.retrieval.collaborative import CollaborativeRetriever
from tastelens.retrieval.content import ContentRetriever
from tastelens.retrieval.fusion import FusionRetriever, HybridFactory
from tastelens.retrieval.popularity import PopularityRetriever

LIKES_CAVES = TasteQuery(liked_ids=("1",))


def top(retriever, catalogue, query, exclude=()):
    return rank(retriever.score(query), catalogue, exclude, 1)[0]


def test_popularity_ignores_the_user(catalogue, train_likes):
    retriever = PopularityRetriever(catalogue, train_likes)
    assert top(retriever, catalogue, LIKES_CAVES) == "5"
    assert top(retriever, catalogue, TasteQuery()) == "5"


def test_content_finds_similar_games(catalogue):
    assert top(ContentRetriever(catalogue), catalogue, LIKES_CAVES, ["1"]) == "2"


def test_content_uses_profile_tags_without_history(catalogue):
    query = TasteQuery(liked_tags=("fps", "not a real tag"))
    assert top(ContentRetriever(catalogue), catalogue, query) == "5"


def test_content_dislikes_lower_scores(catalogue):
    retriever = ContentRetriever(catalogue)
    before = retriever.score(TasteQuery(liked_tags=("Co-op",)))
    after = retriever.score(TasteQuery(liked_tags=("Co-op",), disliked_tags=("Farming",)))
    assert after[3] < before[3]
    assert after[1] == pytest.approx(before[1])


def test_collaborative_matches_shrunken_cosine(catalogue, train_likes):
    scores = CollaborativeRetriever(catalogue, train_likes, shrinkage=1).score(LIKES_CAVES)
    # Games 1 and 2 share two fans, and have three and two fans in total.
    assert scores[1] == pytest.approx(2 / (np.sqrt(3 * 2) + 1))
    assert scores[0] == 0
    assert scores[2] == 0


def test_collaborative_handles_no_history(catalogue, train_likes):
    scores = CollaborativeRetriever(catalogue, train_likes).score(TasteQuery())
    assert scores.shape == (5,)
    assert not scores.any()


def test_fusion_gives_no_credit_without_evidence(catalogue, train_likes):
    fused = FusionRetriever([(CollaborativeRetriever(catalogue, train_likes), 1.0)])
    assert fused.score(LIKES_CAVES)[2] == 0


def test_discovery_mode_drops_popularity(catalogue, train_likes):
    modes = HybridFactory(catalogue, train_likes).build_modes()
    query = TasteQuery(liked_ids=("3",))
    assert modes[Mode.BALANCED].score(query)[4] > 0
    assert modes[Mode.DISCOVERY].score(query)[4] == 0


def test_rank_excludes_and_limits(catalogue):
    assert rank(np.array([5.0, 4, 3, 2, 1]), catalogue, ["1", "unknown"], 2) == ["2", "3"]
    assert len(rank(np.zeros(5), catalogue, ["1"], 10)) == 4
