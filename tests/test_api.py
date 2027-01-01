import pytest
from fastapi.testclient import TestClient

from tastelens.api.app import create_app
from tastelens.api.rate_limit import RateLimiter
from tastelens.bootstrap import Application, build_llm
from tastelens.config import Settings
from tastelens.feedback import FeedbackCount, FeedbackStore
from tests.test_ranking import make_recommender

REVIEWS = [{"game_id": "1", "text": "Loved surviving", "recommended": True}]


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        OPENAI_API_KEY=None,
        state_dir=tmp_path,
        web_dir=tmp_path / "none",
        requests_per_minute=5,
    )


@pytest.fixture
def client(catalogue, train_likes, settings):
    application = Application(catalogue, make_recommender(catalogue, train_likes))
    return TestClient(create_app(settings, application))


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "games": 5}


def test_search_puts_prefix_matches_first(client):
    titles = [game["title"] for game in client.get("/api/games", params={"q": "farm"}).json()]
    assert titles == ["Happy Farm", "Sunny Farm"]
    assert client.get("/api/games", params={"q": "!!"}).json() == []
    assert client.get("/api/games", params={"q": "a"}).status_code == 422


def test_profile_then_recommend(client):
    profile = client.post("/api/profile", json={"reviews": REVIEWS}).json()
    assert profile["used_llm"] is False
    body = {"reviews": REVIEWS, "profile": profile["profile"], "limit": 2, "mode": "discovery"}
    response = client.post("/api/recommendations", json=body)
    assert response.status_code == 200
    assert response.json()["recommendations"][0]["game"]["title"] == "Deep Cave"


@pytest.mark.parametrize(
    ("reviews", "status"),
    [
        ([], 422),
        ([{"game_id": "404"}], 404),
        ([{"game_id": "1", "text": "x" * 1_001}], 422),
        ([{"game_id": "1"}] * 31, 422),
    ],
)
def test_bad_reviews_are_rejected(client, reviews, status):
    assert client.post("/api/profile", json={"reviews": reviews}).status_code == status


def test_feedback_is_stored(client, settings):
    body = {"game_id": "2", "helpful": True, "used_llm": False}
    assert client.post("/api/feedback", json=body).status_code == 204
    assert client.post("/api/feedback", json=body | {"game_id": "404"}).status_code == 404
    store = FeedbackStore(settings.state_dir / "feedback.sqlite3")
    assert store.counts() == [FeedbackCount(used_llm=False, helpful=1, total=1)]


def test_rate_limit_applies(client):
    codes = [client.post("/api/profile", json={"reviews": REVIEWS}).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_rate_limiter_window_slides_per_client():
    now = [0.0]
    limiter = RateLimiter(1, 60, clock=lambda: now[0])
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    now[0] = 60
    assert limiter.allow("a")


def test_llm_is_optional(settings):
    assert build_llm(settings, use_cache=False) is None
    with_key = settings.model_copy(
        update={"openai_api_key": Settings(OPENAI_API_KEY="k").openai_api_key}
    )
    assert build_llm(with_key, use_cache=True) is not None
