import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tastelens import cli
from tastelens.api.app import create_app
from tastelens.config import Settings
from tastelens.domain import EvalUser, Review

runner = CliRunner()


@pytest.fixture
def settings(tmp_path, catalogue, train_likes, monkeypatch):
    """Point every command at a small processed dataset in a temporary folder."""
    settings = Settings(
        _env_file=None,
        OPENAI_API_KEY=None,
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        reports_dir=tmp_path / "reports",
        web_dir=tmp_path / "web",
    )
    folder = settings.processed_dir
    folder.mkdir(parents=True)
    users = [
        EvalUser(
            user_id=str(i),
            visible_reviews=(Review(game_id="1", text="Scary", recommended=True),),
            held_out_ids=("2",),
        )
        for i in range(3)
    ]
    files = {
        "games.jsonl": [game.model_dump_json() for game in catalogue.games],
        "dev.jsonl": [user.model_dump_json() for user in users],
        "train_likes.jsonl": [json.dumps(likes) for likes in train_likes],
        "manifest.json": ["{}"],
    }
    for name, lines in files.items():
        (folder / name).write_text("".join(f"{line}\n" for line in lines))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return settings


def test_evaluate_writes_a_report(settings):
    result = runner.invoke(cli.app, ["evaluate", "--users", "2"])
    assert result.exit_code == 0, result.output
    report = json.loads((settings.reports_dir / "dev-2-baselines.json").read_text())
    assert report["users"] == 2
    assert report["cost_usd"] == "0"


@pytest.mark.parametrize("arguments", [["--llm"], ["--split", "test"]])
@pytest.mark.usefixtures("settings")
def test_evaluate_explains_missing_setup(arguments):
    assert runner.invoke(cli.app, ["evaluate", *arguments]).exit_code == 2


def test_tune_saves_all_trials(settings):
    assert runner.invoke(cli.app, ["tune"]).exit_code == 0
    assert len(json.loads((settings.reports_dir / "tuning.json").read_text())) == 12


@pytest.mark.usefixtures("settings")
def test_budget_and_feedback_start_empty():
    assert "$0.0000 of $10.00 used" in runner.invoke(cli.app, ["budget"]).output
    assert "No feedback yet" in runner.invoke(cli.app, ["feedback"]).output


def test_server_starts_from_processed_data_and_serves_the_web_app(settings):
    settings.web_dir.mkdir()
    (settings.web_dir / "index.html").write_text("TasteLens")
    client = TestClient(create_app(settings))
    assert client.get("/api/health").json()["games"] == 5
    assert client.get("/").text == "TasteLens"
