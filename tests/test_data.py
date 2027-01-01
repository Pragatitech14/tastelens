import gzip
import json
from dataclasses import replace

import httpx
import pytest

from tastelens.data import download as download_module
from tastelens.data.download import GAMES_FILE, REVIEWS_FILE, IntegrityError, download_dataset
from tastelens.data.prepare import (
    SplitConfig,
    parse_games,
    parse_histories,
    prepare_dataset,
    split_users,
)
from tastelens.data.store import Catalogue, DatasetMissingError, ProcessedData

CONFIG = SplitConfig(min_likes=3, held_out_per_user=1, dev_users=2, test_users=3)


def raw_game(number: int) -> dict:
    return {"id": str(number), "title": f"Game {number}", "tags": ["Action"], "genres": ["Action"]}


def raw_user(name: str, liked: range) -> dict:
    reviews = [{"item_id": str(i), "recommend": True, "review": f"good {i}"} for i in liked]
    return {"user_id": name, "reviews": reviews}


def test_parse_games_drops_incomplete_records_and_repeated_tags():
    records = [raw_game(1), {"id": "2", "title": "No tags"}, {"title": "No id", "tags": ["A"]}]
    assert {k: g.tags for k, g in parse_games(records).items()} == {"1": ("Action",)}


@pytest.mark.parametrize(("date", "year"), [("2018-01-04", 2018), ("Soon..", None), (None, None)])
def test_parse_games_reads_only_real_years(date, year):
    assert parse_games([raw_game(1) | {"release_date": date}])["1"].release_year == year


def test_parse_histories_merges_users_hides_ids_and_skips_unknown_games():
    histories = parse_histories(
        [raw_user("alice", range(1, 3)), raw_user("alice", range(2, 5))], ["1", "2", "3"]
    )
    assert len(histories) == 1
    assert sorted(histories[0].liked_ids) == ["1", "2", "3"]
    assert "alice" not in histories[0].user_id


def test_split_has_no_leakage_and_is_reproducible():
    games = [str(i) for i in range(6)]
    histories = parse_histories([raw_user(f"u{i}", range(5)) for i in range(8)], games)
    splits = split_users(histories, CONFIG)
    groups = [{u.user_id for u in group} for group in (splits.train, splits.dev, splits.test)]
    assert [len(group) for group in groups] == [3, 2, 3]
    assert len(set.union(*groups)) == 8
    for user in (*splits.dev, *splits.test):
        assert not {r.game_id for r in user.visible_reviews} & set(user.held_out_ids)
    assert split_users(reversed(histories), CONFIG) == splits
    assert split_users(histories, replace(CONFIG, seed=1)) != splits


def test_split_rejects_too_few_users():
    with pytest.raises(ValueError, match="eligible"):
        split_users([], CONFIG)


def test_prepare_round_trip(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    for name, records in (
        (GAMES_FILE.name, [raw_game(i) for i in range(6)]),
        (REVIEWS_FILE.name, [raw_user(f"u{i}", range(5)) for i in range(8)]),
    ):
        with gzip.open(raw / name, "wt") as handle:
            handle.writelines(f"{record!r}\n" for record in records)
    manifest = prepare_dataset(raw, processed, CONFIG)
    data = ProcessedData(processed)
    assert data.manifest() == json.loads(json.dumps(manifest))
    assert len(data.catalogue()) == 6
    assert len(data.train_likes()) == 3
    assert len(data.eval_users("test")) == 3


def test_missing_data_explains_what_to_do(tmp_path):
    with pytest.raises(DatasetMissingError, match="tastelens data"):
        ProcessedData(tmp_path).catalogue()


def test_catalogue_matches_titles_loosely(catalogue: Catalogue):
    match = catalogue.find_title("  DARK-cave™ ".replace("™", ""))
    assert match is not None
    assert match.id == "1"
    assert catalogue.find_title("Half-Life 3") is None


def test_download_rejects_corrupt_files(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"corrupt"))
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(download_module.httpx, "stream", client.stream)
    with pytest.raises(IntegrityError):
        download_dataset(tmp_path)
    assert list(tmp_path.iterdir()) == []
