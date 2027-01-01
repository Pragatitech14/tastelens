"""Clean the raw Steam data and create leakage-free train, dev, and test splits."""

import ast
import gzip
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tastelens.data.download import GAMES_FILE, REVIEWS_FILE, file_sha256
from tastelens.domain import EvalUser, Game, Review


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Parameters that fully determine the data split."""

    seed: int = 20_270_101
    min_likes: int = 5
    held_out_per_user: int = 2
    dev_users: int = 300
    test_users: int = 1_000


@dataclass(frozen=True, slots=True)
class UserHistory:
    """A pseudonymous user and their de-duplicated reviews."""

    user_id: str
    reviews: tuple[Review, ...]

    @property
    def liked_ids(self) -> tuple[str, ...]:
        """IDs of the games this user recommended."""
        return tuple(r.game_id for r in self.reviews if r.recommended)


@dataclass(frozen=True, slots=True)
class Splits:
    """Training likes plus the dev and test users. The three user sets never overlap."""

    train: tuple[UserHistory, ...]
    dev: tuple[EvalUser, ...]
    test: tuple[EvalUser, ...]


def parse_games(records: Iterable[dict[str, Any]]) -> dict[str, Game]:
    """Convert raw metadata to games, dropping entries with no ID, title, or tags."""
    games: dict[str, Game] = {}
    for record in records:
        game_id = record.get("id")
        title = record.get("title") or record.get("app_name")
        tags = tuple(dict.fromkeys([*record.get("tags", []), *record.get("genres", [])]))
        if not game_id or not title or not tags:
            continue
        year = str(record.get("release_date", ""))[:4]
        games[str(game_id)] = Game(
            id=str(game_id),
            title=title.strip(),
            tags=tags,
            release_year=int(year) if year.isdecimal() and len(year) == 4 else None,
            developer=record.get("developer"),
        )
    return games


def parse_histories(
    records: Iterable[dict[str, Any]], known_games: Iterable[str]
) -> list[UserHistory]:
    """Merge duplicate users, keep one review per game, and pseudonymise user IDs."""
    known = set(known_games)
    merged: dict[str, dict[str, Review]] = {}
    for record in records:
        reviews = merged.setdefault(_pseudonymise(record["user_id"]), {})
        for raw in record["reviews"]:
            if raw["item_id"] in known:
                reviews[raw["item_id"]] = Review(
                    game_id=raw["item_id"],
                    text=raw["review"].strip(),
                    recommended=raw["recommend"],
                )
    return [UserHistory(uid, tuple(reviews.values())) for uid, reviews in merged.items() if reviews]


def split_users(histories: Iterable[UserHistory], config: SplitConfig) -> Splits:
    """Assign whole users to splits, then hide some liked games of each dev and test user."""
    rng = random.Random(config.seed)  # noqa: S311 - reproducibility, not security
    ordered = sorted(histories, key=lambda h: h.user_id)
    eligible = [h for h in ordered if len(h.liked_ids) >= config.min_likes]
    needed = config.dev_users + config.test_users
    if len(eligible) < needed:
        raise ValueError(f"Need {needed} eligible users but found {len(eligible)}")
    rng.shuffle(eligible)
    evaluated = [_hold_out(h, config.held_out_per_user, rng) for h in eligible[:needed]]
    evaluated_ids = {user.user_id for user in evaluated}
    return Splits(
        train=tuple(h for h in ordered if h.user_id not in evaluated_ids),
        dev=tuple(evaluated[: config.dev_users]),
        test=tuple(evaluated[config.dev_users :]),
    )


def prepare_dataset(raw_dir: Path, processed_dir: Path, config: SplitConfig) -> dict[str, Any]:
    """Run the full pipeline and write processed files plus a manifest describing them."""
    games = parse_games(_read_raw(raw_dir / GAMES_FILE.name))
    histories = parse_histories(_read_raw(raw_dir / REVIEWS_FILE.name), games)
    splits = split_users(histories, config)

    processed_dir.mkdir(parents=True, exist_ok=True)
    _write_models(processed_dir / "games.jsonl", games.values())
    _write_models(processed_dir / "dev.jsonl", splits.dev)
    _write_models(processed_dir / "test.jsonl", splits.test)
    _write_lines(
        processed_dir / "train_likes.jsonl",
        (json.dumps(h.liked_ids) for h in splits.train if h.liked_ids),
    )
    manifest = {
        "sources": {f.name: file_sha256(raw_dir / f.name) for f in (GAMES_FILE, REVIEWS_FILE)},
        "split": {name: getattr(config, name) for name in config.__dataclass_fields__},
        "counts": {
            "games": len(games),
            "users": len(histories),
            "reviews": sum(len(h.reviews) for h in histories),
            "train_users": len(splits.train),
            "dev_users": len(splits.dev),
            "test_users": len(splits.test),
        },
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _hold_out(history: UserHistory, count: int, rng: random.Random) -> EvalUser:
    held_out = set(rng.sample(history.liked_ids, count))
    return EvalUser(
        user_id=history.user_id,
        visible_reviews=tuple(r for r in history.reviews if r.game_id not in held_out),
        held_out_ids=tuple(sorted(held_out)),
    )


def _pseudonymise(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()[:16]


def _read_raw(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records. The source files hold Python literals, one per line, not valid JSON."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield ast.literal_eval(line)


def _write_models(path: Path, models: Iterable[BaseModel]) -> None:
    _write_lines(path, (model.model_dump_json() for model in models))


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(f"{line}\n" for line in lines)
