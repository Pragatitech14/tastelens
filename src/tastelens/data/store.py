"""Read access to the processed dataset."""

import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from tastelens.domain import EvalUser, Game


class DatasetMissingError(RuntimeError):
    """Raised when processed data has not been created yet."""


def normalise_title(title: str) -> str:
    """Reduce a title to lowercase letters and digits so that minor variants match."""
    folded = unicodedata.normalize("NFKC", title).casefold()
    return re.sub(r"[\W_]+", "", folded)


class Catalogue:
    """An ordered, indexed collection of games. Row order matches every score vector."""

    def __init__(self, games: Iterable[Game]) -> None:
        self.games: Sequence[Game] = tuple(games)
        self._rows = {game.id: row for row, game in enumerate(self.games)}

    def __len__(self) -> int:
        return len(self.games)

    def __contains__(self, game_id: object) -> bool:
        return game_id in self._rows

    def __getitem__(self, game_id: str) -> Game:
        return self.games[self._rows[game_id]]

    def rows(self, game_ids: Iterable[str]) -> list[int]:
        """Return row numbers for the known IDs, ignoring unknown ones."""
        return [self._rows[i] for i in game_ids if i in self._rows]

    @cached_property
    def tag_names(self) -> dict[str, str]:
        """Map each casefolded tag to its display form."""
        return {tag.casefold(): tag for game in self.games for tag in game.tags}

    @cached_property
    def _titles(self) -> dict[str, str]:
        return {normalise_title(g.title): g.id for g in reversed(self.games)}

    def find_title(self, title: str) -> Game | None:
        """Return the game whose normalised title matches exactly, if there is one."""
        game_id = self._titles.get(normalise_title(title))
        return self[game_id] if game_id else None


class ProcessedData:
    """Loads files written by `tastelens.data.prepare`."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def catalogue(self) -> Catalogue:
        """Load all games."""
        return Catalogue(Game.model_validate_json(line) for line in self._lines("games.jsonl"))

    def train_likes(self) -> list[list[str]]:
        """Load the liked game IDs of every training user."""
        return [json.loads(line) for line in self._lines("train_likes.jsonl")]

    def eval_users(self, split: Literal["dev", "test"]) -> list[EvalUser]:
        """Load dev or test users in their fixed, pre-shuffled order."""
        return [EvalUser.model_validate_json(line) for line in self._lines(f"{split}.jsonl")]

    def manifest(self) -> dict[str, Any]:
        """Load the description of how the data was created."""
        manifest: dict[str, Any] = json.loads("".join(self._lines("manifest.json")))
        return manifest

    def _lines(self, name: str) -> list[str]:
        path = self._directory / name
        if not path.exists():
            raise DatasetMissingError(f"{path} not found. Run `tastelens data` first.")
        with path.open(encoding="utf-8") as handle:
            return handle.readlines()
