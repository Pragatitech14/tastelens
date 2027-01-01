"""Store anonymous ratings from real users of the demo."""

from dataclasses import dataclass

from tastelens.sqlite_store import SQLiteStore


@dataclass(frozen=True, slots=True)
class FeedbackCount:
    """Ratings for recommendations made with or without the LLM."""

    used_llm: bool
    helpful: int
    total: int


class FeedbackStore(SQLiteStore):
    """Keeps only the game, the rating, and the ranking method. No review text or identity."""

    schema = """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY,
            game_id TEXT NOT NULL,
            helpful INTEGER NOT NULL,
            used_llm INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """

    def add(self, game_id: str, *, helpful: bool, used_llm: bool) -> None:
        """Record one rating."""
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO feedback (game_id, helpful, used_llm) VALUES (?, ?, ?)",
                (game_id, helpful, used_llm),
            )

    def counts(self) -> list[FeedbackCount]:
        """Return totals for each ranking method."""
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT used_llm, SUM(helpful), COUNT(*) FROM feedback GROUP BY used_llm"
            ).fetchall()
        return [FeedbackCount(bool(llm), int(helpful), int(total)) for llm, helpful, total in rows]
