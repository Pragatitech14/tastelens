"""Spending ledger and response cache."""

import sqlite3
from decimal import Decimal
from pathlib import Path

from tastelens.llm.base import BudgetExceededError
from tastelens.sqlite_store import SQLiteStore

_MICROS = Decimal(1_000_000)


class BudgetLedger(SQLiteStore):
    """Enforces a lifetime spending cap by reserving the worst-case cost before each call.

    A reservation that is never settled, for example after a crash, keeps counting as spent.
    The ledger can therefore overstate spending but not understate it.
    """

    schema = "CREATE TABLE IF NOT EXISTS spend (id INTEGER PRIMARY KEY, micros INTEGER NOT NULL)"

    def __init__(self, path: Path, limit_usd: Decimal) -> None:
        super().__init__(path)
        self._limit = _to_micros(limit_usd)

    def reserve(self, amount_usd: Decimal) -> int:
        """Set money aside and return a reservation ID, or raise if the cap could be passed."""
        amount = _to_micros(amount_usd)
        with self._transaction() as connection:
            spent = _total(connection)
            if spent + amount > self._limit:
                raise BudgetExceededError(
                    f"Spent ${spent / _MICROS:.4f} of ${self._limit / _MICROS:.2f}. "
                    f"The next call could cost ${amount / _MICROS:.4f}."
                )
            cursor = connection.execute("INSERT INTO spend (micros) VALUES (?)", (amount,))
            return int(cursor.lastrowid or 0)

    def settle(self, reservation: int, actual_usd: Decimal) -> None:
        """Replace a reservation with the amount actually charged."""
        with self._transaction() as connection:
            connection.execute(
                "UPDATE spend SET micros = ? WHERE id = ?", (_to_micros(actual_usd), reservation)
            )

    def spent_usd(self) -> Decimal:
        """Return total spending, including open reservations."""
        with self._transaction() as connection:
            return _total(connection) / _MICROS


class ResponseCache(SQLiteStore):
    """Stores raw model answers so that repeated evaluations cost nothing."""

    schema = "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, body TEXT NOT NULL)"

    def get(self, key: str) -> str | None:
        """Return the stored answer, if there is one."""
        with self._transaction() as connection:
            row = connection.execute("SELECT body FROM responses WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def put(self, key: str, body: str) -> None:
        """Store an answer."""
        with self._transaction() as connection:
            connection.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, body))


def _total(connection: sqlite3.Connection) -> Decimal:
    return Decimal(connection.execute("SELECT COALESCE(SUM(micros), 0) FROM spend").fetchone()[0])


def _to_micros(amount_usd: Decimal) -> int:
    """Convert to millionths of a dollar, rounding up so that costs are never understated."""
    return int((amount_usd * _MICROS).to_integral_value(rounding="ROUND_CEILING"))
