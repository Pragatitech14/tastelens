"""Run systems over users and summarise their results."""

import asyncio
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tastelens.domain import EvalUser
from tastelens.evaluation.metrics import ndcg_at_k, recall_at_k
from tastelens.evaluation.stats import Estimate, bootstrap_mean
from tastelens.evaluation.systems import System, SystemOutput
from tastelens.llm.base import LLMResponseError

logger = logging.getLogger(__name__)

CUTOFF = 10


@dataclass(frozen=True, slots=True)
class UserScores:
    """Metrics for one user. Tail recall is None when no hidden game is in the tail."""

    recall: float
    ndcg: float
    tail_recall: float | None


@dataclass(frozen=True, slots=True)
class SystemResult:
    """Everything measured for one system."""

    name: str
    users: tuple[UserScores, ...]
    distinct_games: int
    failures: int
    counters: Mapping[str, int]

    @property
    def recall(self) -> Estimate:
        """Mean recall with its confidence interval."""
        return bootstrap_mean([user.recall for user in self.users])

    @property
    def ndcg(self) -> Estimate:
        """Mean NDCG with its confidence interval."""
        return bootstrap_mean([user.ndcg for user in self.users])

    @property
    def tail_recall(self) -> Estimate | None:
        """Mean recall of less popular hidden games, over users who have any."""
        values = [user.tail_recall for user in self.users if user.tail_recall is not None]
        return bootstrap_mean(values) if values else None

    def ndcg_gain_over(self, other: "SystemResult") -> Estimate:
        """Paired difference in NDCG on the same users."""
        pairs = zip(self.users, other.users, strict=True)
        return bootstrap_mean([mine.ndcg - theirs.ndcg for mine, theirs in pairs])

    def tail_gain_over(self, other: "SystemResult") -> Estimate | None:
        """Paired difference in tail recall, over users who have hidden tail games."""
        gains = [
            mine.tail_recall - theirs.tail_recall
            for mine, theirs in zip(self.users, other.users, strict=True)
            if mine.tail_recall is not None and theirs.tail_recall is not None
        ]
        return bootstrap_mean(gains) if gains else None


async def evaluate(
    name: str, system: System, users: Sequence[EvalUser], popular_ids: frozenset[str]
) -> SystemResult:
    """Evaluate one system.

    An unusable answer scores zero, so a system cannot look better by failing on hard users.
    Budget and connection errors stop the run, because they say nothing about quality.
    """
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(_run_user(system, user)) for user in users]
    outputs = [task.result() for task in tasks]
    counters: Counter[str] = Counter()
    for output in outputs:
        counters.update(output.counters if output else {})
    ranked = [output.ranked if output else [] for output in outputs]
    return SystemResult(
        name=name,
        users=tuple(
            score_user(r, user.held_out_ids, popular_ids)
            for r, user in zip(ranked, users, strict=True)
        ),
        distinct_games=len({game_id for r in ranked for game_id in r[:CUTOFF]}),
        failures=outputs.count(None),
        counters=dict(counters),
    )


def score_user(
    ranked: Sequence[str], held_out: Sequence[str], popular_ids: frozenset[str]
) -> UserScores:
    """Compute all metrics for one user's ranking."""
    tail = [game_id for game_id in held_out if game_id not in popular_ids]
    return UserScores(
        recall=recall_at_k(ranked, held_out, CUTOFF),
        ndcg=ndcg_at_k(ranked, held_out, CUTOFF),
        tail_recall=recall_at_k(ranked, tail, CUTOFF) if tail else None,
    )


async def _run_user(system: System, user: EvalUser) -> SystemOutput | None:
    try:
        return await system.run(user)
    except LLMResponseError as error:
        logger.warning("Unusable answer for user %s: %s", user.user_id, error)
        return None
