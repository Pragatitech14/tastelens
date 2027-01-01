"""A small in-memory rate limiter."""

import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Sliding-window limit per client. State is per process, so run a single worker."""

    def __init__(
        self, limit: int, window_seconds: float = 60, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}

    def allow(self, client: str) -> bool:
        """Record a call and return whether it is within the limit."""
        now = self._clock()
        self._drop_expired(now)
        calls = self._calls.setdefault(client, deque())
        if len(calls) >= self._limit:
            return False
        calls.append(now)
        return True

    def _drop_expired(self, now: float) -> None:
        for client in list(self._calls):
            calls = self._calls[client]
            while calls and now - calls[0] >= self._window:
                calls.popleft()
            if not calls:
                del self._calls[client]
