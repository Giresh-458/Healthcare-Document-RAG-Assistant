"""In-process sliding-window rate limiting.

The API's normal caller is the Streamlit server, so every user arrives from the
same IP. Limits are therefore applied per session ID (one per browser session)
plus a global ceiling across all sessions, which caps total provider spend.

State lives in memory: it is per process and resets on restart. Run a single
API process (as run.py and the Docker image do) or put a shared limiter (e.g.
at a reverse proxy) in front of multiple replicas.
"""
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

_MAX_TRACKED_KEYS = 10_000
_WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, scope: str, key: str, limit_per_minute: int, now: Optional[float] = None) -> Optional[int]:
        """Record a hit. Return None if allowed, else seconds until a slot frees up.

        A limit of 0 or less disables the check.
        """
        if limit_per_minute <= 0:
            return None
        now = time.monotonic() if now is None else now
        cutoff = now - _WINDOW_SECONDS
        with self._lock:
            bucket = self._hits.get((scope, key))
            if bucket is None:
                if len(self._hits) >= _MAX_TRACKED_KEYS:
                    self._evict_idle(cutoff)
                bucket = self._hits.setdefault((scope, key), deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit_per_minute:
                return max(1, int(bucket[0] + _WINDOW_SECONDS - now) + 1)
            bucket.append(now)
            return None

    def check_session_and_global(
        self, scope: str, session_key: str, per_session: int, global_limit: int
    ) -> Optional[int]:
        """Apply a per-session limit, then the global limit. None if allowed."""
        retry_after = self.check(scope, f"session:{session_key}", per_session)
        if retry_after is None:
            retry_after = self.check(scope, "global", global_limit)
        return retry_after

    def _evict_idle(self, cutoff: float) -> None:
        idle = [k for k, b in self._hits.items() if not b or b[-1] <= cutoff]
        for k in idle:
            del self._hits[k]
        if len(self._hits) >= _MAX_TRACKED_KEYS:
            # Still full of active keys: drop the oldest-touched half.
            ordered = sorted(self._hits.items(), key=lambda item: item[1][-1] if item[1] else 0.0)
            for k, _ in ordered[: len(ordered) // 2]:
                del self._hits[k]


limiter = RateLimiter()
