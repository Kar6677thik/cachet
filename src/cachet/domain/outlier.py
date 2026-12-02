"""Passive outlier detection: eject replicas whose requests keep failing.

Health probes only notice a replica that stops answering ``/health``. A replica can answer its
probe and still fail real requests (overloaded, wedged slots, a bad build). This detector
watches request outcomes and ejects such replicas for a while, with exponential backoff, and
never ejects more than a fraction of the pool so a global problem cannot empty it.
"""

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class OutlierPolicy:
    """Thresholds (design.md, section 9)."""

    consecutive_failures: int = 5
    error_rate: float = 0.5
    window_s: float = 10.0
    min_requests: int = 20
    base_ejection_s: float = 10.0
    max_ejection_s: float = 300.0
    max_ejected_fraction: float = 0.5


@dataclass(slots=True)
class _Stats:
    outcomes: deque[tuple[float, bool]] = field(default_factory=deque)
    streak: int = 0
    ejections: int = 0
    ejected_until: float = 0.0


class OutlierDetector:
    """Tracks request outcomes per replica; time is passed in, never read."""

    def __init__(self, policy: OutlierPolicy | None = None) -> None:
        self._policy = policy or OutlierPolicy()
        self._stats: dict[str, _Stats] = {}

    def set_replicas(self, replica_ids: set[str]) -> None:
        """Track exactly these replicas."""
        for gone in self._stats.keys() - replica_ids:
            del self._stats[gone]
        for rid in replica_ids - self._stats.keys():
            self._stats[rid] = _Stats()

    def is_ejected(self, replica_id: str, now: float) -> bool:
        """True while the replica serves an ejection."""
        stats = self._stats.get(replica_id)
        return stats is not None and now < stats.ejected_until

    def record(self, replica_id: str, *, ok: bool, now: float) -> bool:
        """Record one outcome; returns True if this outcome ejected the replica."""
        stats = self._stats.get(replica_id)
        if stats is None:
            return False
        p = self._policy
        stats.outcomes.append((now, ok))
        while stats.outcomes and stats.outcomes[0][0] < now - p.window_s:
            stats.outcomes.popleft()
        stats.streak = 0 if ok else stats.streak + 1
        if ok or self.is_ejected(replica_id, now):
            return False
        failures = sum(1 for _, good in stats.outcomes if not good)
        rate_tripped = (
            len(stats.outcomes) >= p.min_requests and failures / len(stats.outcomes) >= p.error_rate
        )
        if stats.streak < p.consecutive_failures and not rate_tripped:
            return False
        if self._ejected_count(now) + 1 > p.max_ejected_fraction * len(self._stats):
            return False
        duration = min(p.max_ejection_s, p.base_ejection_s * 2**stats.ejections)
        stats.ejections += 1
        stats.ejected_until = now + duration
        stats.streak = 0
        stats.outcomes.clear()
        return True

    def _ejected_count(self, now: float) -> int:
        return sum(1 for rid in self._stats if self.is_ejected(rid, now))
