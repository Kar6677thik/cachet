"""Replicas and the immutable views of their state that routing policies decide on."""

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class Replica:
    """One inference server.

    ``slots`` is its concurrent-sequence limit (``--parallel``) and ``speed`` its throughput
    relative to the other replicas (measured, default 1). Capacity-aware policies compare load
    against ``slots × speed``, so a fast replica is not "busier" than a slow one just because
    it holds more requests.
    """

    id: str
    base_url: str
    slots: int = 1
    speed: float = 1.0

    def __post_init__(self) -> None:
        if not self.id:
            msg = "replica id must be non-empty"
            raise ValueError(msg)
        if self.slots < 1:
            msg = f"replica {self.id}: slots must be >= 1, got {self.slots}"
            raise ValueError(msg)
        if self.speed <= 0:
            msg = f"replica {self.id}: speed must be > 0, got {self.speed}"
            raise ValueError(msg)

    @property
    def capacity(self) -> float:
        """Slots weighted by relative speed: the unit load is measured against."""
        return self.slots * self.speed


class Health(StrEnum):
    """Routability of a replica as seen by the router."""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    EJECTED = "ejected"


@dataclass(frozen=True, slots=True)
class MetricsSample:
    """One scrape of a replica's own load metrics. ``kv_usage`` is None if not exported."""

    running: int
    waiting: int
    kv_usage: float | None
    scraped_at: float

    def __post_init__(self) -> None:
        if self.running < 0 or self.waiting < 0:
            msg = "running and waiting must be >= 0"
            raise ValueError(msg)
        if self.kv_usage is not None and not 0.0 <= self.kv_usage <= 1.0:
            msg = f"kv_usage must be in [0, 1], got {self.kv_usage}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ReplicaView:
    """Snapshot of one routable replica, handed to a policy for a single decision.

    ``metrics`` is None when the replica's metrics are missing or stale; policies then fall
    back to ``inflight``, the router's own count of requests it has outstanding there.
    """

    replica: Replica
    inflight: int
    metrics: MetricsSample | None = None

    @property
    def id(self) -> str:
        """The replica id (shortcut)."""
        return self.replica.id

    @property
    def slots(self) -> int:
        """The replica's slot count (shortcut)."""
        return self.replica.slots

    @property
    def load(self) -> int:
        """Requests at the replica: its own running + waiting if fresh, else router in-flight.

        The max of both is used when metrics are fresh, because the scrape lags the router's
        own dispatches by up to one scrape interval.
        """
        if self.metrics is None:
            return self.inflight
        return max(self.metrics.running + self.metrics.waiting, self.inflight)

    @property
    def capacity(self) -> float:
        """The replica's capacity (shortcut)."""
        return self.replica.capacity

    @property
    def load_ratio(self) -> float:
        """Load per unit of capacity, the quantity capacity-aware policies compare."""
        return self.load / self.capacity
