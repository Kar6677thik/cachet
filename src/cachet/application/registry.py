"""The router's view of the replica pool: membership, health, in-flight counts, metrics."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass

from cachet.application.ports import Clock
from cachet.domain.outlier import OutlierDetector
from cachet.domain.replica import Health, MetricsSample, Replica, ReplicaView


@dataclass(frozen=True, slots=True)
class HealthThresholds:
    """Consecutive probe results needed to flip state; avoids flapping on one lost probe."""

    unhealthy_after: int = 2
    healthy_after: int = 2


@dataclass(slots=True)
class _Entry:
    replica: Replica
    health: Health = Health.UNHEALTHY
    probed: bool = False
    ok_streak: int = 0
    fail_streak: int = 0
    inflight: int = 0
    metrics: MetricsSample | None = None


class ReplicaRegistry:
    """Single owner of mutable per-replica state.

    Only touched from the event loop thread, so it needs no locks. Replicas start unhealthy:
    nothing is routed to a replica until a probe has seen it answer.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        staleness_s: float,
        thresholds: HealthThresholds | None = None,
        outliers: OutlierDetector | None = None,
    ) -> None:
        self._clock = clock
        self._staleness_s = staleness_s
        self._thresholds = thresholds or HealthThresholds()
        self._outliers = outliers
        self._entries: dict[str, _Entry] = {}

    # ------------------------------------------------------------------ membership
    def set_replicas(self, replicas: Iterable[Replica]) -> None:
        """Replace membership, keeping state of replicas that stay (discovery refresh).

        Raises ``ValueError`` on duplicate ids, before changing anything: silently keeping
        one of them would leave the other endpoint without probes or traffic.
        """
        replicas = list(replicas)
        incoming = {r.id: r for r in replicas}
        if len(incoming) != len(replicas):
            ids = [r.id for r in replicas]
            msg = f"duplicate replica ids: {sorted({i for i in ids if ids.count(i) > 1})}"
            raise ValueError(msg)
        for gone in self._entries.keys() - incoming.keys():
            del self._entries[gone]
        for rid, replica in incoming.items():
            entry = self._entries.get(rid)
            if entry is None:
                self._entries[rid] = _Entry(replica)
            else:
                entry.replica = replica
        if self._outliers is not None:
            self._outliers.set_replicas(set(incoming))

    def replicas(self) -> list[Replica]:
        """All known replicas, in id order."""
        return [self._entries[rid].replica for rid in sorted(self._entries)]

    def health(self, replica_id: str) -> Health:
        """Current health of one replica (EJECTED while serving an outlier ejection)."""
        entry = self._entries[replica_id]
        if entry.health is Health.HEALTHY and self._is_ejected(replica_id):
            return Health.EJECTED
        return entry.health

    def _is_ejected(self, replica_id: str) -> bool:
        return self._outliers is not None and self._outliers.is_ejected(
            replica_id, self._clock.monotonic()
        )

    def report_outcome(self, replica_id: str, *, ok: bool) -> bool:
        """Feed a request outcome to outlier detection; True if it ejected the replica."""
        if self._outliers is None or replica_id not in self._entries:
            return False
        return self._outliers.record(replica_id, ok=ok, now=self._clock.monotonic())

    # ------------------------------------------------------------------ health
    def report_probe(self, replica_id: str, *, healthy: bool) -> Health:
        """Apply one active probe result; returns the resulting health."""
        entry = self._entries.get(replica_id)
        if entry is None:
            return Health.UNHEALTHY
        first = not entry.probed
        entry.probed = True
        if healthy:
            entry.ok_streak += 1
            entry.fail_streak = 0
            if entry.health is Health.UNHEALTHY and (
                first or entry.ok_streak >= self._thresholds.healthy_after
            ):
                entry.health = Health.HEALTHY
        else:
            entry.fail_streak += 1
            entry.ok_streak = 0
            if entry.health is Health.HEALTHY and (
                first or entry.fail_streak >= self._thresholds.unhealthy_after
            ):
                entry.health = Health.UNHEALTHY
        return entry.health

    def report_connect_failure(self, replica_id: str) -> None:
        """A request could not reach the replica at all: stop routing to it immediately."""
        entry = self._entries.get(replica_id)
        if entry is not None and entry.health is Health.HEALTHY:
            entry.health = Health.UNHEALTHY
            entry.ok_streak = 0

    # ------------------------------------------------------------------ load
    def acquire(self, replica_id: str) -> None:
        """Count a request dispatched to the replica."""
        self._entries[replica_id].inflight += 1

    def release(self, replica_id: str) -> None:
        """Count a request finished at the replica (no-op if it left the pool meanwhile)."""
        entry = self._entries.get(replica_id)
        if entry is not None and entry.inflight > 0:
            entry.inflight -= 1

    def update_metrics(self, replica_id: str, sample: MetricsSample) -> None:
        """Store a fresh metrics sample."""
        entry = self._entries.get(replica_id)
        if entry is not None:
            entry.metrics = sample

    def metrics_age(self, replica_id: str) -> float | None:
        """Seconds since the replica's last good scrape, or None if never scraped."""
        entry = self._entries.get(replica_id)
        if entry is None or entry.metrics is None:
            return None
        return self._clock.monotonic() - entry.metrics.scraped_at

    # ------------------------------------------------------------------ views
    def routable_views(self, exclude: Collection[str] = ()) -> list[ReplicaView]:
        """Healthy replicas as immutable views; stale metrics are hidden (degraded mode)."""
        views = []
        for rid in sorted(self._entries):
            entry = self._entries[rid]
            if entry.health is not Health.HEALTHY or rid in exclude or self._is_ejected(rid):
                continue
            age = self.metrics_age(rid)
            fresh = entry.metrics if age is not None and age <= self._staleness_s else None
            views.append(ReplicaView(entry.replica, entry.inflight, fresh))
        return views

    def is_ready(self) -> bool:
        """True if at least one replica can take traffic."""
        return bool(self.routable_views())

    def total_capacity(self) -> float:
        """Sum of slots of routable replicas: what admission control may dispatch into."""
        return float(sum(v.slots for v in self.routable_views()))
