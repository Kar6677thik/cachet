"""Background use cases that keep the registry's picture of the pool current."""

import asyncio
from collections.abc import Awaitable, Callable

import structlog

from cachet.application.ports import (
    Clock,
    HealthProbe,
    MetricsSource,
    ReplicaDiscovery,
    RouterTelemetry,
)
from cachet.application.prefix import PrefixPlanner
from cachet.application.registry import ReplicaRegistry
from cachet.domain.errors import DiscoveryError, MetricsUnavailableError
from cachet.domain.replica import Health, Replica

log = structlog.get_logger(__name__)


class ReplicaMonitor:
    """Runs health probes and metrics scrapes for every replica, concurrently and bounded.

    Each call is wrapped in its own timeout here, independent of the adapter, so one hung
    replica can never stall a round for the others.
    """

    def __init__(  # noqa: PLR0913 - constructor injection
        self,
        *,
        registry: ReplicaRegistry,
        probe: HealthProbe,
        metrics: MetricsSource | None,
        clock: Clock,
        telemetry: RouterTelemetry,
        probe_timeout_s: float,
        scrape_timeout_s: float,
        on_recovered: Callable[[str], None] | None = None,
    ) -> None:
        self._registry = registry
        self._probe = probe
        self._metrics = metrics
        self._clock = clock
        self._telemetry = telemetry
        self._probe_timeout_s = probe_timeout_s
        self._scrape_timeout_s = scrape_timeout_s
        self._on_recovered = on_recovered

    async def probe_all(self) -> None:
        """One health round over every known replica."""
        await asyncio.gather(*(self._probe_one(r) for r in self._registry.replicas()))

    async def scrape_all(self) -> None:
        """One metrics round over every known replica (no-op if metrics are disabled)."""
        if self._metrics is None:
            return
        await asyncio.gather(*(self._scrape_one(r) for r in self._registry.replicas()))

    async def _probe_one(self, replica: Replica) -> None:
        try:
            healthy = await asyncio.wait_for(self._probe.is_healthy(replica), self._probe_timeout_s)
        except TimeoutError:
            healthy = False
        before = self._registry.health(replica.id)
        after = self._registry.report_probe(replica.id, healthy=healthy)
        if after is not before:
            log.info("replica.health_changed", replica=replica.id, health=str(after))
            if after is Health.HEALTHY and self._on_recovered is not None:
                # a replica that was down has most likely restarted with an empty cache
                self._on_recovered(replica.id)
        self._telemetry.replica_health(replica.id, healthy=after is Health.HEALTHY)

    async def _scrape_one(self, replica: Replica) -> None:
        assert self._metrics is not None  # noqa: S101 - guarded by scrape_all
        ok = True
        try:
            sample = await asyncio.wait_for(self._metrics.scrape(replica), self._scrape_timeout_s)
        except (TimeoutError, MetricsUnavailableError):
            ok = False
        else:
            self._registry.update_metrics(replica.id, sample)
        self._telemetry.metrics_scraped(
            replica.id, ok=ok, age_s=self._registry.metrics_age(replica.id)
        )


class MembershipRefresher:
    """Keeps registry membership and prefix-index capacities in step with discovery."""

    def __init__(
        self, *, discovery: ReplicaDiscovery, registry: ReplicaRegistry, planner: PrefixPlanner
    ) -> None:
        self._discovery = discovery
        self._registry = registry
        self._planner = planner

    async def refresh(self) -> None:
        """One discovery round; on failure the previous membership stays (degraded mode)."""
        try:
            found = await self._discovery.list_replicas()
        except DiscoveryError as exc:
            log.warning("discovery.failed", reason=str(exc))
            return
        before = {r.id for r in self._registry.replicas()}
        self._registry.set_replicas(d.replica for d in found)
        self._planner.set_capacities({d.replica.id: d.cache_tokens for d in found})
        after = {d.replica.id for d in found}
        if before != after:
            log.info(
                "discovery.changed", added=sorted(after - before), removed=sorted(before - after)
            )


async def run_every(
    interval_s: float, action: Callable[[], Awaitable[None]], stop: asyncio.Event
) -> None:
    """Run ``action`` every ``interval_s`` until ``stop`` is set; errors are logged, not fatal."""
    while not stop.is_set():
        try:
            await action()
        except Exception:
            log.exception("background.action_failed")
        try:
            await asyncio.wait_for(stop.wait(), interval_s)
        except TimeoutError:
            continue
