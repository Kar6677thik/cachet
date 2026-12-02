"""Fault-injection decorators for experiments (design.md, M4). Never enabled by default."""

from cachet.application.ports import Clock, MetricsSource
from cachet.domain.errors import MetricsUnavailableError
from cachet.domain.replica import MetricsSample, Replica


class FreezingMetricsSource:
    """Wraps a ``MetricsSource`` and stops returning samples ``after_s`` seconds after start.

    The registry keeps the last good sample, which then ages past the staleness limit: exactly
    what a hung exporter or a partitioned scrape path looks like to the router.
    """

    def __init__(self, inner: MetricsSource, clock: Clock, after_s: float) -> None:
        self._inner = inner
        self._clock = clock
        self._deadline = clock.monotonic() + after_s

    async def scrape(self, replica: Replica) -> MetricsSample:
        """Delegate until the deadline, then fail every scrape."""
        if self._clock.monotonic() >= self._deadline:
            msg = f"{replica.id}: metrics frozen by fault injection"
            raise MetricsUnavailableError(msg)
        return await self._inner.scrape(replica)
