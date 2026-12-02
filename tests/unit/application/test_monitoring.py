import asyncio

from cachet.application.monitoring import ReplicaMonitor, run_every
from cachet.application.registry import ReplicaRegistry
from cachet.domain.replica import Health, Replica
from tests.fakes import FakeClock, FakeMetricsSource, FakeProbe, RecordingTelemetry


def setup() -> tuple[ReplicaMonitor, ReplicaRegistry, FakeProbe, FakeMetricsSource, FakeClock]:
    clock = FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=0.6)
    registry.set_replicas([Replica("r0", "http://r0"), Replica("r1", "http://r1")])
    probe, metrics = FakeProbe(), FakeMetricsSource(clock)
    monitor = ReplicaMonitor(
        registry=registry,
        probe=probe,
        metrics=metrics,
        clock=clock,
        telemetry=RecordingTelemetry(),
        probe_timeout_s=0.02,
        scrape_timeout_s=0.02,
    )
    return monitor, registry, probe, metrics, clock


async def test_probe_round_marks_replicas_and_a_hung_probe_is_a_failure() -> None:
    monitor, registry, probe, _, _ = setup()
    probe.hang.add("r1")
    await monitor.probe_all()
    assert registry.health("r0") is Health.HEALTHY
    assert registry.health("r1") is Health.UNHEALTHY


async def test_scrape_stores_samples_and_tolerates_missing_metrics() -> None:
    monitor, registry, _, metrics, clock = setup()
    await monitor.probe_all()
    metrics.samples["r0"] = (2, 1, 0.25)
    await monitor.scrape_all()
    r0, r1 = registry.routable_views()
    assert r0.metrics is not None
    assert (r0.metrics.running, r0.metrics.waiting) == (2, 1)
    assert r1.metrics is None
    clock.advance(1.0)
    assert registry.routable_views()[0].metrics is None  # stale


async def test_scrape_is_a_noop_without_a_metrics_source() -> None:
    clock = FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=1)
    monitor = ReplicaMonitor(
        registry=registry, probe=FakeProbe(), metrics=None, clock=clock,
        telemetry=RecordingTelemetry(), probe_timeout_s=1, scrape_timeout_s=1,
    )  # fmt: skip
    await monitor.scrape_all()


async def test_run_every_survives_errors_and_stops_promptly() -> None:
    calls = 0
    stop = asyncio.Event()

    async def action() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            msg = "boom"
            raise RuntimeError(msg)
        if calls == 3:
            stop.set()

    await asyncio.wait_for(run_every(0.001, action, stop), timeout=1)
    assert calls == 3
