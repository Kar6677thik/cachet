import pytest

from cachet.application.registry import HealthThresholds, ReplicaRegistry
from cachet.domain.replica import Health, MetricsSample, Replica
from tests.fakes import FakeClock

R0, R1 = Replica("r0", "http://r0"), Replica("r1", "http://r1", slots=2)


def make(clock: FakeClock | None = None) -> tuple[ReplicaRegistry, FakeClock]:
    clock = clock or FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=0.6, thresholds=HealthThresholds(2, 2))
    registry.set_replicas([R0, R1])
    return registry, clock


def test_replicas_start_unroutable_until_first_successful_probe() -> None:
    registry, _ = make()
    assert registry.routable_views() == []
    assert not registry.is_ready()
    assert registry.report_probe("r0", healthy=True) is Health.HEALTHY
    assert [v.id for v in registry.routable_views()] == ["r0"]
    assert registry.is_ready()


def test_health_needs_consecutive_results_after_the_first_probe() -> None:
    registry, _ = make()
    registry.report_probe("r0", healthy=True)
    assert registry.report_probe("r0", healthy=False) is Health.HEALTHY
    assert registry.report_probe("r0", healthy=False) is Health.UNHEALTHY
    assert registry.report_probe("r0", healthy=True) is Health.UNHEALTHY
    assert registry.report_probe("r0", healthy=True) is Health.HEALTHY


def test_first_probe_failure_marks_unhealthy_immediately() -> None:
    registry, _ = make()
    assert registry.report_probe("r0", healthy=False) is Health.UNHEALTHY


def test_connect_failure_removes_replica_from_rotation_at_once() -> None:
    registry, _ = make()
    registry.report_probe("r0", healthy=True)
    registry.report_connect_failure("r0")
    assert registry.health("r0") is Health.UNHEALTHY
    assert registry.routable_views() == []


def test_inflight_is_counted_and_never_negative() -> None:
    registry, _ = make()
    registry.report_probe("r0", healthy=True)
    registry.acquire("r0")
    registry.acquire("r0")
    assert registry.routable_views()[0].inflight == 2
    registry.release("r0")
    registry.release("r0")
    registry.release("r0")
    assert registry.routable_views()[0].inflight == 0


def test_stale_metrics_are_hidden_from_policies() -> None:
    registry, clock = make()
    registry.report_probe("r0", healthy=True)
    registry.update_metrics("r0", MetricsSample(1, 2, 0.5, clock.monotonic()))
    assert registry.routable_views()[0].metrics is not None
    clock.advance(0.61)
    assert registry.routable_views()[0].metrics is None
    assert registry.metrics_age("r0") == 0.61


def test_membership_update_keeps_state_of_surviving_replicas() -> None:
    registry, _ = make()
    registry.report_probe("r0", healthy=True)
    registry.acquire("r0")
    registry.set_replicas([R0, Replica("r2", "http://r2")])
    assert [r.id for r in registry.replicas()] == ["r0", "r2"]
    assert registry.routable_views()[0].inflight == 1
    registry.release("r1")  # gone: ignored
    registry.update_metrics("r1", MetricsSample(0, 0, None, 0.0))  # gone: ignored
    assert registry.report_probe("r1", healthy=True) is Health.UNHEALTHY


def test_exclude_filters_views() -> None:
    registry, _ = make()
    registry.report_probe("r0", healthy=True)
    registry.report_probe("r1", healthy=True)
    assert [v.id for v in registry.routable_views(exclude={"r0"})] == ["r1"]


def test_duplicate_ids_are_rejected_without_changing_membership() -> None:
    registry, _ = make()
    with pytest.raises(ValueError, match="r0"):
        registry.set_replicas([R0, Replica("r0", "http://elsewhere")])
    assert registry.replicas() == [R0, R1]
