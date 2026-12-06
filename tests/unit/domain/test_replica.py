import pytest

from cachet.domain.replica import MetricsSample, Replica, ReplicaView


def test_replica_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Replica("", "http://x")
    with pytest.raises(ValueError, match="slots"):
        Replica("r0", "http://x", slots=0)
    with pytest.raises(ValueError, match="speed"):
        Replica("r0", "http://x", speed=0)


def test_capacity_is_slots_times_speed() -> None:
    view = ReplicaView(Replica("r0", "http://x", slots=4, speed=1.5), inflight=3)
    assert view.capacity == 6.0
    assert view.load_ratio == 0.5


def test_metrics_sample_validates_ranges() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        MetricsSample(-1, 0, None, 0.0)
    with pytest.raises(ValueError, match="kv_usage"):
        MetricsSample(0, 0, 1.5, 0.0)


def test_load_uses_router_inflight_without_metrics() -> None:
    view = ReplicaView(Replica("r0", "http://x", slots=4), inflight=2)
    assert view.load == 2
    assert view.load_ratio == 0.5


def test_load_takes_the_larger_of_metrics_and_inflight() -> None:
    replica = Replica("r0", "http://x", slots=2)
    assert ReplicaView(replica, 1, MetricsSample(2, 3, 0.1, 0.0)).load == 5
    # the scrape lags dispatches: never under-count what the router itself just sent
    assert ReplicaView(replica, 7, MetricsSample(2, 3, 0.1, 0.0)).load == 7
