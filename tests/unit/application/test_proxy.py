import asyncio
import random

import pytest

from cachet.application.proxy import CompletionRequest, ProxyCompletion, ProxyLimits
from cachet.application.registry import ReplicaRegistry
from cachet.domain.errors import NoReplicaAvailableError, UpstreamError
from cachet.domain.replica import Health, Replica
from cachet.domain.routing import RoundRobinPolicy
from tests.fakes import FakeBackend, FakeClock, RecordingTelemetry, Script

REPLICAS = [Replica("r0", "http://r0"), Replica("r1", "http://r1")]
NO_BACKOFF = ProxyLimits(retry_backoff_s=(0.0, 0.0), first_byte_timeout_s=0.05)


def setup(
    backend: FakeBackend,
    *,
    healthy: tuple[str, ...] = ("r0", "r1"),
    limits: ProxyLimits = NO_BACKOFF,
) -> tuple[ProxyCompletion, ReplicaRegistry, RecordingTelemetry, list[str]]:
    clock = FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=1.0)
    registry.set_replicas(REPLICAS)
    for rid in healthy:
        registry.report_probe(rid, healthy=True)
    telemetry = RecordingTelemetry()
    first_bytes: list[str] = []
    proxy = ProxyCompletion(
        registry=registry,
        policy=RoundRobinPolicy(),
        backend=backend,
        clock=clock,
        telemetry=telemetry,
        rng=random.Random(0),
        limits=limits,
        on_first_byte=lambda rid, _req: first_bytes.append(rid),
    )
    return proxy, registry, telemetry, first_bytes


def request() -> CompletionRequest:
    return CompletionRequest("/v1/chat/completions", b"{}", "req-1", received_at=0.0)


async def drain(proxy: ProxyCompletion) -> tuple[str, bytes]:
    session = await proxy.start(request())
    body = b"".join([chunk async for chunk in session.body()])
    return session.replica_id, body


async def test_streams_the_replica_body_and_releases_the_slot() -> None:
    proxy, registry, telemetry, first_bytes = setup(FakeBackend())
    replica_id, body = await drain(proxy)
    assert (replica_id, body) == ("r0", b"data: a\n\ndata: b\n\n")
    assert all(v.inflight == 0 for v in registry.routable_views())
    assert telemetry.finished[0]["outcome"] == "ok"
    assert telemetry.finished[0]["chunks"] == 2
    assert first_bytes == ["r0"]


async def test_connect_failure_retries_on_another_replica_and_ejects_the_dead_one() -> None:
    backend = FakeBackend({"r0": [Script(connect_error=True)]})
    proxy, registry, telemetry, _ = setup(backend)
    replica_id, _ = await drain(proxy)
    assert replica_id == "r1"
    assert [c[0] for c in backend.calls] == ["r0", "r1"]
    assert registry.health("r0") is Health.UNHEALTHY
    assert telemetry.failures == [("r0", "connect failed: refused")]


async def test_server_error_before_first_byte_is_retried() -> None:
    backend = FakeBackend({"r0": [Script(status=503)]})
    proxy, registry, _, _ = setup(backend)
    replica_id, _ = await drain(proxy)
    assert replica_id == "r1"
    assert backend.responses[0].closed
    assert registry.health("r0") is Health.HEALTHY  # an HTTP error is not a dead replica


async def test_retry_budget_exhausted_raises_the_last_upstream_error() -> None:
    backend = FakeBackend({"r0": [Script(status=500)], "r1": [Script(status=502)]})
    proxy, registry, _, _ = setup(backend)
    with pytest.raises(UpstreamError, match="status 502"):
        await proxy.start(request())
    assert all(v.inflight == 0 for v in registry.routable_views())


async def test_no_retry_when_budget_is_zero() -> None:
    backend = FakeBackend({"r0": [Script(connect_error=True)]})
    proxy, _, _, _ = setup(backend, limits=ProxyLimits(max_retries=0))
    with pytest.raises(UpstreamError):
        await proxy.start(request())
    assert len(backend.calls) == 1


async def test_empty_pool_raises_no_replica() -> None:
    proxy, _, _, _ = setup(FakeBackend(), healthy=())
    with pytest.raises(NoReplicaAvailableError):
        await proxy.start(request())


async def test_first_byte_timeout_is_a_retryable_timeout() -> None:
    backend = FakeBackend({"r0": [Script(hang_first=True)]})
    proxy, _, telemetry, _ = setup(backend)
    replica_id, _ = await drain(proxy)
    assert replica_id == "r1"
    assert telemetry.failures == [("r0", "first-byte timeout")]


async def test_failure_after_first_byte_ends_the_stream_without_retry() -> None:
    backend = FakeBackend({"r0": [Script(chunks=(b"a", b"b", b"c"), fail_after=1)]})
    proxy, registry, telemetry, _ = setup(backend)
    replica_id, body = await drain(proxy)
    assert (replica_id, body) == ("r0", b"a")
    assert len(backend.calls) == 1
    assert telemetry.finished[0]["outcome"] == "upstream_error"
    assert all(v.inflight == 0 for v in registry.routable_views())


async def test_client_disconnect_is_recorded_and_slot_released() -> None:
    proxy, registry, telemetry, _ = setup(FakeBackend())
    session = await proxy.start(request())
    assert registry.routable_views()[0].inflight == 1
    await session.aclose()  # the client went away before reading anything
    await session.aclose()  # idempotent
    assert registry.routable_views()[0].inflight == 0
    assert [f["outcome"] for f in telemetry.finished] == ["client_disconnect"]


async def test_client_error_is_passed_through_and_not_indexed() -> None:
    backend = FakeBackend({"r0": [Script(status=400, chunks=(b'{"error":1}',))]})
    proxy, _, _, first_bytes = setup(backend)
    session = await proxy.start(request())
    assert session.status_code == 400
    assert b"".join([c async for c in session.body()]) == b'{"error":1}'
    assert first_bytes == []


async def test_empty_body_is_handled() -> None:
    proxy, _, telemetry, _ = setup(FakeBackend({"r0": [Script(chunks=())]}))
    _, body = await drain(proxy)
    assert body == b""
    assert telemetry.finished[0]["chunks"] == 0


async def test_first_byte_timeout_also_covers_the_response_headers() -> None:
    backend = FakeBackend({"r0": [Script(hang_open=True)]})
    proxy, registry, telemetry, _ = setup(backend)
    replica_id, _ = await drain(proxy)
    assert replica_id == "r1"
    assert telemetry.failures == [("r0", "first-byte timeout")]
    assert all(v.inflight == 0 for v in registry.routable_views())


async def test_total_deadline_bounds_a_stalled_stream() -> None:
    backend = FakeBackend({"r0": [Script(chunks=(b"a", b"b"), stall_after=1)]})
    limits = ProxyLimits(retry_backoff_s=(0.0, 0.0), first_byte_timeout_s=0.05,
                         total_timeout_s=0.05)  # fmt: skip
    proxy, registry, telemetry, _ = setup(backend, limits=limits)
    replica_id, body = await drain(proxy)
    assert (replica_id, body) == ("r0", b"a")
    assert telemetry.finished[0]["outcome"] == "timeout"
    assert all(v.inflight == 0 for v in registry.routable_views())


async def test_cancelled_dispatch_releases_the_replica_slot() -> None:
    backend = FakeBackend({"r0": [Script(hang_first=True)]})
    limits = ProxyLimits(retry_backoff_s=(0.0, 0.0), first_byte_timeout_s=60.0)
    proxy, registry, _, _ = setup(backend, limits=limits)
    task = asyncio.create_task(proxy.start(request()))
    await asyncio.sleep(0.01)  # let it reach the hanging first-byte wait
    assert registry.routable_views()[0].inflight == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(v.inflight == 0 for v in registry.routable_views())
    assert backend.responses[0].closed


async def test_no_retry_once_the_total_budget_is_spent() -> None:
    backend = FakeBackend({"r0": [Script(status=503)]})
    limits = ProxyLimits(retry_backoff_s=(1.0, 1.0), total_timeout_s=0.5)
    proxy, _, _, _ = setup(backend, limits=limits)
    with pytest.raises(UpstreamError, match="status 503"):
        await proxy.start(request())
    assert [c[0] for c in backend.calls] == ["r0"]
