"""Proxy + registry + outlier detection + admission working together."""

import asyncio
import contextlib
import random

import httpx
import pytest

from cachet.adapters.faults import FreezingMetricsSource
from cachet.application.admission import AdmissionController, AdmissionLimits
from cachet.application.proxy import CompletionRequest, ProxyCompletion, ProxyLimits
from cachet.application.registry import ReplicaRegistry
from cachet.bootstrap import build_container
from cachet.config import AdmissionConfig, ReplicaConfig, Settings, TimeoutsConfig
from cachet.domain.errors import MetricsUnavailableError, UpstreamError
from cachet.domain.outlier import OutlierDetector, OutlierPolicy
from cachet.domain.replica import Health, Replica
from cachet.domain.routing import RoundRobinPolicy
from cachet.entrypoints.api import create_app
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app
from tests.asgi import HostRoutingTransport
from tests.fakes import FakeBackend, FakeClock, FakeMetricsSource, RecordingTelemetry, Script

REQ = CompletionRequest("/v1/chat/completions", b"{}", "r", received_at=0.0)


def setup(
    backend: FakeBackend, admission: AdmissionController | None = None
) -> tuple[ProxyCompletion, ReplicaRegistry, RecordingTelemetry]:
    clock = FakeClock()
    outliers = OutlierDetector(OutlierPolicy(consecutive_failures=2, max_ejected_fraction=1.0))
    registry = ReplicaRegistry(clock, staleness_s=1, outliers=outliers)
    registry.set_replicas([Replica("a", "http://a"), Replica("b", "http://b")])
    registry.report_probe("a", healthy=True)
    registry.report_probe("b", healthy=True)
    telemetry = RecordingTelemetry()
    proxy = ProxyCompletion(
        registry=registry, policy=RoundRobinPolicy(), backend=backend, clock=clock,
        telemetry=telemetry, rng=random.Random(0),
        limits=ProxyLimits(retry_backoff_s=(0, 0), max_retries=0), admission=admission,
    )  # fmt: skip
    return proxy, registry, telemetry


async def run(proxy: ProxyCompletion) -> None:
    session = await proxy.start(REQ)
    async for _ in session.body():
        pass


async def test_a_replica_failing_real_requests_is_ejected() -> None:
    backend = FakeBackend({"a": [Script(status=500)] * 5})
    proxy, registry, telemetry = setup(backend)
    for _ in range(4):
        with contextlib.suppress(UpstreamError):
            await run(proxy)
    assert registry.health("a") is Health.EJECTED
    assert telemetry.ejected == ["a"]
    assert [v.id for v in registry.routable_views()] == ["b"]
    assert registry.total_capacity() == 1.0


async def test_midstream_failures_count_towards_ejection() -> None:
    backend = FakeBackend({"a": [Script(fail_after=1)] * 2})
    proxy, registry, _ = setup(backend)
    for _ in range(4):
        await run(proxy)
    assert registry.health("a") is Health.EJECTED


async def test_admission_slot_is_released_after_success_and_failure() -> None:
    telemetry, clock = RecordingTelemetry(), FakeClock()
    admission = AdmissionController(
        limits=AdmissionLimits(oversubscription=1.0), capacity=lambda: 4, clock=clock,
        telemetry=telemetry,
    )  # fmt: skip
    backend = FakeBackend({"a": [Script(connect_error=True)]})
    proxy, _, _ = setup(backend, admission)
    with pytest.raises(UpstreamError):
        await run(proxy)
    await run(proxy)
    assert admission.inflight == 0


async def test_frozen_metrics_source_fails_after_its_deadline() -> None:
    clock = FakeClock()
    inner = FakeMetricsSource(clock)
    inner.samples["a"] = (1, 0, None)
    frozen = FreezingMetricsSource(inner, clock, after_s=5)
    assert (await frozen.scrape(Replica("a", "http://a"))).running == 1
    clock.advance(5)
    with pytest.raises(MetricsUnavailableError, match="frozen"):
        await frozen.scrape(Replica("a", "http://a"))


async def test_overload_returns_429_with_retry_after() -> None:
    cfg = Settings(
        replicas=[ReplicaConfig(id="r0", url="http://r0", slots=1)],
        timeouts=TimeoutsConfig(health_interval_s=60, scrape_interval_s=60),
        admission=AdmissionConfig(enabled=True, max_queue=1, max_wait_s=0.05, oversubscription=1.0),
    )
    replica = create_stub_app(StubConfig(base_ttft_s=0.3, slots=1))
    app = create_app(lambda: build_container(cfg, transport=HostRoutingTransport({"r0": replica})))
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://c") as client,
    ):
        responses = await asyncio.gather(
            *(client.post("/v1/chat/completions", json=body) for _ in range(3))
        )
    codes = sorted(r.status_code for r in responses)
    assert codes[0] == 200
    shed = [r for r in responses if r.status_code == 429]
    assert shed
    assert all(int(r.headers["retry-after"]) >= 1 for r in shed)
    assert shed[0].json()["error"]["type"] == "rate_limit_exceeded"
