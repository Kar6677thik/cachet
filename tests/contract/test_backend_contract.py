"""Contract for ``Backend``, ``HealthProbe`` and ``MetricsSource`` implementations.

The real adapters run against the stub llama-server in-process; the fakes must behave the same.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import httpx
import pytest
from opentelemetry import trace

from cachet.adapters.httpx_backend import HttpHealthProbe, HttpxBackend
from cachet.adapters.llamacpp_metrics import LlamaCppMetricsSource
from cachet.application.ports import Backend, HealthProbe, MetricsSource, UpstreamRequest
from cachet.domain.errors import MetricsUnavailableError, UpstreamError
from cachet.domain.replica import Replica
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app
from tests.asgi import HostRoutingTransport
from tests.fakes import FakeBackend, FakeClock, FakeMetricsSource, FakeProbe, Script

UP = Replica("up", "http://up")
DOWN = Replica("down", "http://down")
CHAT = UpstreamRequest(
    "POST",
    "/v1/chat/completions",
    b'{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":3}',
    {"content-type": "application/json"},
)

type Adapters = tuple[Backend, HealthProbe, MetricsSource]
type Factory = Callable[[], AbstractAsyncContextManager[Adapters]]


@asynccontextmanager
async def real() -> AsyncIterator[Adapters]:
    transport = HostRoutingTransport({"up": create_stub_app(StubConfig(base_ttft_s=0))})
    async with httpx.AsyncClient(transport=transport) as client:
        yield (
            HttpxBackend(client, trace.NoOpTracer()),
            HttpHealthProbe(client),
            LlamaCppMetricsSource(client, FakeClock()),
        )


@asynccontextmanager
async def fake() -> AsyncIterator[Adapters]:
    backend = FakeBackend({"down": [Script(connect_error=True)] * 10})
    probe = FakeProbe({"down": False})
    metrics = FakeMetricsSource(FakeClock())
    metrics.samples["up"] = (0, 0, 0.0)
    yield backend, probe, metrics


IMPLEMENTATIONS: dict[str, Factory] = {
    "real": real,
    "fake": fake,
}


@pytest.fixture(params=sorted(IMPLEMENTATIONS))
def adapters(request: pytest.FixtureRequest) -> Factory:
    return IMPLEMENTATIONS[request.param]


async def test_backend_streams_a_successful_response(adapters: Factory) -> None:
    async with adapters() as (backend, _, _):
        response = await backend.open(UP, CHAT)
        try:
            assert response.status_code == 200
            body = b"".join([c async for c in response.aiter_bytes()])
        finally:
            await response.aclose()
            await response.aclose()
        assert body


async def test_backend_unreachable_replica_raises_connect_upstream_error(adapters: Factory) -> None:
    async with adapters() as (backend, _, _):
        with pytest.raises(UpstreamError) as info:
            await backend.open(DOWN, CHAT)
        assert info.value.connect
        assert info.value.replica_id == "down"


async def test_probe_reports_up_and_down(adapters: Factory) -> None:
    async with adapters() as (_, probe, _):
        assert await probe.is_healthy(UP)
        assert not await probe.is_healthy(DOWN)


async def test_metrics_scrape_and_failure(adapters: Factory) -> None:
    async with adapters() as (_, _, metrics):
        sample = await metrics.scrape(UP)
        assert sample.running >= 0
        assert sample.waiting >= 0
        with pytest.raises(MetricsUnavailableError):
            await metrics.scrape(DOWN)
