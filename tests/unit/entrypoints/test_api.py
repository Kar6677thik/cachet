"""The whole router in-process: FastAPI app → use case → httpx adapter → stub replicas."""

import json
from collections.abc import AsyncIterator, Mapping

import httpx
import pytest
from starlette.types import ASGIApp

from cachet.bootstrap import build_container
from cachet.config import ReplicaConfig, RoutingConfig, Settings, TimeoutsConfig
from cachet.entrypoints.api import create_app
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app
from tests.asgi import HostRoutingTransport

CHAT = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4}


def settings(*ids: str) -> Settings:
    return Settings(
        replicas=[ReplicaConfig(id=i, url=f"http://{i}") for i in ids],
        timeouts=TimeoutsConfig(health_interval_s=60, scrape_interval_s=60),
    )


async def client_for(
    cfg: Settings, replicas: Mapping[str, ASGIApp]
) -> AsyncIterator[httpx.AsyncClient]:
    transport = HostRoutingTransport(replicas)
    app = create_app(lambda: build_container(cfg, transport=transport))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cachet") as c,
    ):
        yield c


@pytest.fixture
async def two_replicas() -> AsyncIterator[httpx.AsyncClient]:
    stub = StubConfig(base_ttft_s=0)
    apps = {"r0": create_stub_app(stub), "r1": create_stub_app(stub)}
    async for c in client_for(settings("r0", "r1"), apps):
        yield c


async def test_streaming_chat_is_passed_through_and_round_robined(
    two_replicas: httpx.AsyncClient,
) -> None:
    replicas = []
    for _ in range(4):
        response = await two_replicas.post("/v1/chat/completions", json={**CHAT, "stream": True})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.rstrip().endswith("data: [DONE]")
        assert response.headers["x-request-id"]
        replicas.append(response.headers["x-cachet-replica"])
    assert replicas == ["r0", "r1", "r0", "r1"]


async def test_non_streaming_completion_body_is_unmodified(two_replicas: httpx.AsyncClient) -> None:
    response = await two_replicas.post(
        "/v1/completions", json={"prompt": "abc", "max_tokens": 2}, headers={"x-request-id": "abc"}
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "abc"
    body = response.json()
    assert body["choices"][0]["text"] == "t0 t1 "
    assert body["usage"]["completion_tokens"] == 2


async def test_invalid_json_is_a_400_in_openai_shape(two_replicas: httpx.AsyncClient) -> None:
    response = await two_replicas.post("/v1/chat/completions", content=b"{nope")
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    response = await two_replicas.post("/v1/chat/completions", content=b"[1]")
    assert response.status_code == 400


async def test_health_ready_and_metrics_endpoints(two_replicas: httpx.AsyncClient) -> None:
    assert (await two_replicas.get("/healthz")).json() == {"status": "ok"}
    assert (await two_replicas.get("/readyz")).status_code == 200
    await two_replicas.post("/v1/chat/completions", json=CHAT)
    metrics = (await two_replicas.get("/metrics")).text
    assert (
        'cachet_requests_total{outcome="ok",policy="round_robin",replica="r0",status="200"} 1.0'
        in metrics
    )
    assert "cachet_route_decision_seconds_bucket" in metrics


async def test_dead_replica_is_never_chosen() -> None:
    apps = {"r1": create_stub_app(StubConfig(base_ttft_s=0))}  # r0 refuses connections
    async for client in client_for(settings("r0", "r1"), apps):
        for _ in range(3):
            response = await client.post("/v1/chat/completions", json=CHAT)
            assert response.headers["x-cachet-replica"] == "r1"


async def test_no_routable_replica_is_503_with_retry_after() -> None:
    async for client in client_for(settings("r0"), {}):
        assert (await client.get("/readyz")).status_code == 503
        response = await client.post("/v1/chat/completions", json=CHAT)
        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"
        assert json.loads(response.text)["error"]["type"] == "service_unavailable"


async def test_weighted_scorer_keeps_a_shared_prefix_on_one_replica() -> None:
    stub = StubConfig(base_ttft_s=0)
    apps = {i: create_stub_app(stub) for i in ("r0", "r1", "r2")}
    cfg = settings("r0", "r1", "r2").model_copy(
        update={"routing": RoutingConfig(policy="weighted_scorer", block_size=4)}
    )
    system = {"role": "system", "content": "You are a careful assistant. " * 20}
    async for client in client_for(cfg, apps):
        replicas = set()
        for i in range(6):
            body = {"messages": [system, {"role": "user", "content": f"question {i}"}]}
            response = await client.post("/v1/chat/completions", json=body)
            replicas.add(response.headers["x-cachet-replica"])
        assert len(replicas) == 1
        metrics = (await client.get("/metrics")).text
        assert "cachet_prefix_hit_ratio_estimated_count" in metrics
