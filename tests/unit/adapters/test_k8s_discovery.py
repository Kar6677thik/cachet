import httpx
import pytest

from cachet.adapters.k8s_discovery import KubernetesDiscovery, parse_endpoint_slices
from cachet.adapters.tokenizers import CharTokenizer
from cachet.application.monitoring import MembershipRefresher
from cachet.application.prefix import PrefixPlanner
from cachet.application.registry import ReplicaRegistry
from cachet.domain.errors import DiscoveryError
from cachet.domain.prefix import PrefixIndex
from tests.fakes import FakeClock, RecordingTelemetry


def slice_(
    name: str, port: int, ready: bool = True, annotations: dict[str, str] | None = None
) -> dict[str, object]:
    return {
        "metadata": {"name": f"s-{name}", "annotations": annotations or {}},
        "ports": [{"name": "http", "port": port}, {"name": "other", "port": 1}],
        "endpoints": [
            {"addresses": ["10.0.0.5"], "conditions": {"ready": ready},
             "targetRef": {"kind": "Pod", "name": name}},
        ],
    }  # fmt: skip


BODY = {
    "items": [
        slice_("p0", 9101, annotations={"cachet.dev/slots": "8", "cachet.dev/speed": "1.5"}),
        slice_("e0", 9102, ready=False),
        slice_("gpu0", 9100, annotations={"cachet.dev/cache-tokens": "5000"}),
        {"metadata": {}, "ports": [{"name": "metrics", "port": 9}], "endpoints": []},
    ]
}


def test_parses_ready_endpoints_with_annotations() -> None:
    found = parse_endpoint_slices(BODY, port_name="http", default_slots=4, default_cache_tokens=100)
    assert [d.replica.id for d in found] == ["gpu0", "p0"]
    gpu0, p0 = found
    assert gpu0.replica.base_url == "http://10.0.0.5:9100"
    assert (gpu0.replica.slots, gpu0.cache_tokens) == (4, 5000)
    assert (p0.replica.slots, p0.replica.speed, p0.cache_tokens) == (8, 1.5, 100)


def discovery(handler: httpx.MockTransport) -> KubernetesDiscovery:
    client = httpx.AsyncClient(transport=handler, base_url="https://api")
    return KubernetesDiscovery(client, namespace="ns", service="svc", port_name="http",
                               default_slots=4, default_cache_tokens=100)  # fmt: skip


async def test_lists_replicas_through_the_api_server() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/apis/discovery.k8s.io/v1/namespaces/ns/endpointslices"
        assert request.url.params["labelSelector"] == "kubernetes.io/service-name=svc"
        return httpx.Response(200, json=BODY)

    found = await discovery(httpx.MockTransport(handle)).list_replicas()
    assert len(found) == 2


async def test_api_errors_become_discovery_errors() -> None:
    d = discovery(httpx.MockTransport(lambda _r: httpx.Response(403, json={})))
    with pytest.raises(DiscoveryError):
        await d.list_replicas()


async def test_refresher_updates_membership_and_keeps_it_on_failure() -> None:
    clock = FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=1)
    planner = PrefixPlanner(tokenizer=CharTokenizer(), index=PrefixIndex(), block_size=4,
                            clock=clock, telemetry=RecordingTelemetry())  # fmt: skip
    responses = [httpx.Response(200, json=BODY), httpx.Response(500)]
    d = discovery(httpx.MockTransport(lambda _r: responses.pop(0)))
    refresher = MembershipRefresher(discovery=d, registry=registry, planner=planner)
    await refresher.refresh()
    assert [r.id for r in registry.replicas()] == ["gpu0", "p0"]
    await refresher.refresh()  # API down: membership unchanged
    assert [r.id for r in registry.replicas()] == ["gpu0", "p0"]
