"""``ReplicaDiscovery`` from Kubernetes EndpointSlices, via the API server's REST interface.

Uses the pod's service-account token and CA bundle (in-cluster). Only *ready* endpoints become
replicas. Per-replica slots and cache size come from annotations on the EndpointSlice, since
Kubernetes has no notion of LLM slots:

* ``cachet.dev/slots`` (default from config)
* ``cachet.dev/cache-tokens`` (default from config)
* ``cachet.dev/speed`` (default 1.0)
"""

import ssl
from pathlib import Path
from typing import Any

import httpx

from cachet.application.ports import DiscoveredReplica
from cachet.domain.errors import DiscoveryError
from cachet.domain.replica import Replica

SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
API = "https://kubernetes.default.svc"


def parse_endpoint_slices(
    body: dict[str, Any], *, port_name: str, default_slots: int, default_cache_tokens: int
) -> list[DiscoveredReplica]:
    """Ready endpoints of every slice in an EndpointSliceList, as replicas."""
    found: dict[str, DiscoveredReplica] = {}
    for item in body.get("items", []):
        annotations = item.get("metadata", {}).get("annotations", {}) or {}
        slots = int(annotations.get("cachet.dev/slots", default_slots))
        cache_tokens = int(annotations.get("cachet.dev/cache-tokens", default_cache_tokens))
        speed = float(annotations.get("cachet.dev/speed", 1.0))
        ports = [p for p in item.get("ports") or [] if p.get("name", "") == port_name]
        if not ports:
            continue
        port = int(ports[0]["port"])
        for endpoint in item.get("endpoints") or []:
            if not (endpoint.get("conditions") or {}).get("ready", False):
                continue
            name = (endpoint.get("targetRef") or {}).get("name")
            for address in endpoint.get("addresses") or []:
                rid = name or f"{address}:{port}"
                found[rid] = DiscoveredReplica(
                    Replica(rid, f"http://{address}:{port}", slots, speed), cache_tokens
                )
    return [found[k] for k in sorted(found)]


class KubernetesDiscovery:
    """Lists the EndpointSlices of one Service."""

    def __init__(  # noqa: PLR0913 - discovery settings
        self,
        client: httpx.AsyncClient,
        *,
        namespace: str,
        service: str,
        port_name: str,
        default_slots: int,
        default_cache_tokens: int,
    ) -> None:
        self._client = client
        self._path = (
            f"/apis/discovery.k8s.io/v1/namespaces/{namespace}/endpointslices"
            f"?labelSelector=kubernetes.io/service-name%3D{service}"
        )
        self._port_name = port_name
        self._default_slots = default_slots
        self._default_cache_tokens = default_cache_tokens

    @staticmethod
    def in_cluster_client(timeout_s: float) -> httpx.AsyncClient:
        """Httpx client authenticated with the pod's service account."""
        token = (SA_DIR / "token").read_text(encoding="utf-8").strip()
        context = ssl.create_default_context(cafile=str(SA_DIR / "ca.crt"))
        return httpx.AsyncClient(
            base_url=API,
            verify=context,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {token}"},
        )

    async def list_replicas(self) -> list[DiscoveredReplica]:
        """Current ready replicas; raises ``DiscoveryError`` on any failure."""
        try:
            response = await self._client.get(self._path)
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            msg = f"endpointslice list failed: {exc!r}"
            raise DiscoveryError(msg) from exc
        return parse_endpoint_slices(
            body,
            port_name=self._port_name,
            default_slots=self._default_slots,
            default_cache_tokens=self._default_cache_tokens,
        )
