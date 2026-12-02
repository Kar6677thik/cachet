"""Ports: the interfaces use cases depend on. Adapters implement them.

Each port is added with its first use case; the planned set is in docs/design.md (section 5).
Every implementation, fakes included, passes the matching suite in ``tests/contract/``.
"""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cachet.domain.replica import MetricsSample, Replica


class Clock(Protocol):
    """Monotonic time source, injected so tests control time instead of sleeping."""

    def monotonic(self) -> float:
        """Seconds from an arbitrary fixed origin; never goes backwards."""
        ...


@dataclass(frozen=True, slots=True)
class UpstreamRequest:
    """A request to forward verbatim to one replica."""

    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


class UpstreamResponse(Protocol):
    """A replica's response whose body is still streaming."""

    @property
    def status_code(self) -> int:
        """HTTP status sent by the replica."""
        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """End-to-end response headers (hop-by-hop headers already removed)."""
        ...

    def aiter_bytes(self) -> AsyncIterator[bytes]:
        """Body chunks as they arrive. Raises ``UpstreamError`` on transport failure."""
        ...

    async def aclose(self) -> None:
        """Release the connection; safe to call more than once."""
        ...


class Backend(Protocol):
    """Sends requests to replicas. Raises ``UpstreamError`` if no response headers arrive."""

    async def open(self, replica: Replica, request: UpstreamRequest) -> UpstreamResponse:
        """Send ``request`` to ``replica`` and return once response headers are in."""
        ...


@dataclass(frozen=True, slots=True)
class DiscoveredReplica:
    """A replica plus the cache size the prefix index should assume for it."""

    replica: Replica
    cache_tokens: int


class ReplicaDiscovery(Protocol):
    """Lists the replicas that currently exist. Raises ``DiscoveryError`` on failure."""

    async def list_replicas(self) -> list[DiscoveredReplica]:
        """Current replicas, in a stable order."""
        ...


class HealthProbe(Protocol):
    """Active liveness check of one replica."""

    async def is_healthy(self, replica: Replica) -> bool:
        """True if the replica answers its health endpoint with success."""
        ...


class MetricsSource(Protocol):
    """Reads a replica's own load metrics. Raises ``MetricsUnavailableError`` on failure."""

    async def scrape(self, replica: Replica) -> MetricsSample:
        """Fetch and parse one metrics sample."""
        ...


class Tokenizer(Protocol):
    """Turns a request body into the token ids the model will prefill.

    Raises ``TokenizationError`` for bodies it cannot render.
    """

    def prompt_tokens(self, path: str, payload: Mapping[str, Any]) -> Sequence[int]:
        """Token ids of the prompt (chat template applied for chat requests)."""
        ...


class RouterTelemetry(Protocol):
    """Where use cases report what happened. Prometheus in production, a recorder in tests."""

    def route_decided(self, policy: str, replica_id: str, seconds: float) -> None:
        """A policy chose ``replica_id`` in ``seconds``."""
        ...

    def request_finished(  # noqa: PLR0913 - one event, many facets
        self,
        *,
        replica_id: str,
        outcome: str,
        status_code: int,
        ttft_s: float | None,
        e2e_s: float,
        chunks: int,
    ) -> None:
        """A proxied request ended (``outcome``: ok, upstream_error, client_disconnect)."""
        ...

    def upstream_failed(self, replica_id: str, reason: str) -> None:
        """A replica failed before the first byte (the request may be retried elsewhere)."""
        ...

    def replica_health(self, replica_id: str, *, healthy: bool) -> None:
        """Health state of a replica after a probe round."""
        ...

    def metrics_scraped(self, replica_id: str, *, ok: bool, age_s: float | None) -> None:
        """Outcome of one metrics scrape and the age of the freshest sample held."""
        ...

    def prefix_planned(self, seconds: float, blocks: int) -> None:
        """Tokenizing and matching a request took ``seconds`` and gave ``blocks`` blocks."""
        ...

    def prefix_estimated(self, policy: str, ratio: float) -> None:
        """The chosen replica is believed to hold ``ratio`` of the request's prefix blocks."""
        ...

    def request_shed(self, reason: str, priority: str) -> None:
        """Admission control rejected a request."""
        ...

    def queue_waited(self, priority: str, seconds: float) -> None:
        """An admitted request waited ``seconds`` in the admission queue."""
        ...

    def replica_ejected(self, replica_id: str) -> None:
        """Outlier detection ejected a replica."""
        ...
