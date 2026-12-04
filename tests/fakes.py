"""In-memory fakes for ports. Preferred over mocks: they behave, so tests assert outcomes."""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from cachet.application.ports import UpstreamRequest
from cachet.domain.errors import MetricsUnavailableError, UpstreamError
from cachet.domain.replica import MetricsSample, Replica


class FakeClock:
    """A ``Clock`` that only moves when a test advances it."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            msg = "a monotonic clock cannot go backwards"
            raise ValueError(msg)
        self._now += seconds


@dataclass
class Script:
    """What a ``FakeBackend`` replica does with one request.

    ``connect_error`` fails before headers; ``fail_after`` raises mid-body after that many
    chunks; ``hang_first`` never produces a first byte; ``hang_open`` never sends response
    headers; ``stall_after`` stops producing (without ending) after that many chunks.
    """

    status: int = 200
    chunks: Sequence[bytes] = (b"data: a\n\n", b"data: b\n\n")
    connect_error: bool = False
    fail_after: int | None = None
    hang_first: bool = False
    hang_open: bool = False
    stall_after: int | None = None
    headers: Mapping[str, str] = field(
        default_factory=lambda: {"content-type": "text/event-stream"}
    )


class FakeUpstreamResponse:
    def __init__(self, replica_id: str, script: Script) -> None:
        self._replica_id = replica_id
        self._script = script
        self.closed = False

    @property
    def status_code(self) -> int:
        return self._script.status

    @property
    def headers(self) -> Mapping[str, str]:
        return self._script.headers

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        if self._script.hang_first:
            await asyncio.Event().wait()
        for i, chunk in enumerate(self._script.chunks):
            if self._script.fail_after is not None and i >= self._script.fail_after:
                raise UpstreamError(self._replica_id, "read failed: reset")
            if self._script.stall_after is not None and i >= self._script.stall_after:
                await asyncio.Event().wait()
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class FakeBackend:
    """Scripted ``Backend``: per-replica queue of scripts, falling back to a default."""

    def __init__(self, scripts: Mapping[str, Sequence[Script]] | None = None) -> None:
        self._scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.calls: list[tuple[str, UpstreamRequest]] = []
        self.responses: list[FakeUpstreamResponse] = []

    async def open(self, replica: Replica, request: UpstreamRequest) -> FakeUpstreamResponse:
        self.calls.append((replica.id, request))
        queue = self._scripts.get(replica.id, [])
        script = queue.pop(0) if queue else Script()
        if script.hang_open:
            await asyncio.Event().wait()
        if script.connect_error:
            raise UpstreamError(replica.id, "connect failed: refused", connect=True)
        response = FakeUpstreamResponse(replica.id, script)
        self.responses.append(response)
        return response


@dataclass
class RecordingTelemetry:
    """``RouterTelemetry`` that keeps every event for assertions."""

    decisions: list[tuple[str, str]] = field(default_factory=list)
    finished: list[dict[str, Any]] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    health: dict[str, bool] = field(default_factory=dict)
    scrapes: list[tuple[str, bool]] = field(default_factory=list)
    planned: list[int] = field(default_factory=list)
    estimates: list[float] = field(default_factory=list)
    shed: list[tuple[str, str]] = field(default_factory=list)
    waits: list[tuple[str, float]] = field(default_factory=list)
    ejected: list[str] = field(default_factory=list)

    def route_decided(self, policy: str, replica_id: str, seconds: float) -> None:
        self.decisions.append((policy, replica_id))

    def request_finished(
        self,
        *,
        replica_id: str,
        outcome: str,
        status_code: int,
        ttft_s: float | None,
        e2e_s: float,
        chunks: int,
    ) -> None:
        self.finished.append(
            {
                "replica_id": replica_id,
                "outcome": outcome,
                "status_code": status_code,
                "ttft_s": ttft_s,
                "e2e_s": e2e_s,
                "chunks": chunks,
            }
        )

    def upstream_failed(self, replica_id: str, reason: str) -> None:
        self.failures.append((replica_id, reason))

    def replica_health(self, replica_id: str, *, healthy: bool) -> None:
        self.health[replica_id] = healthy

    def metrics_scraped(self, replica_id: str, *, ok: bool, age_s: float | None) -> None:
        self.scrapes.append((replica_id, ok))

    def prefix_planned(self, seconds: float, blocks: int) -> None:
        self.planned.append(blocks)

    def prefix_estimated(self, policy: str, ratio: float) -> None:
        self.estimates.append(ratio)

    def request_shed(self, reason: str, priority: str) -> None:
        self.shed.append((reason, priority))

    def queue_waited(self, priority: str, seconds: float) -> None:
        self.waits.append((priority, seconds))

    def replica_ejected(self, replica_id: str) -> None:
        self.ejected.append(replica_id)


class FakeProbe:
    """``HealthProbe`` with a settable answer per replica; ``hang`` never answers."""

    def __init__(self, healthy: Mapping[str, bool] | None = None) -> None:
        self.healthy = dict(healthy or {})
        self.hang: set[str] = set()

    async def is_healthy(self, replica: Replica) -> bool:
        if replica.id in self.hang:
            await asyncio.Event().wait()
        return self.healthy.get(replica.id, True)


class FakeMetricsSource:
    """``MetricsSource`` returning preset samples; missing replicas raise."""

    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.samples: dict[str, tuple[int, int, float | None]] = {}

    async def scrape(self, replica: Replica) -> MetricsSample:
        if replica.id not in self.samples:
            msg = f"{replica.id}: no metrics"
            raise MetricsUnavailableError(msg)
        running, waiting, kv = self.samples[replica.id]
        return MetricsSample(running, waiting, kv, self._clock.monotonic())
