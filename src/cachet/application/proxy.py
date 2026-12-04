"""ProxyCompletion: route one completion request and stream the replica's answer back.

The point of no return is the first body byte. Until then a failed replica costs the client
nothing, so the request may be retried on another replica. After it, the stream is the
client's and is never retried.
"""

import asyncio
import random
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field

import structlog

from cachet.application.admission import AdmissionController, Priority
from cachet.application.ports import (
    Backend,
    Clock,
    RouterTelemetry,
    UpstreamRequest,
    UpstreamResponse,
)
from cachet.application.registry import ReplicaRegistry
from cachet.domain.errors import NoReplicaAvailableError, UpstreamError
from cachet.domain.replica import ReplicaView
from cachet.domain.routing import RouteContext, RoutingPolicy

log = structlog.get_logger(__name__)

SERVER_ERROR = 500
OK_MIN, OK_MAX = 200, 300


@dataclass(frozen=True, slots=True)
class ProxyLimits:
    """Timeouts and retry budget for one proxied request (see design.md, section 6.1)."""

    first_byte_timeout_s: float = 30.0
    total_timeout_s: float = 300.0
    max_retries: int = 1
    retry_backoff_s: tuple[float, float] = (0.010, 0.050)


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """An inbound request, already parsed enough to route it."""

    path: str
    body: bytes
    request_id: str
    received_at: float
    headers: Mapping[str, str] = field(default_factory=dict)
    route: RouteContext = field(default_factory=RouteContext)
    priority: Priority = Priority.INTERACTIVE


# Called once the replica has produced its first byte, i.e. prefill is done and the prompt
# is in that replica's cache. The prefix index hooks in here (M3).
OnFirstByte = Callable[[str, CompletionRequest], None]


class CompletionSession:
    """A response in flight. Owns the replica's in-flight slot until the stream ends."""

    def __init__(  # noqa: PLR0913 - private constructor, built only by ProxyCompletion
        self,
        *,
        view: ReplicaView,
        request: CompletionRequest,
        response: UpstreamResponse,
        chunks: AsyncIterator[bytes],
        first: bytes | None,
        ttft_s: float,
        deps: "ProxyCompletion",
    ) -> None:
        self.replica_id = view.id
        self.status_code = response.status_code
        self.headers = dict(response.headers)
        self.ttft_s = ttft_s
        self._request = request
        self._response = response
        self._chunks = chunks
        self._first = first
        self._deps = deps
        self._outcome = "ok"
        self._count = 0 if first is None else 1
        self._finished = False
        self._closed = False

    async def body(self) -> AsyncIterator[bytes]:
        """Yield the body; a mid-stream failure ends the stream (never retried).

        The total deadline bounds every wait for the next chunk, so a replica that stalls
        mid-stream cannot hold the request (and its slot) past it.
        """
        try:
            if self._first is not None:
                yield self._first
            while True:
                remaining = self._deps.remaining_s(self._request)
                try:
                    if remaining <= 0:
                        raise TimeoutError  # noqa: TRY301 - same path as a timed-out wait
                    chunk = await asyncio.wait_for(anext(self._chunks), remaining)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    self._outcome = "timeout"
                    log.warning("proxy.total_timeout", request_id=self._request.request_id)
                    break
                self._count += 1
                yield chunk
            self._finished = True
        except UpstreamError as exc:
            self._outcome = "upstream_error"
            self._finished = True
            log.warning("proxy.midstream_failure", replica=exc.replica_id, reason=exc.reason)
        except (asyncio.CancelledError, GeneratorExit):
            self._outcome = "client_disconnect"
            raise
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """Release the replica slot and report the request; idempotent."""
        if self._closed:
            return
        self._closed = True
        if not self._finished and self._outcome == "ok":
            self._outcome = "client_disconnect"
        await self._response.aclose()
        self._deps.registry.release(self.replica_id)
        self._deps.finish(self.replica_id, ok=self._outcome in {"ok", "client_disconnect"})
        now = self._deps.clock.monotonic()
        self._deps.telemetry.request_finished(
            replica_id=self.replica_id,
            outcome=self._outcome,
            status_code=self.status_code,
            ttft_s=self.ttft_s,
            e2e_s=now - self._request.received_at,
            chunks=self._count,
        )


class ProxyCompletion:
    """Use case: choose a replica, forward the request, hand back a streaming session."""

    def __init__(  # noqa: PLR0913 - constructor injection of every collaborator is the point
        self,
        *,
        registry: ReplicaRegistry,
        policy: RoutingPolicy,
        backend: Backend,
        clock: Clock,
        telemetry: RouterTelemetry,
        rng: random.Random,
        limits: ProxyLimits | None = None,
        on_first_byte: OnFirstByte | None = None,
        admission: AdmissionController | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.backend = backend
        self.clock = clock
        self.telemetry = telemetry
        self.rng = rng
        self.limits = limits or ProxyLimits()
        self._on_first_byte = on_first_byte
        self._admission = admission

    def remaining_s(self, request: CompletionRequest) -> float:
        """What is left of ``request``'s total time budget."""
        return request.received_at + self.limits.total_timeout_s - self.clock.monotonic()

    def finish(self, replica_id: str, *, ok: bool) -> None:
        """Book-keeping when a request leaves a replica: outlier stats and admission slot."""
        if self.registry.report_outcome(replica_id, ok=ok):
            self.telemetry.replica_ejected(replica_id)
            log.warning("replica.ejected", replica=replica_id)
        if self._admission is not None:
            self._admission.release()

    async def start(self, request: CompletionRequest) -> CompletionSession:
        """Dispatch ``request``; returns once the first body byte (or a 4xx) is in hand.

        Raises ``AdmissionRejectedError`` if shed, ``NoReplicaAvailableError`` if nothing is
        routable, or the last ``UpstreamError`` if every attempt failed before the first byte.
        """
        if self._admission is not None:
            await self._admission.acquire(request.priority)
        try:
            return await self._dispatch(request)
        except BaseException:
            if self._admission is not None:
                self._admission.release()
            raise

    async def _dispatch(self, request: CompletionRequest) -> CompletionSession:
        tried: set[str] = set()
        last_error: UpstreamError | None = None
        for attempt in range(self.limits.max_retries + 1):
            views = self.registry.routable_views(exclude=tried)
            if not views:
                break
            started = self.clock.monotonic()
            view = self.policy.choose(views, request.route)
            self.telemetry.route_decided(
                self.policy.name, view.id, self.clock.monotonic() - started
            )
            if request.route.blocks:
                matched = request.route.matches.get(view.id, 0)
                self.telemetry.prefix_estimated(
                    self.policy.name, matched / len(request.route.blocks)
                )
            self.registry.acquire(view.id)
            try:
                return await self._open(view, request)
            except UpstreamError as exc:
                self._failed(view.id, exc, request, attempt)
                tried.add(view.id)
                last_error = exc
                if attempt < self.limits.max_retries:
                    backoff = self.rng.uniform(*self.limits.retry_backoff_s)
                    if backoff >= self.remaining_s(request):
                        break
                    await asyncio.sleep(backoff)
            except BaseException:
                # Cancelled (or a bug) before the session took ownership of the slot.
                self.registry.release(view.id)
                raise
        if last_error is not None:
            raise last_error
        msg = "no routable replica"
        raise NoReplicaAvailableError(msg)

    def _failed(
        self, replica_id: str, exc: UpstreamError, request: CompletionRequest, attempt: int
    ) -> None:
        """Book-keeping for an attempt that failed before the first byte."""
        self.registry.release(replica_id)
        self.telemetry.upstream_failed(replica_id, exc.reason)
        if self.registry.report_outcome(replica_id, ok=False):
            self.telemetry.replica_ejected(replica_id)
        if exc.connect:
            self.registry.report_connect_failure(replica_id)
        log.warning(
            "proxy.upstream_failed",
            request_id=request.request_id,
            replica=replica_id,
            reason=exc.reason,
            attempt=attempt,
        )

    async def _open(self, view: ReplicaView, request: CompletionRequest) -> CompletionSession:
        """Open the stream and wait for its first byte.

        One timer covers the response headers and the first chunk: the first-byte timeout,
        cut short by whatever remains of the request's total budget.
        """
        upstream = UpstreamRequest("POST", request.path, request.body, request.headers)
        budget = min(self.limits.first_byte_timeout_s, self.remaining_s(request))
        response: UpstreamResponse | None = None
        first: bytes | None = None
        try:
            async with asyncio.timeout(max(budget, 0.0)):
                response = await self.backend.open(view.replica, upstream)
                if response.status_code >= SERVER_ERROR:
                    raise UpstreamError(view.id, f"status {response.status_code}")  # noqa: TRY301
                chunks = response.aiter_bytes()
                try:
                    first = await anext(chunks)
                except StopAsyncIteration:
                    first = None
        except TimeoutError as exc:
            if response is not None:
                await response.aclose()
            raise UpstreamError(view.id, "first-byte timeout", timeout=True) from exc
        except BaseException:
            if response is not None:
                await response.aclose()
            raise
        ttft = self.clock.monotonic() - request.received_at
        if self._on_first_byte is not None and OK_MIN <= response.status_code < OK_MAX:
            self._on_first_byte(view.id, request)
        return CompletionSession(
            view=view,
            request=request,
            response=response,
            chunks=chunks,
            first=first,
            ttft_s=ttft,
            deps=self,
        )
