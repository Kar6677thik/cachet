"""FastAPI front door: parse, call the proxy use case, translate errors to HTTP."""

import asyncio
import json
import math
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.types import Receive, Scope, Send

from cachet.adapters.tracing import extract_context
from cachet.application.admission import Priority
from cachet.application.monitoring import run_every
from cachet.application.proxy import CompletionRequest, CompletionSession
from cachet.bootstrap import Container
from cachet.domain.errors import AdmissionRejectedError, NoReplicaAvailableError, UpstreamError

log = structlog.get_logger(__name__)

COMPLETION_PATHS = ("/v1/chat/completions", "/v1/completions")
NO_REPLICA_RETRY_AFTER_S = 1
SHUTDOWN_GRACE_S = 5.0

ContainerFactory = Callable[[], AbstractAsyncContextManager[Container]]
RouteBuilder = Callable[[Container, dict[str, Any]], Awaitable[Any]]


def openai_error(status: int, message: str, kind: str, **headers: str) -> JSONResponse:
    """Errors in the OpenAI shape, so OpenAI clients surface them sensibly."""
    return JSONResponse(
        {"error": {"message": message, "type": kind, "code": status}},
        status_code=status,
        headers=headers,
    )


class SessionResponse(StreamingResponse):
    """Streams a ``CompletionSession`` and always releases it, even on client disconnect."""

    def __init__(self, session: CompletionSession, span: trace.Span, request_id: str) -> None:
        headers = {
            **session.headers,
            "x-cachet-replica": session.replica_id,
            "x-request-id": request_id,
        }
        super().__init__(
            session.body(),
            status_code=session.status_code,
            headers=headers,
            media_type=session.headers.get("content-type"),
        )
        self._session = session
        self._span = span

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Send the stream; on any exit, close the session and end the trace span."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._session.aclose()
            self._span.end()


def create_app(container_factory: ContainerFactory) -> FastAPI:  # noqa: C901, PLR0915 - closures
    """Build the ASGI app. The container (and its background loops) live for the app's lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with container_factory() as container:
            app.state.container = container
            stop = asyncio.Event()
            monitor, timeouts = container.monitor, container.settings.timeouts
            if container.membership is not None:
                await container.membership.refresh()
            await monitor.probe_all()
            tasks = [
                asyncio.create_task(run_every(timeouts.health_interval_s, monitor.probe_all, stop)),
                asyncio.create_task(
                    run_every(timeouts.scrape_interval_s, monitor.scrape_all, stop)
                ),
            ]
            if container.membership is not None:
                interval = container.settings.discovery.interval_s
                tasks.append(
                    asyncio.create_task(run_every(interval, container.membership.refresh, stop))
                )
            log.info("cachet.start", policy=container.settings.routing.policy)
            try:
                yield
            finally:
                stop.set()
                _, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_GRACE_S)
                # A probe still in flight owns a client the container is about to close.
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    app = FastAPI(title="cachet", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> Response:
        container: Container = request.app.state.container
        if container.registry.is_ready():
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "no routable replica"}, status_code=503)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        container: Container = request.app.state.container
        return Response(generate_latest(container.metrics_registry), media_type=CONTENT_TYPE_LATEST)

    async def completions(request: Request) -> Response:
        container: Container = request.app.state.container
        received_at = container.clock.monotonic()
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        body = await request.body()
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return openai_error(400, "request body is not valid JSON", "invalid_request_error")
        if not isinstance(payload, dict):
            return openai_error(400, "request body must be a JSON object", "invalid_request_error")

        span = container.tracer.start_span(
            f"POST {request.url.path}",
            context=extract_context(dict(request.headers)),
            kind=trace.SpanKind.SERVER,
            attributes={"cachet.request_id": request_id},
        )
        forwarded = {"content-type": "application/json", "x-request-id": request_id}
        completion = CompletionRequest(
            path=request.url.path,
            body=body,
            request_id=request_id,
            received_at=received_at,
            headers=forwarded,
            route=container.planner.plan(request.url.path, payload),
            priority=Priority.parse(request.headers.get("x-cachet-priority")),
        )
        try:
            with trace.use_span(span, end_on_exit=False):
                session = await container.proxy.start(completion)
        except AdmissionRejectedError as exc:
            span.end()
            return openai_error(
                429, exc.reason, "rate_limit_exceeded",
                **{"retry-after": str(math.ceil(exc.retry_after_s))},
            )  # fmt: skip
        except NoReplicaAvailableError as exc:
            span.end()
            return openai_error(
                503, str(exc), "service_unavailable",
                **{"retry-after": str(NO_REPLICA_RETRY_AFTER_S)},
            )  # fmt: skip
        except UpstreamError as exc:
            span.end()
            status = 504 if exc.timeout else 502
            return openai_error(status, str(exc), "upstream_error")
        span.set_attribute("cachet.replica", session.replica_id)
        return SessionResponse(session, span, request_id)

    for path in COMPLETION_PATHS:
        app.add_api_route(path, completions, methods=["POST"])

    return app
