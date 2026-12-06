"""HTTP backend adapter for OpenAI-compatible replicas (llama-server), built on httpx."""

from collections.abc import AsyncIterator, Mapping

import httpx
from opentelemetry import trace

from cachet.adapters.tracing import inject_context
from cachet.application.ports import UpstreamRequest
from cachet.domain.errors import UpstreamError
from cachet.domain.replica import Replica

# RFC 9110 section 7.6.1 hop-by-hop headers, plus ones the proxy must recompute.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def end_to_end(headers: Mapping[str, str]) -> dict[str, str]:
    """Drop hop-by-hop headers so a proxy forwards only what is meant for the far end.

    Besides the fixed set, RFC 9110 section 7.6.1 makes every field named in ``Connection``
    hop-by-hop for that message.
    """
    nominated = {
        token.strip().lower()
        for name, value in headers.items()
        if name.lower() == "connection"
        for token in value.split(",")
        if token.strip()
    }
    drop = HOP_BY_HOP | nominated
    return {k: v for k, v in headers.items() if k.lower() not in drop}


class HttpxUpstreamResponse:
    """``UpstreamResponse`` over a streaming httpx response; body bytes passed through raw."""

    def __init__(self, replica_id: str, response: httpx.Response) -> None:
        self._replica_id = replica_id
        self._response = response

    @property
    def status_code(self) -> int:
        """HTTP status from the replica."""
        return self._response.status_code

    @property
    def headers(self) -> Mapping[str, str]:
        """End-to-end headers only."""
        return end_to_end(self._response.headers)

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        """Raw body chunks (no decompression, so ``content-encoding`` stays valid)."""
        try:
            async for chunk in self._response.aiter_raw():
                yield chunk
        except httpx.TimeoutException as exc:
            raise UpstreamError(self._replica_id, "read timeout", timeout=True) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(self._replica_id, f"read failed: {exc!r}") from exc

    async def aclose(self) -> None:
        """Return the connection to the pool (or close it)."""
        await self._response.aclose()


class HttpxBackend:
    """``Backend`` that forwards requests verbatim with one shared connection pool."""

    def __init__(self, client: httpx.AsyncClient, tracer: trace.Tracer) -> None:
        self._client = client
        self._tracer = tracer

    async def open(self, replica: Replica, request: UpstreamRequest) -> HttpxUpstreamResponse:
        """Send and wait for response headers; transport failures become ``UpstreamError``."""
        headers = end_to_end(request.headers)
        with self._tracer.start_as_current_span(
            "upstream",
            kind=trace.SpanKind.CLIENT,
            attributes={"cachet.replica": replica.id, "url.path": request.path},
        ):
            inject_context(headers)
            outgoing = self._client.build_request(
                request.method,
                f"{replica.base_url.rstrip('/')}{request.path}",
                content=request.body,
                headers=headers,
            )
            return await self._send(replica, outgoing)

    async def _send(self, replica: Replica, outgoing: httpx.Request) -> HttpxUpstreamResponse:
        try:
            response = await self._client.send(outgoing, stream=True)
        except httpx.ConnectTimeout as exc:
            raise UpstreamError(replica.id, "connect timeout", timeout=True, connect=True) from exc
        except httpx.TimeoutException as exc:
            raise UpstreamError(replica.id, "header timeout", timeout=True) from exc
        except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise UpstreamError(replica.id, f"connect failed: {exc!r}", connect=True) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(replica.id, f"request failed: {exc!r}") from exc
        return HttpxUpstreamResponse(replica.id, response)


class HttpHealthProbe:
    """``HealthProbe`` hitting ``GET /health`` (llama-server answers 503 while loading)."""

    def __init__(self, client: httpx.AsyncClient, path: str = "/health") -> None:
        self._client = client
        self._path = path

    async def is_healthy(self, replica: Replica) -> bool:
        """2xx means healthy; anything else, including transport errors, means not."""
        try:
            response = await self._client.get(f"{replica.base_url.rstrip('/')}{self._path}")
        except httpx.HTTPError:
            return False
        return response.is_success
