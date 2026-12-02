"""In-process HTTP plumbing: route httpx requests to ASGI apps by host, no sockets."""

from collections.abc import Mapping

import httpx
from starlette.types import ASGIApp


class HostRoutingTransport(httpx.AsyncBaseTransport):
    """Sends each request to the ASGI app registered for its host; unknown hosts refuse."""

    def __init__(self, apps: Mapping[str, ASGIApp]) -> None:
        self._transports = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        transport = self._transports.get(request.url.host)
        if transport is None:
            msg = f"connection refused: {request.url.host}"
            raise httpx.ConnectError(msg, request=request)
        return await transport.handle_async_request(request)
