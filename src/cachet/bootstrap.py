"""Composition root: the only module that constructs concrete adapters and wires them."""

import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from opentelemetry import trace
from prometheus_client import CollectorRegistry

from cachet.adapters.httpx_backend import HttpHealthProbe, HttpxBackend
from cachet.adapters.llamacpp_metrics import LlamaCppMetricsSource
from cachet.adapters.prometheus_telemetry import PrometheusTelemetry
from cachet.adapters.system_clock import SystemClock
from cachet.adapters.tracing import build_tracer_provider, tracer_from
from cachet.application.monitoring import ReplicaMonitor
from cachet.application.ports import Clock
from cachet.application.proxy import ProxyCompletion, ProxyLimits
from cachet.application.registry import ReplicaRegistry
from cachet.config import PolicyName, Settings
from cachet.domain.replica import Replica
from cachet.domain.routing import (
    LeastRequestsPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
)
from cachet.log import configure_logging

WRITE_TIMEOUT_S = 10.0
POOL_TIMEOUT_S = 5.0
MAX_CONNECTIONS = 1024
MAX_KEEPALIVE = 256

PolicyFactory = Callable[[random.Random], RoutingPolicy]

POLICIES: dict[PolicyName, PolicyFactory] = {
    "round_robin": lambda _rng: RoundRobinPolicy(),
    "random": RandomPolicy,
    "least_requests": LeastRequestsPolicy,
}


def bootstrap(settings: Settings) -> None:
    """Apply process-wide setup that every entry point needs before doing work."""
    configure_logging(level=settings.log_level, json_output=settings.log_json)


@dataclass(frozen=True, slots=True)
class Container:
    """Everything the entry points need, fully wired."""

    settings: Settings
    clock: Clock
    registry: ReplicaRegistry
    proxy: ProxyCompletion
    monitor: ReplicaMonitor
    telemetry: PrometheusTelemetry
    metrics_registry: CollectorRegistry
    tracer: trace.Tracer


def build_policy(name: PolicyName, rng: random.Random) -> RoutingPolicy:
    """Instantiate the configured routing strategy."""
    try:
        factory = POLICIES[name]
    except KeyError:
        msg = f"policy {name!r} is not available in this build"
        raise ValueError(msg) from None
    return factory(rng)


@asynccontextmanager
async def build_container(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[Container]:
    """Wire the router; owns the lifetime of its HTTP connection pools.

    ``transport`` lets tests run the whole stack against in-process ASGI replicas.
    """
    timeouts = settings.timeouts
    clock = SystemClock()
    rng = random.Random(settings.routing.seed)  # noqa: S311 - routing, not cryptography
    provider = build_tracer_provider(settings.service_name, settings.otel_endpoint)
    tracer = tracer_from(provider)
    metrics_registry = CollectorRegistry()
    telemetry = PrometheusTelemetry(metrics_registry, settings.routing.policy)

    proxy_client = httpx.AsyncClient(
        transport=transport,
        timeout=httpx.Timeout(
            connect=timeouts.connect_s,
            read=timeouts.idle_s,
            write=WRITE_TIMEOUT_S,
            pool=POOL_TIMEOUT_S,
        ),
        limits=httpx.Limits(
            max_connections=MAX_CONNECTIONS, max_keepalive_connections=MAX_KEEPALIVE
        ),
    )
    control_client = httpx.AsyncClient(
        transport=transport, timeout=httpx.Timeout(timeouts.health_timeout_s)
    )

    registry = ReplicaRegistry(clock, staleness_s=timeouts.staleness_s)
    registry.set_replicas(Replica(r.id, r.url, r.slots) for r in settings.replicas)
    policy = build_policy(settings.routing.policy, rng)
    proxy = ProxyCompletion(
        registry=registry,
        policy=policy,
        backend=HttpxBackend(proxy_client, tracer),
        clock=clock,
        telemetry=telemetry,
        rng=rng,
        limits=ProxyLimits(
            first_byte_timeout_s=timeouts.first_byte_s,
            total_timeout_s=timeouts.total_s,
            max_retries=settings.routing.max_retries,
        ),
    )
    monitor = ReplicaMonitor(
        registry=registry,
        probe=HttpHealthProbe(control_client),
        metrics=LlamaCppMetricsSource(control_client, clock) if settings.scrape_metrics else None,
        clock=clock,
        telemetry=telemetry,
        probe_timeout_s=timeouts.health_timeout_s,
        scrape_timeout_s=timeouts.scrape_timeout_s,
    )
    try:
        yield Container(
            settings=settings,
            clock=clock,
            registry=registry,
            proxy=proxy,
            monitor=monitor,
            telemetry=telemetry,
            metrics_registry=metrics_registry,
            tracer=tracer,
        )
    finally:
        await proxy_client.aclose()
        await control_client.aclose()
        if provider is not None:
            provider.shutdown()
