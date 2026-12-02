"""Composition root: the only module that constructs concrete adapters and wires them."""

import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from opentelemetry import trace
from prometheus_client import CollectorRegistry

from cachet.adapters.faults import FreezingMetricsSource
from cachet.adapters.httpx_backend import HttpHealthProbe, HttpxBackend
from cachet.adapters.k8s_discovery import KubernetesDiscovery
from cachet.adapters.llamacpp_metrics import LlamaCppMetricsSource
from cachet.adapters.prometheus_telemetry import PrometheusTelemetry
from cachet.adapters.system_clock import SystemClock
from cachet.adapters.tokenizers import CharTokenizer, HfChatTokenizer
from cachet.adapters.tracing import build_tracer_provider, tracer_from
from cachet.application.admission import AdmissionController, AdmissionLimits
from cachet.application.monitoring import MembershipRefresher, ReplicaMonitor
from cachet.application.ports import Clock, MetricsSource, Tokenizer
from cachet.application.prefix import PrefixPlanner
from cachet.application.proxy import ProxyCompletion, ProxyLimits
from cachet.application.registry import ReplicaRegistry
from cachet.config import PolicyName, RoutingConfig, Settings, TokenizerConfig
from cachet.domain.outlier import OutlierDetector, OutlierPolicy
from cachet.domain.prefix import PrefixIndex
from cachet.domain.replica import Replica
from cachet.domain.routing import (
    ConsistentHashPolicy,
    LeastRequestsPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
)
from cachet.domain.scoring import (
    KvUsageScorer,
    PrefixAffinityScorer,
    QueueDepthScorer,
    Scorer,
    WeightedScorer,
    WeightedScorerPolicy,
)
from cachet.log import configure_logging

WRITE_TIMEOUT_S = 10.0
POOL_TIMEOUT_S = 5.0
MAX_CONNECTIONS = 1024
MAX_KEEPALIVE = 256

PolicyFactory = Callable[[RoutingConfig, random.Random], RoutingPolicy]

# Scorers available to `weighted_scorer`, by the name used in `routing.weights`.
SCORERS: dict[str, Callable[[], Scorer]] = {
    "prefix": PrefixAffinityScorer,
    "queue": QueueDepthScorer,
    "kv": KvUsageScorer,
}


def _weighted(config: RoutingConfig, rng: random.Random) -> RoutingPolicy:
    unknown = config.weights.keys() - SCORERS.keys()
    if unknown:
        msg = f"unknown scorer(s) in routing.weights: {sorted(unknown)}"
        raise ValueError(msg)
    scorers = [WeightedScorer(SCORERS[name](), w) for name, w in sorted(config.weights.items())]
    return WeightedScorerPolicy(scorers, rng)


POLICIES: dict[PolicyName, PolicyFactory] = {
    "round_robin": lambda _cfg, _rng: RoundRobinPolicy(),
    "random": lambda _cfg, rng: RandomPolicy(rng),
    "least_requests": lambda _cfg, rng: LeastRequestsPolicy(rng),
    "consistent_hash": lambda cfg, rng: ConsistentHashPolicy(
        rng,
        vnodes=cfg.hash_vnodes,
        load_factor=cfg.hash_load_factor,
        key_blocks=cfg.hash_key_blocks,
    ),
    "weighted_scorer": _weighted,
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
    planner: PrefixPlanner
    monitor: ReplicaMonitor
    membership: MembershipRefresher | None
    telemetry: PrometheusTelemetry
    metrics_registry: CollectorRegistry
    tracer: trace.Tracer


def build_policy(config: RoutingConfig, rng: random.Random) -> RoutingPolicy:
    """Instantiate the configured routing strategy."""
    try:
        factory = POLICIES[config.policy]
    except KeyError:
        msg = f"policy {config.policy!r} is not available in this build"
        raise ValueError(msg) from None
    return factory(config, rng)


def build_tokenizer(config: TokenizerConfig) -> Tokenizer:
    """The model's tokenizer when configured, else the character-block fallback."""
    if config.kind == "hf":
        if config.path is None:
            msg = "routing.tokenizer.path is required for kind 'hf'"
            raise ValueError(msg)
        return HfChatTokenizer.from_dir(config.path)
    return CharTokenizer()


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

    outliers = None
    if settings.outliers.enabled:
        o = settings.outliers
        outliers = OutlierDetector(
            OutlierPolicy(
                consecutive_failures=o.consecutive_failures,
                error_rate=o.error_rate,
                window_s=o.window_s,
                min_requests=o.min_requests,
                base_ejection_s=o.base_ejection_s,
                max_ejection_s=o.max_ejection_s,
                max_ejected_fraction=o.max_ejected_fraction,
            )
        )
    registry = ReplicaRegistry(clock, staleness_s=timeouts.staleness_s, outliers=outliers)
    registry.set_replicas(Replica(r.id, r.url, r.slots, r.speed) for r in settings.replicas)
    policy = build_policy(settings.routing, rng)
    planner = PrefixPlanner(
        tokenizer=build_tokenizer(settings.routing.tokenizer),
        index=PrefixIndex(),
        block_size=settings.routing.block_size,
        clock=clock,
        telemetry=telemetry,
    )
    planner.set_capacities({r.id: r.cache_tokens for r in settings.replicas})
    admission = None
    if settings.admission.enabled:
        a = settings.admission
        admission = AdmissionController(
            limits=AdmissionLimits(
                max_queue=a.max_queue,
                max_wait_s=a.max_wait_s,
                oversubscription=a.oversubscription,
                batch_shed_fraction=a.batch_shed_fraction,
            ),
            capacity=registry.total_capacity,
            clock=clock,
            telemetry=telemetry,
        )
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
        on_first_byte=lambda rid, request: planner.record(rid, request.route),
        admission=admission,
    )
    metrics_source: MetricsSource | None = None
    if settings.scrape_metrics:
        metrics_source = LlamaCppMetricsSource(control_client, clock)
        if settings.faults.metrics_stale_after_s is not None:
            metrics_source = FreezingMetricsSource(
                metrics_source, clock, settings.faults.metrics_stale_after_s
            )
    monitor = ReplicaMonitor(
        registry=registry,
        probe=HttpHealthProbe(control_client),
        metrics=metrics_source,
        clock=clock,
        telemetry=telemetry,
        probe_timeout_s=timeouts.health_timeout_s,
        scrape_timeout_s=timeouts.scrape_timeout_s,
        on_recovered=planner.forget,
    )
    discovery_client: httpx.AsyncClient | None = None
    membership = None
    if settings.discovery.kind == "kubernetes":
        d = settings.discovery
        discovery_client = KubernetesDiscovery.in_cluster_client(d.timeout_s)
        membership = MembershipRefresher(
            discovery=KubernetesDiscovery(
                discovery_client,
                namespace=d.namespace,
                service=d.service,
                port_name=d.port_name,
                default_slots=d.default_slots,
                default_cache_tokens=d.default_cache_tokens,
            ),
            registry=registry,
            planner=planner,
        )
    try:
        yield Container(
            settings=settings,
            clock=clock,
            registry=registry,
            proxy=proxy,
            planner=planner,
            monitor=monitor,
            membership=membership,
            telemetry=telemetry,
            metrics_registry=metrics_registry,
            tracer=tracer,
        )
    finally:
        await proxy_client.aclose()
        await control_client.aclose()
        if discovery_client is not None:
            await discovery_client.aclose()
        if provider is not None:
            provider.shutdown()
