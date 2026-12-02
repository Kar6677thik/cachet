"""``RouterTelemetry`` backed by prometheus_client, on a private registry (no globals)."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Latency buckets span sub-millisecond router work up to multi-second CPU prefill.
LATENCY_BUCKETS = (
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
    1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
)  # fmt: skip
DECISION_BUCKETS = (0.00001, 0.000025, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.005)
RATIO_BUCKETS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


class PrometheusTelemetry:
    """RED metrics per replica and policy, plus pool-state gauges (design.md, section 10)."""

    def __init__(self, registry: CollectorRegistry, policy: str) -> None:
        self.registry = registry
        self._policy = policy
        ns = "cachet"
        self.requests = Counter(
            "requests", "Proxied requests by outcome.",
            ["policy", "replica", "outcome", "status"], namespace=ns, registry=registry,
        )  # fmt: skip
        self.decisions = Counter(
            "route_decisions", "Routing decisions.", ["policy", "replica"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.decision_seconds = Histogram(
            "route_decision_seconds", "Time spent choosing a replica.", ["policy"],
            buckets=DECISION_BUCKETS, namespace=ns, registry=registry,
        )  # fmt: skip
        self.ttft = Histogram(
            "ttft_seconds", "Router-observed time to first byte.", ["policy", "replica"],
            buckets=LATENCY_BUCKETS, namespace=ns, registry=registry,
        )  # fmt: skip
        self.e2e = Histogram(
            "e2e_seconds", "Router-observed end-to-end request time.", ["policy", "replica"],
            buckets=LATENCY_BUCKETS, namespace=ns, registry=registry,
        )  # fmt: skip
        self.upstream_failures = Counter(
            "upstream_failures", "Failures before the first byte.", ["replica", "reason"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.replica_up = Gauge(
            "replica_healthy", "1 if the replica is routable.", ["replica"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.scrapes = Counter(
            "replica_scrapes", "Metrics scrapes by result.", ["replica", "ok"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.metrics_age = Gauge(
            "replica_metrics_age_seconds", "Age of the freshest metrics sample.", ["replica"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.shed = Counter(
            "shed", "Requests shed by admission control.", ["reason", "priority"],
            namespace=ns, registry=registry,
        )  # fmt: skip
        self.queue_wait = Histogram(
            "queue_wait_seconds", "Time spent in the admission queue.", ["priority"],
            buckets=LATENCY_BUCKETS, namespace=ns, registry=registry,
        )  # fmt: skip
        self.prefix_estimate = Histogram(
            "prefix_hit_ratio_estimated", "Router-estimated cached fraction of the prompt.",
            ["policy"], buckets=RATIO_BUCKETS, namespace=ns, registry=registry,
        )  # fmt: skip
        self.prefix_plan_seconds = Histogram(
            "prefix_plan_seconds", "Time to tokenize and match a request's prefix.",
            buckets=(*DECISION_BUCKETS, 0.01, 0.025), namespace=ns, registry=registry,
        )  # fmt: skip
        self.prefix_blocks = Histogram(
            "prefix_blocks", "Prefix blocks per request.",
            buckets=(0, 1, 2, 4, 8, 16, 32, 64, 128, 256), namespace=ns, registry=registry,
        )  # fmt: skip
        self.ejections = Counter(
            "replica_ejections", "Outlier ejections.", ["replica"],
            namespace=ns, registry=registry,
        )  # fmt: skip

    def route_decided(self, policy: str, replica_id: str, seconds: float) -> None:
        """Count a decision and its latency."""
        self.decisions.labels(policy, replica_id).inc()
        self.decision_seconds.labels(policy).observe(seconds)

    def request_finished(  # noqa: PLR0913 - mirrors the port
        self,
        *,
        replica_id: str,
        outcome: str,
        status_code: int,
        ttft_s: float | None,
        e2e_s: float,
        chunks: int,  # noqa: ARG002 - token counts come from the load generator's records
    ) -> None:
        """Record one finished request."""
        self.requests.labels(self._policy, replica_id, outcome, str(status_code)).inc()
        if ttft_s is not None:
            self.ttft.labels(self._policy, replica_id).observe(ttft_s)
        self.e2e.labels(self._policy, replica_id).observe(e2e_s)

    def upstream_failed(self, replica_id: str, reason: str) -> None:
        """Count a pre-first-byte failure, by coarse reason."""
        self.upstream_failures.labels(replica_id, reason.split(":", maxsplit=1)[0]).inc()

    def replica_health(self, replica_id: str, *, healthy: bool) -> None:
        """Expose routability."""
        self.replica_up.labels(replica_id).set(1 if healthy else 0)

    def metrics_scraped(self, replica_id: str, *, ok: bool, age_s: float | None) -> None:
        """Count a scrape and expose sample age (-1 if never scraped)."""
        self.scrapes.labels(replica_id, str(ok).lower()).inc()
        self.metrics_age.labels(replica_id).set(-1.0 if age_s is None else age_s)

    def prefix_planned(self, seconds: float, blocks: int) -> None:
        """Tokenization plus index lookup cost."""
        self.prefix_plan_seconds.observe(seconds)
        self.prefix_blocks.observe(blocks)

    def prefix_estimated(self, policy: str, ratio: float) -> None:
        """Router's belief about the chosen replica's cached fraction."""
        self.prefix_estimate.labels(policy).observe(ratio)

    def request_shed(self, reason: str, priority: str) -> None:
        """Count a shed request."""
        self.shed.labels(reason, priority).inc()

    def queue_waited(self, priority: str, seconds: float) -> None:
        """Admission queue wait."""
        self.queue_wait.labels(priority).observe(seconds)

    def replica_ejected(self, replica_id: str) -> None:
        """Count an ejection."""
        self.ejections.labels(replica_id).inc()
