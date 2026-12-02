"""``MetricsSource`` for llama-server's Prometheus endpoint (``--metrics``).

Metric names differ across llama.cpp builds (``llamacpp:`` prefix, some gauges added or
removed over time), so lookup tolerates both ``:`` and ``_`` separators, and a missing KV
gauge yields ``kv_usage=None`` rather than an error (design.md, section 9).
"""

import math

import httpx
from prometheus_client.parser import text_string_to_metric_families

from cachet.application.ports import Clock
from cachet.domain.errors import MetricsUnavailableError
from cachet.domain.replica import MetricsSample, Replica

RUNNING = "requests_processing"
WAITING = "requests_deferred"
KV_USAGE = "kv_cache_usage_ratio"


def _normalise(name: str) -> str:
    return name.replace(":", "_").removeprefix("llamacpp_")


def parse_llamacpp_metrics(text: str, scraped_at: float) -> MetricsSample:
    """Parse exposition text into a sample; raises ``MetricsUnavailableError`` if unusable."""
    values: dict[str, float] = {}
    try:
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                values.setdefault(_normalise(sample.name), sample.value)
    except ValueError as exc:
        msg = f"unparseable metrics: {exc}"
        raise MetricsUnavailableError(msg) from exc
    if RUNNING not in values or WAITING not in values:
        msg = f"missing {RUNNING} or {WAITING}"
        raise MetricsUnavailableError(msg)
    running, waiting = values[RUNNING], values[WAITING]
    if any(math.isnan(v) or v < 0 for v in (running, waiting)):
        msg = "negative or NaN load gauges"
        raise MetricsUnavailableError(msg)
    kv = values.get(KV_USAGE)
    if kv is not None and (math.isnan(kv) or not 0.0 <= kv <= 1.0):
        kv = None
    return MetricsSample(int(running), int(waiting), kv, scraped_at)


class LlamaCppMetricsSource:
    """Scrapes ``GET /metrics`` with the shared control-plane client."""

    def __init__(self, client: httpx.AsyncClient, clock: Clock, path: str = "/metrics") -> None:
        self._client = client
        self._clock = clock
        self._path = path

    async def scrape(self, replica: Replica) -> MetricsSample:
        """One sample, stamped with the router's clock at receipt."""
        try:
            response = await self._client.get(f"{replica.base_url.rstrip('/')}{self._path}")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            msg = f"{replica.id}: scrape failed: {exc!r}"
            raise MetricsUnavailableError(msg) from exc
        return parse_llamacpp_metrics(response.text, self._clock.monotonic())
