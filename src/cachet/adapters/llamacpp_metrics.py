"""``MetricsSource`` for model servers' Prometheus endpoints: llama-server and vLLM.

Metric names differ across engines and builds (``llamacpp:`` / ``vllm:`` prefixes, gauges
renamed over time), so each signal has a list of aliases, lookup tolerates both ``:`` and ``_``
separators, and a missing KV gauge yields ``kv_usage=None`` rather than an error
(design.md, section 9). vLLM reports KV usage as a fraction despite the ``_perc`` suffix.
"""

import math

import httpx
from prometheus_client.parser import text_string_to_metric_families

from cachet.application.ports import Clock
from cachet.domain.errors import MetricsUnavailableError
from cachet.domain.replica import MetricsSample, Replica

RUNNING = ("requests_processing", "num_requests_running")
WAITING = ("requests_deferred", "num_requests_waiting")
KV_USAGE = ("kv_cache_usage_ratio", "kv_cache_usage_perc", "gpu_cache_usage_perc")


def _normalise(name: str) -> str:
    return name.replace(":", "_").removeprefix("llamacpp_").removeprefix("vllm_")


def _first(values: dict[str, float], aliases: tuple[str, ...]) -> float | None:
    return next((values[a] for a in aliases if a in values), None)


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
    running, waiting = _first(values, RUNNING), _first(values, WAITING)
    if running is None or waiting is None:
        msg = "missing running or waiting gauge"
        raise MetricsUnavailableError(msg)
    if any(not math.isfinite(v) or v < 0 for v in (running, waiting)):
        msg = "negative or non-finite load gauges"
        raise MetricsUnavailableError(msg)
    kv = _first(values, KV_USAGE)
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
