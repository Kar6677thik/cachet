"""Generate deploy/grafana/cachet.json. The dashboard is code: edit this, then rerun it."""

import json
from pathlib import Path
from typing import Any

DS = {"type": "prometheus", "uid": "prometheus"}  # matches the provisioned datasource uid
OUT = Path(__file__).with_name("cachet.json")
WIDTH, HEIGHT = 12, 8


def quantile(q: float, metric: str, by: str) -> str:
    """PromQL for a histogram quantile over one minute."""
    return f"histogram_quantile({q}, sum by (le, {by}) (rate(cachet_{metric}_bucket[1m])))"


def panel(  # noqa: PLR0913 - one panel, all its attributes
    pid: int,
    title: str,
    exprs: list[tuple[str, str]],
    *,
    x: int,
    y: int,
    unit: str = "short",
    kind: str = "timeseries",
) -> dict[str, Any]:
    """A Grafana panel with one target per (expression, legend) pair."""
    return {
        "id": pid,
        "type": kind,
        "title": title,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": WIDTH, "h": HEIGHT},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "bottom"}},
        "targets": [
            {"refId": chr(65 + i), "datasource": DS, "expr": expr, "legendFormat": legend}
            for i, (expr, legend) in enumerate(exprs)
        ],
    }


def dashboard() -> dict[str, Any]:
    """The full dashboard definition."""
    hit_ratio = (
        "sum(rate(cachet_prefix_hit_ratio_estimated_sum[1m]))"
        " / sum(rate(cachet_prefix_hit_ratio_estimated_count[1m]))"
    )
    plan_p99 = "histogram_quantile(0.99, sum by (le) (rate(cachet_prefix_plan_seconds_bucket[1m])))"
    panels = [
        panel(1, "Requests/s by replica and outcome",
              [("sum by (replica, outcome) (rate(cachet_requests_total[1m]))",
                "{{replica}} {{outcome}}")], x=0, y=0, unit="reqps"),
        panel(2, "TTFT p50 / p95 / p99 (router-observed)",
              [(quantile(0.5, "ttft_seconds", "policy"), "p50 {{policy}}"),
               (quantile(0.95, "ttft_seconds", "policy"), "p95 {{policy}}"),
               (quantile(0.99, "ttft_seconds", "policy"), "p99 {{policy}}")], x=12, y=0, unit="s"),
        panel(3, "Routing decisions by replica",
              [("sum by (replica) (rate(cachet_route_decisions_total[1m]))", "{{replica}}")],
              x=0, y=8, unit="reqps"),
        panel(4, "Estimated prefix hit ratio (mean)", [(hit_ratio, "estimated")],
              x=12, y=8, unit="percentunit"),
        panel(5, "Shed requests/s",
              [("sum by (reason, priority) (rate(cachet_shed_total[1m]))",
                "{{reason}} {{priority}}")], x=0, y=16, unit="reqps"),
        panel(6, "Admission queue wait p95",
              [(quantile(0.95, "queue_wait_seconds", "priority"), "{{priority}}")],
              x=12, y=16, unit="s"),
        panel(7, "Replica healthy", [("cachet_replica_healthy", "{{replica}}")],
              x=0, y=24, kind="state-timeline"),
        panel(8, "Metrics sample age", [("cachet_replica_metrics_age_seconds", "{{replica}}")],
              x=12, y=24, unit="s"),
        panel(9, "Upstream failures and ejections /s",
              [("sum by (replica, reason) (rate(cachet_upstream_failures_total[1m]))",
                "fail {{replica}} {{reason}}"),
               ("sum by (replica) (rate(cachet_replica_ejections_total[5m]))",
                "eject {{replica}}")], x=0, y=32, unit="reqps"),
        panel(10, "Router overhead: decision + prefix planning p99",
              [(quantile(0.99, "route_decision_seconds", "policy"), "decision {{policy}}"),
               (plan_p99, "prefix plan")], x=12, y=32, unit="s"),
    ]  # fmt: skip
    return {
        "title": "Cachet router",
        "uid": "cachet-router",
        "schemaVersion": 39,
        "version": 1,
        "time": {"from": "now-30m", "to": "now"},
        "refresh": "10s",
        "tags": ["cachet", "llm"],
        "panels": panels,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(dashboard(), indent=2) + "\n", encoding="utf-8", newline="\n")
