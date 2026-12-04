"""Turn a result directory's raw Parquet rows into per-run metrics and a summary table.

Usage::

    uv run python analysis/summarize.py results/<experiment>/<ts> [--baseline round_robin]

Writes ``runs.csv`` (one row per run), ``summary.csv`` and ``summary.md`` (median and
min-max across repetitions per variant × workload × rate) into the result directory.
Nothing here is hand-edited: rerun it to regenerate.
"""

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml

OK, SHED = 200, 429
RUN_KEYS = ("variant", "workload", "rate", "rep")
GROUP_KEYS = ("variant", "workload", "rate")
METRICS = (
    "requests", "ttft_p50", "ttft_p95", "ttft_p99", "tpot_p50", "tpot_p95", "e2e_p50", "e2e_p99",
    "req_per_s", "tok_per_s", "hit_rate", "imbalance_cv", "shed_rate", "error_rate", "late_p99",
    "offered_per_s",
)  # fmt: skip


def percentile(values: Sequence[float], q: float) -> float:
    """``q``-th percentile, NaN for no data (never a made-up zero)."""
    return float(np.percentile(values, q)) if values else math.nan


def slots_by_replica(result_dir: Path, variant: str) -> dict[str, int]:
    """Replica capacities from the router config the run used (empty if unknown)."""
    path = result_dir / "configs" / f"{variant}.yaml"
    if not path.exists():
        return {}
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {r["id"]: int(r.get("slots", 1)) for r in config.get("replicas", [])}


def run_metrics(rows: Sequence[Mapping[str, Any]], slots: Mapping[str, int]) -> dict[str, float]:
    """Metrics of one run, measured window only (requests scheduled after warm-up)."""
    warmup = float(rows[0]["warmup_s"]) if rows else 0.0
    measured = [r for r in rows if r["scheduled_s"] >= warmup]
    ok = [r for r in measured if r["status"] == OK and r["ttft_s"] is not None]
    ttft = [r["ttft_s"] for r in ok]
    e2e = [r["e2e_s"] for r in ok]
    tpot = [
        (r["e2e_s"] - r["ttft_s"]) / (r["completion_tokens"] - 1)
        for r in ok
        if r["completion_tokens"] and r["completion_tokens"] > 1
    ]
    end = max((r["sent_s"] + r["e2e_s"] for r in measured), default=warmup)
    window = max(end - warmup, 1e-9)
    # Realised arrivals, not the nominal rate: Poisson draws vary, and a chat "rate" counts
    # conversations while every turn is a request.
    last_arrival = max((r["scheduled_s"] for r in measured), default=warmup)
    arrival_window = max(last_arrival - warmup, 1e-9)
    prompt = sum(r["prompt_tokens"] or 0 for r in ok if r["cached_tokens"] is not None)
    cached = sum(r["cached_tokens"] or 0 for r in ok if r["cached_tokens"] is not None)
    per_replica: dict[str, int] = defaultdict(int)
    for r in ok:
        if r["replica"]:
            per_replica[r["replica"]] += 1
    names = sorted(slots) if slots else sorted(per_replica)
    shares = [per_replica.get(n, 0) / slots.get(n, 1) for n in names]
    cv = (
        float(np.std(shares) / np.mean(shares))
        if len(shares) > 1 and np.mean(shares) > 0
        else math.nan
    )
    total = len(measured)
    return {
        "requests": float(total),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "ttft_p99": percentile(ttft, 99),
        "tpot_p50": percentile(tpot, 50),
        "tpot_p95": percentile(tpot, 95),
        "e2e_p50": percentile(e2e, 50),
        "e2e_p99": percentile(e2e, 99),
        "req_per_s": len(ok) / window,
        "tok_per_s": sum(r["completion_tokens"] or 0 for r in ok) / window,
        "hit_rate": cached / prompt if prompt else math.nan,
        "imbalance_cv": cv,
        "shed_rate": sum(1 for r in measured if r["status"] == SHED) / total if total else math.nan,
        "error_rate": sum(1 for r in measured if r["status"] not in (OK, SHED)) / total
        if total
        else math.nan,
        "late_p99": percentile([r["sent_s"] - r["scheduled_s"] for r in measured], 99),
        "offered_per_s": total / arrival_window if total > 1 else math.nan,
    }


def load_runs(result_dir: Path) -> list[dict[str, Any]]:
    """One dict per run: its keys plus metrics."""
    runs = []
    for path in sorted((result_dir / "runs").rglob("*.parquet")):
        rows = pq.read_table(path).to_pylist()
        if not rows:
            continue
        key = {k: rows[0][k] for k in RUN_KEYS}
        runs.append(key | run_metrics(rows, slots_by_replica(result_dir, str(key["variant"]))))
    return runs


def aggregate(runs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Median and min-max across repetitions."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[tuple(run[k] for k in GROUP_KEYS)].append(run)
    out = []
    for key, members in sorted(groups.items()):
        row: dict[str, Any] = dict(zip(GROUP_KEYS, key, strict=True)) | {"reps": len(members)}
        for metric in METRICS:
            raw = [float(m.get(metric, math.nan)) for m in members]  # older runs lack some
            values = [v for v in raw if not math.isnan(v)]
            row[metric] = float(np.median(values)) if values else math.nan
            row[f"{metric}_min"] = min(values) if values else math.nan
            row[f"{metric}_max"] = max(values) if values else math.nan
        out.append(row)
    return out


def _fmt(value: float, metric: str) -> str:
    if math.isnan(value):
        return "–"
    if metric.startswith(("ttft", "tpot", "e2e", "late")):
        return f"{value * 1000:.0f}"
    if metric in {"hit_rate", "shed_rate", "error_rate"}:
        return f"{value * 100:.1f}%"
    return f"{value:.2f}"


def markdown(summary: Sequence[Mapping[str, Any]], baseline: str | None) -> str:
    """Table of medians with [min–max]; latencies in ms; deltas vs baseline for TTFT p95."""
    cols = ("ttft_p50", "ttft_p95", "ttft_p99", "tpot_p50", "req_per_s", "hit_rate",
            "imbalance_cv", "shed_rate", "error_rate")  # fmt: skip
    base = {(r["workload"], r["rate"]): r for r in summary if r["variant"] == baseline}
    head = (
        "| workload | rate | variant | reps | " + " | ".join(cols) + " | Δ p95 TTFT vs baseline |"
    )
    lines = [head, "|" + "---|" * (len(cols) + 5)]
    for r in summary:
        cells = [
            f"{_fmt(r[c], c)} [{_fmt(r[c + '_min'], c)}–{_fmt(r[c + '_max'], c)}]" for c in cols
        ]
        ref = base.get((r["workload"], r["rate"]))
        delta = "–"
        if ref is not None and r["variant"] != baseline and ref["ttft_p95"] > 0:
            delta = f"{(r['ttft_p95'] / ref['ttft_p95'] - 1) * 100:+.1f}%"
        lines.append(
            f"| {r['workload']} | {r['rate']:g} | {r['variant']} | {r['reps']} | "
            + " | ".join(cells)
            + f" | {delta} |"
        )
    note = "\n\nLatencies in ms. Cells: median across repetitions [min–max]."
    return "\n".join(lines) + note + "\n"


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Plain CSV with a stable column order."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--baseline", default="round_robin")
    args = parser.parse_args(argv)
    runs = load_runs(args.result_dir)
    summary = aggregate(runs)
    write_csv(args.result_dir / "runs.csv", runs)
    write_csv(args.result_dir / "summary.csv", summary)
    (args.result_dir / "summary.md").write_text(markdown(summary, args.baseline), encoding="utf-8")


if __name__ == "__main__":
    main()
