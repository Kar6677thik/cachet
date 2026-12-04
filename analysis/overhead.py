"""Router overhead (design.md N1): router minus direct, per pool, paired by repetition.

Usage::

    uv run python analysis/overhead.py results/m1-overhead/<ts>

Variants are named ``<pool>-direct`` and ``<pool>-router``. For each pool, workload, rate and
repetition the
TTFT and E2E quantiles of the two variants are subtracted (same trace, same seed, same
replica); the table reports the median delta across repetitions and its min-max. Requests are
not paired one-to-one (arrival timing differs slightly), so these are differences of
quantiles, not quantiles of differences.
"""

import argparse
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

OK = 200
QUANTILES = (50, 95, 99)


def _quantiles(rows: Sequence[dict[str, Any]], field: str) -> dict[int, float]:
    warmup = float(rows[0]["warmup_s"])
    values = [
        r[field]
        for r in rows
        if r["status"] == OK and r[field] is not None and r["scheduled_s"] >= warmup
    ]
    return {q: float(np.percentile(values, q)) if values else math.nan for q in QUANTILES}


def overhead(result_dir: Path) -> list[dict[str, Any]]:
    """One row per (pool, metric, quantile): direct, router, delta (median and range)."""
    stats: dict[tuple[str, str, int], dict[str, dict[int, float]]] = defaultdict(dict)
    for path in sorted((result_dir / "runs").rglob("*.parquet")):
        rows = pq.read_table(path).to_pylist()
        if not rows:
            continue
        pool, _, mode = str(rows[0]["variant"]).rpartition("-")
        pool = f"{pool} {rows[0]['workload']} @ {float(rows[0]['rate']):g}/s"
        for field in ("ttft_s", "e2e_s"):
            stats[(pool, field, int(rows[0]["rep"]))][mode] = _quantiles(rows, field)
    table = []
    pools_fields = sorted({(p, f) for p, f, _ in stats})
    for pool, field in pools_fields:
        reps = [stats[(p, f, r)] for p, f, r in sorted(stats) if (p, f) == (pool, field)]
        reps = [r for r in reps if "direct" in r and "router" in r]
        for q in QUANTILES:
            direct = [r["direct"][q] for r in reps]
            router = [r["router"][q] for r in reps]
            deltas = [b - a for a, b in zip(direct, router, strict=True)]
            table.append({
                "pool": pool, "metric": field, "quantile": f"p{q}", "reps": len(reps),
                "direct_ms": float(np.median(direct)) * 1000,
                "router_ms": float(np.median(router)) * 1000,
                "delta_ms": float(np.median(deltas)) * 1000,
                "delta_min_ms": min(deltas) * 1000, "delta_max_ms": max(deltas) * 1000,
            })  # fmt: skip
    return table


def markdown(table: Sequence[dict[str, Any]]) -> str:
    """Overhead table in milliseconds."""
    lines = [
        "| pool | metric | quantile | reps | direct (ms) | router (ms) | delta (ms) [min-max] |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {r['pool']} | {r['metric']} | {r['quantile']} | {r['reps']} | {r['direct_ms']:.2f} | "
        f"{r['router_ms']:.2f} | {r['delta_ms']:+.2f} "
        f"[{r['delta_min_ms']:+.2f}, {r['delta_max_ms']:+.2f}] |"
        for r in table
    )
    return "\n".join(lines) + "\n\nMedians across repetitions; delta = router - direct.\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args(argv)
    (args.result_dir / "overhead.md").write_text(
        markdown(overhead(args.result_dir)), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
