"""Failure-injection timelines: errors and TTFT around each injected fault.

Usage::

    uv run python analysis/failures.py results/<exp>/<ts> [--bin 5]

For every run, reads the fault log (``logs/<run>-faults.jsonl``) and the request rows, and
writes ``failures.csv`` (per run: errors, error rate, recovery time) and
``timeline-<run>.csv`` (per time bin: requests, errors, p95 TTFT, share per replica).
Recovery time = from the first fault to the last failed request plus one bin, i.e. how long
clients saw errors. It is 0 if no request failed.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

OK = 200


def timeline(rows: Sequence[dict[str, Any]], bin_s: float) -> list[dict[str, Any]]:
    """Per-bin request counts, errors, p95 TTFT and per-replica share."""
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        bins[int(r["sent_s"] // bin_s)].append(r)
    out = []
    replicas = sorted({r["replica"] for r in rows if r["replica"]})
    for b in range(max(bins, default=-1) + 1):
        members = bins.get(b, [])
        ttft = [r["ttft_s"] for r in members if r["status"] == OK and r["ttft_s"] is not None]
        row: dict[str, Any] = {
            "t_s": b * bin_s,
            "requests": len(members),
            "errors": sum(1 for r in members if r["status"] != OK),
            "ttft_p95_s": float(np.percentile(ttft, 95)) if ttft else math.nan,
        }
        for rid in replicas:
            row[f"share_{rid}"] = sum(1 for r in members if r["replica"] == rid)
        out.append(row)
    return out


def recovery(
    rows: Sequence[dict[str, Any]], faults: Sequence[dict[str, Any]], bin_s: float
) -> float:
    """Seconds clients saw errors after the first fault (0 if none failed)."""
    if not faults:
        return math.nan
    first = min(float(f["fired_s"]) for f in faults)
    failed = [r["sent_s"] for r in rows if r["status"] != OK and r["sent_s"] >= first]
    return (max(failed) - first + bin_s) if failed else 0.0


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--bin", type=float, default=5.0)
    args = parser.parse_args(argv)
    summary = []
    for path in sorted((args.result_dir / "runs").rglob("*.parquet")):
        rows = pq.read_table(path).to_pylist()
        if not rows:
            continue
        r0 = rows[0]
        label = f"{r0['variant']}-{r0['workload']}-rate{float(r0['rate']):g}-rep{r0['rep']}"
        fault_log = args.result_dir / "logs" / f"{label}-faults.jsonl"
        faults = (
            [json.loads(line) for line in fault_log.read_text(encoding="utf-8").splitlines()]
            if fault_log.exists()
            else []
        )
        errors = sum(1 for r in rows if r["status"] != OK)
        summary.append(
            {
                "run": label,
                "requests": len(rows),
                "errors": errors,
                "error_rate": errors / len(rows),
                "faults": len(faults),
                "recovery_s": recovery(rows, faults, args.bin),
            }
        )
        tl = timeline(rows, args.bin)
        with (args.result_dir / f"timeline-{label}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(tl[0]))
            writer.writeheader()
            writer.writerows(tl)
    with (args.result_dir / "failures.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]) if summary else ["run"])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
