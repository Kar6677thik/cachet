"""Saturation rate of a pool from a rate-sweep pilot (design.md, section 3.3).

Usage::

    uv run python analysis/saturation.py results/<pilot>/<ts> [--variant round_robin]

Reads ``summary.csv`` (from summarize.py). The saturation rate is the highest offered rate at
which the pool still keeps up, by a rule fixed before looking at any results:

* completed throughput >= ``keep_up`` (90%) of the offered rate, and
* p95 TTFT <= ``blowup`` (4x) the p95 TTFT at the lowest offered rate.

The offered rate is the realised arrival rate (``offered_per_s``, requests that arrived in the
measured window per second of arrivals) when the summary has it, else the nominal rate. The
nominal rate made session 2's pilot fail a point where the Poisson draw simply produced fewer
arrivals, and it is meaningless for chat, whose rate counts conversations, not requests. The
change applies from session 3 on; earlier pilots keep the rule they were run with.

Prints the rate and writes ``saturation.json`` next to the summary. Exits non-zero if even the
lowest rate fails, because then no load level can be placed relative to saturation.
"""

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def saturation(
    rows: Sequence[dict[str, Any]], *, keep_up: float = 0.9, blowup: float = 4.0
) -> dict[str, Any]:
    """Apply the rule to one variant's summary rows."""
    points = sorted(
        (
            float(r["rate"]),
            float(r["req_per_s"]),
            float(r["ttft_p95"]),
            _offered(r),
        )
        for r in rows
    )
    if not points:
        msg = "no rows"
        raise ValueError(msg)
    base_p95 = points[0][2]
    passing = [
        rate
        for rate, achieved, p95, offered in points
        if achieved >= keep_up * offered and not math.isnan(p95) and p95 <= blowup * base_p95
    ]
    return {
        "saturation_rps": max(passing) if passing else None,
        "rule": {"keep_up": keep_up, "blowup": blowup},
        "points": [
            {"rate": r, "offered_per_s": o, "req_per_s": a, "ttft_p95_s": p}
            for r, a, p, o in points
        ],
    }


def _offered(row: Mapping[str, Any]) -> float:
    """Realised arrival rate if the summary has it, else the nominal rate."""
    value = row.get("offered_per_s")
    if value in (None, "") or math.isnan(float(value)):
        return float(row["rate"])
    return float(value)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--variant", default="round_robin")
    args = parser.parse_args(argv)
    with (args.result_dir / "summary.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["variant"] == args.variant]
    result = saturation(rows)
    (args.result_dir / "saturation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if result["saturation_rps"] is None:
        msg = "pool does not keep up even at the lowest offered rate"
        raise SystemExit(msg)
    print(result["saturation_rps"])


if __name__ == "__main__":
    main()
