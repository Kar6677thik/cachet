"""Fit the simulator's per-replica service model from real runs.

Usage::

    uv run python analysis/calibrate.py results/<exp>/<ts> --variant round_robin \
        --out experiments/calibration.yaml

* ``tpot_s``: median inter-token gap of the replica's requests.
* ``prefill_tps``: median of uncached prompt tokens / TTFT over requests that had at least
  ``--min-uncached`` uncached tokens, from the lowest-rate run (least queueing). TTFT still
  includes some queueing, so this underestimates prefill speed slightly; the sim-vs-real check
  in M5 measures the effect.
* ``speed``: prefill speed relative to the pool mean (feeds capacity-aware routing).
"""

import argparse
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

OK = 200


def calibrate(  # noqa: PLR0913 - CLI parameters
    result_dir: Path,
    variant: str,
    *,
    min_uncached: int,
    block_size: int,
    host_cache_tokens: int,
    slots: int,
) -> dict[str, Any]:
    """Per-replica service parameters from the lowest-rate run of ``variant``."""
    runs = sorted((result_dir / "runs" / variant).rglob("*.parquet"))
    if not runs:
        msg = f"no runs for variant {variant!r} under {result_dir}"
        raise SystemExit(msg)
    rows = [r for path in runs for r in pq.read_table(path).to_pylist()]
    lowest = min(float(r["rate"]) for r in rows)
    rows = [r for r in rows if float(r["rate"]) == lowest and r["status"] == OK and r["replica"]]
    itl: dict[str, list[float]] = defaultdict(list)
    prefill: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        itl[r["replica"]].extend(r["itl_s"] or [])
        cached = r["cached_tokens"] or 0
        uncached = (r["prompt_tokens"] or 0) - cached
        if uncached >= min_uncached and r["ttft_s"]:
            prefill[r["replica"]].append(uncached / r["ttft_s"])
    fitted = {
        rid: {
            "prefill_tps": statistics.median(prefill[rid]),
            "tpot_s": statistics.median(itl[rid]),
            "samples": len(prefill[rid]),
        }
        for rid in sorted(itl)
        if prefill[rid] and itl[rid]
    }
    mean_prefill = statistics.mean(f["prefill_tps"] for f in fitted.values())
    replicas = [
        {
            "id": rid,
            "slots": slots,
            "prefill_tps": round(f["prefill_tps"], 2),
            "tpot_s": round(f["tpot_s"], 5),
            "host_cache_tokens": host_cache_tokens,
            "speed": round(f["prefill_tps"] / mean_prefill, 3),
        }
        for rid, f in fitted.items()
    ]
    return {
        "source": str(result_dir),
        "variant": variant,
        "rate": lowest,
        "samples": {rid: f["samples"] for rid, f in fitted.items()},
        "block_size": block_size,
        "index_capacity_blocks": host_cache_tokens // block_size,
        "replicas": replicas,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--variant", default="round_robin")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-uncached", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--host-cache-tokens", type=int, default=14_000)
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args(argv)
    data = calibrate(
        args.result_dir,
        args.variant,
        min_uncached=args.min_uncached,
        block_size=args.block_size,
        host_cache_tokens=args.host_cache_tokens,
        slots=args.slots,
    )
    args.out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
