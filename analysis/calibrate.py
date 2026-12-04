"""Fit the simulator's per-replica service model from real runs.

Usage::

    uv run python analysis/calibrate.py results/<exp>/<ts> --variant round_robin \
        --out experiments/calibration.yaml

All fits use the lowest-rate run (least queueing).

* ``tpot_s``: median inter-token gap of the replica's requests.
* ``ttft_overhead_s`` and ``prefill_tps``: a Theil-Sen line through (uncached prompt tokens,
  TTFT) over the replica's requests, ``TTFT = overhead + uncached / prefill_tps``. Theil-Sen
  (median of pairwise slopes) ignores the minority of requests that queued, which a
  least-squares fit would not. Requests with fewer than ``--min-uncached`` uncached tokens
  still anchor the intercept. TTFT still includes some queueing, so prefill speed is slightly
  underestimated; ``sim_vs_real.py`` measures the effect.
* ``speed``: prefill speed relative to the pool mean (feeds capacity-aware routing).
* ``slots`` and ``host_cache_tokens``: each replica's ``slots`` and ``cache_tokens`` from the
  router config saved with the results (``configs/<variant>.yaml``). ``--slots`` and
  ``--host-cache-tokens`` apply only to replicas that config does not describe.
* ``cache`` (``--cache``: ``slots`` for llama-server, ``blocks`` for vLLM) and ``device``
  (``--device g0a=gpu0``, repeatable: replicas sharing a GPU) describe the deployment, which
  the results do not record.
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
MIN_FIT_SAMPLES = 10


def replica_settings(result_dir: Path, variant: str) -> dict[str, dict[str, int]]:
    """``{replica: {"slots": n, "cache_tokens": n}}`` from the run's saved router config."""
    path = result_dir / "configs" / f"{variant}.yaml"
    if not path.exists():
        return {}
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(r["id"]): {k: int(r[k]) for k in ("slots", "cache_tokens") if k in r}
        for r in config.get("replicas", [])
    }


def theil_sen(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Robust line fit: median pairwise slope, then median intercept."""
    slopes = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1) in enumerate(points)
        for x2, y2 in points[i + 1 :]
        if x2 != x1
    ]
    if not slopes:
        msg = "theil_sen needs at least two distinct x values"
        raise ValueError(msg)
    slope = statistics.median(slopes)
    return slope, statistics.median(y - slope * x for x, y in points)


def calibrate(  # noqa: PLR0913 - CLI parameters
    result_dir: Path,
    variant: str,
    *,
    min_uncached: int,
    block_size: int,
    host_cache_tokens: int,
    slots: int,
    cache: str = "slots",
    devices: dict[str, str] | None = None,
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
    timed: dict[str, list[tuple[int, float]]] = defaultdict(list)  # (uncached tokens, ttft)
    for r in rows:
        itl[r["replica"]].extend(r["itl_s"] or [])
        if r["ttft_s"]:
            uncached = (r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0)
            timed[r["replica"]].append((uncached, float(r["ttft_s"])))
    fitted: dict[str, dict[str, float]] = {}
    for rid in sorted(itl):
        points = timed[rid]
        if len(points) < MIN_FIT_SAMPLES or not itl[rid]:
            continue
        if not any(u >= min_uncached for u, _ in points):
            continue
        slope, intercept = theil_sen(points)
        if slope <= 0:
            continue
        fitted[rid] = {
            "prefill_tps": 1.0 / slope,
            "tpot_s": statistics.median(itl[rid]),
            "ttft_overhead_s": max(0.0, intercept),
            "samples": len(points),
        }
    mean_prefill = statistics.mean(f["prefill_tps"] for f in fitted.values())
    configured = replica_settings(result_dir, variant)
    replicas = [
        {
            "id": rid,
            "slots": configured.get(rid, {}).get("slots", slots),
            "prefill_tps": round(f["prefill_tps"], 2),
            "tpot_s": round(f["tpot_s"], 5),
            "host_cache_tokens": configured.get(rid, {}).get("cache_tokens", host_cache_tokens),
            "speed": round(f["prefill_tps"] / mean_prefill, 3),
            "cache": cache,
            "device": (devices or {}).get(rid, ""),
            "ttft_overhead_s": round(f["ttft_overhead_s"], 4),
        }
        for rid, f in fitted.items()
    ]
    # The simulator sizes every replica's prefix-index LRU alike; the smallest cache is the
    # conservative choice when replicas differ.
    smallest_cache = min(
        configured.get(rid, {}).get("cache_tokens", host_cache_tokens) for rid in fitted
    )
    return {
        "source": str(result_dir),
        "variant": variant,
        "rate": lowest,
        "samples": {rid: f["samples"] for rid, f in fitted.items()},
        "block_size": block_size,
        "index_capacity_blocks": smallest_cache // block_size,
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
    parser.add_argument("--cache", choices=("slots", "blocks"), default="slots")
    parser.add_argument("--device", action="append", default=[], metavar="REPLICA=DEVICE")
    args = parser.parse_args(argv)
    devices = dict(item.split("=", 1) for item in args.device)
    data = calibrate(
        args.result_dir,
        args.variant,
        min_uncached=args.min_uncached,
        block_size=args.block_size,
        host_cache_tokens=args.host_cache_tokens,
        slots=args.slots,
        cache=args.cache,
        devices=devices,
    )
    args.out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
