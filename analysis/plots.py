"""Plots from ``summary.csv`` (produced by summarize.py). Never edit a figure by hand.

Usage: ``uv run python analysis/plots.py results/<experiment>/<timestamp>``
Writes ``plots/<metric>-<workload>.png`` with one line per variant and min-max bands.
"""

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

PLOTTED = {
    "ttft_p50": ("TTFT p50 (ms)", 1000.0),
    "ttft_p95": ("TTFT p95 (ms)", 1000.0),
    "ttft_p99": ("TTFT p99 (ms)", 1000.0),
    "hit_rate": ("prefix-cache hit rate (%)", 100.0),
    "imbalance_cv": ("load imbalance (CV, capacity-normalised)", 1.0),
}


def _float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


def plot(result_dir: Path) -> list[Path]:
    """One PNG per (metric, workload); returns the written paths."""
    with (result_dir / "summary.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_workload: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_workload[row["workload"]].append(row)
    out_dir = result_dir / "plots"
    out_dir.mkdir(exist_ok=True)
    written = []
    for workload, wrows in sorted(by_workload.items()):
        for metric, (label, scale) in PLOTTED.items():
            fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
            variants: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in wrows:
                variants[row["variant"]].append(row)
            for variant, vrows in sorted(variants.items()):
                vrows.sort(key=lambda r: _float(r["rate"]))
                x = [_float(r["rate"]) for r in vrows]
                y = [_float(r[metric]) * scale for r in vrows]
                lo = [_float(r[f"{metric}_min"]) * scale for r in vrows]
                hi = [_float(r[f"{metric}_max"]) * scale for r in vrows]
                ax.plot(x, y, marker="o", label=variant)
                ax.fill_between(x, lo, hi, alpha=0.15)
            ax.set_xlabel("offered load (requests/s, Poisson)")
            ax.set_ylabel(label)
            ax.set_title(f"{workload}: {label}")
            ax.grid(visible=True, alpha=0.3)
            ax.legend(fontsize="small")
            fig.tight_layout()
            path = out_dir / f"{metric}-{workload}.png"
            fig.savefig(path)
            plt.close(fig)
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    plot(parser.parse_args(argv).result_dir)


if __name__ == "__main__":
    main()
