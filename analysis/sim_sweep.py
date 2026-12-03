"""Simulated p95 TTFT, hit rate and shed rate for several routing configs across load levels.

Usage::

    uv run python analysis/sim_sweep.py --calibration experiments/kaggle/calibration.yaml \
        --tokenizer-dir <model dir> --experiment experiments/kaggle/k2-overflow.yaml \
        --workload overflow --rates 2.2 3 4 --config rr=rr --config w332=3:3:2 \
        --config w332-adm=3:3:2+adm

A config is ``rr`` (round-robin) or ``prefix:queue:kv`` scorer weights, optionally with
``+adm`` (admission on: max queue 64, max wait 2 s, oversubscription 1.0). Used to record the
simulator's predictions before a real experiment runs, so they can be checked afterwards.
"""

import argparse
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from cachet.application.ports import Tokenizer
from cachet.entrypoints.tune import (
    Calibration,
    Candidate,
    evaluate,
    load_calibration,
    tokenize_trace,
)
from loadgen.experiment import load_experiment
from loadgen.trace import write_trace

ADMISSION_OVERSUBSCRIPTION = 1.0  # with +adm; the max wait is the 2 s default


def parse_config(spec: str) -> tuple[Candidate | None, bool]:
    """``rr`` -> (None, False); ``3:3:2+adm`` -> (Candidate(3, 3, 2, ...), True)."""
    weights, _, flag = spec.partition("+")
    if flag not in {"", "adm"}:
        msg = f"unknown config flag {flag!r} in {spec!r}"
        raise ValueError(msg)
    if weights == "rr":
        if flag:
            msg = "admission needs a weighted scorer config"
            raise ValueError(msg)
        return None, False
    parts = [float(x) for x in weights.split(":")]
    if len(parts) != 3:  # noqa: PLR2004 - prefix:queue:kv
        msg = f"expected prefix:queue:kv, got {spec!r}"
        raise ValueError(msg)
    candidate = Candidate(parts[0], parts[1], parts[2], oversubscription=1.5, max_wait_s=2.0)
    if flag:
        candidate = replace(candidate, oversubscription=ADMISSION_OVERSUBSCRIPTION)
    return candidate, bool(flag)


def sweep(  # noqa: PLR0913 - one sweep, several inputs
    calibration: Calibration,
    tokenizer: Tokenizer,
    experiment: Path,
    workload: str,
    *,
    rates: Sequence[float],
    configs: Sequence[tuple[str, str]],
    duration_s: float,
    seed: int,
) -> list[dict[str, float | str]]:
    """One row per (rate, config): simulated p95 TTFT (s), hit rate and shed rate."""
    exp, _raw = load_experiment(experiment)
    rows: list[dict[str, float | str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for rate in rates:
            path = Path(tmp) / f"{rate:g}.jsonl"
            write_trace(exp.workloads[workload].build(rate, duration_s, seed), path)
            requests = tokenize_trace(path, tokenizer, calibration.block_size)
            for name, spec in configs:
                candidate, admission = parse_config(spec)
                m = evaluate(candidate, requests, calibration, seed=0, admission=admission)
                rows.append({"rate": rate, "config": name, **m})
    return rows


def markdown(rows: Sequence[dict[str, float | str]]) -> str:
    """A rate × config table of p95 / hit / shed."""
    lines = ["| rate | config | sim p95 (ms) | sim hit | sim shed |", "|---|---|---|---|---|"]
    lines += [
        f"| {float(r['rate']):g} | {r['config']} | {float(r['p95_ttft_s']) * 1000:.0f} | "
        f"{float(r['hit_rate']):.1%} | {float(r['shed_rate']):.1%} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    from cachet.adapters.tokenizers import HfChatTokenizer  # noqa: PLC0415 - CLI-only adapter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    parser.add_argument("--config", action="append", required=True, metavar="NAME=SPEC")
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, help="also write the table here")
    args = parser.parse_args(argv)
    configs = [(name, spec) for name, _, spec in (c.partition("=") for c in args.config)]
    rows = sweep(
        load_calibration(args.calibration),
        HfChatTokenizer.from_dir(args.tokenizer_dir),
        args.experiment,
        args.workload,
        rates=args.rates,
        configs=configs,
        duration_s=args.duration,
        seed=args.seed,
    )
    text = markdown(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
