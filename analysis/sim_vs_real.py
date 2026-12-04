"""Measure the simulator's error against real runs before trusting it for tuning.

Usage::

    uv run python -m analysis.sim_vs_real results/<exp>/<ts> \
        --calibration experiments/kaggle/calibration.yaml --tokenizer-dir <model dir>

Every run of the experiment (variant × workload × rate × repetition) is replayed in simulation.
The trace is regenerated exactly from the saved experiment config and seed, tokenized with the
model's tokenizer, and routed by the variant's own policy (and admission settings). Output, next
to the results:

* ``sim_vs_real.csv``: real and simulated p50/p95 TTFT and hit rate per run.
* ``sim_vs_real.md``: medians across repetitions, the simulator's error, ranking agreement and a
  token-count check.
  * Ranking: for every pair of variants the real runs clearly separate (their per-repetition
    p95 ranges do not overlap), whether the simulator orders them the same way. Pairs within
    run-to-run spread are reported as unresolved, not as agreement or disagreement.
  * Token count: the regenerated prompts are compared with the counts the replicas reported,
    which catches trace or tokenizer drift.

The simulator is only fit for tuning if it ranks configurations correctly; absolute error is
reported so readers can judge how far to trust simulated numbers.
"""

import argparse
import csv
import json
import math
import random
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from analysis.summarize import percentile
from cachet.application.ports import Tokenizer
from cachet.bootstrap import build_policy
from cachet.config import RoutingConfig
from cachet.domain.routing import RoutingPolicy
from cachet.entrypoints.tune import Calibration, load_calibration, tokenize_trace
from cachet.simulation.model import AdmissionModel, PoolSimulator, SimRequest, SimResult
from loadgen.experiment import Experiment, deep_merge
from loadgen.trace import write_trace

METRICS = ("ttft_p50", "ttft_p95", "hit_rate")


@dataclass(frozen=True, slots=True)
class RunKey:
    """One measured run."""

    variant: str
    workload: str
    rate: float
    rep: int


def routing_for(exp: Experiment, variant: str) -> tuple[RoutingConfig, AdmissionModel | None]:
    """The variant's effective routing and admission settings (base config + overrides)."""
    assert exp.router is not None  # noqa: S101 - callers skip experiments without a router
    merged = deep_merge(exp.router.base, exp.variants[variant])
    routing = RoutingConfig(**merged.get("routing", {}))
    adm = merged.get("admission", {})
    admission = (
        AdmissionModel(
            int(adm.get("max_queue", 64)),
            float(adm.get("max_wait_s", 2.0)),
            float(adm.get("oversubscription", 1.5)),
        )
        if adm.get("enabled")
        else None
    )
    return routing, admission


def sim_metrics(results: Sequence[SimResult], warmup_s: float) -> dict[str, float]:
    """Same definitions as ``summarize.run_metrics``: measured window only, served requests."""
    measured = [r for r in results if r.arrived_s >= warmup_s]
    served = [r for r in measured if r.ttft_s is not None]
    ttft = [r.ttft_s for r in served if r.ttft_s is not None]
    prompt = sum(r.prompt_tokens for r in served)
    return {
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "hit_rate": sum(r.cached_tokens for r in served) / prompt if prompt else math.nan,
    }


def pair_agreement(
    real: Mapping[str, Sequence[float]], sim: Mapping[str, float]
) -> tuple[int, int, int]:
    """``(agree, separated, unresolved)`` over every pair of variants.

    A pair is separated when its real per-repetition values do not overlap; the simulator
    agrees on it when its medians order the pair the same way.
    """
    agree = separated = unresolved = 0
    names = sorted(real)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if max(real[a]) < min(real[b]):
                separated += 1
                agree += int(sim[a] < sim[b])
            elif max(real[b]) < min(real[a]):
                separated += 1
                agree += int(sim[b] < sim[a])
            else:
                unresolved += 1
    return agree, separated, unresolved


def relative_error(sim: float, real: float) -> float:
    """``(sim - real) / real``; NaN when the real value is zero or missing."""
    return (sim - real) / real if real and not math.isnan(real) else math.nan


def policy_factory(routing: RoutingConfig) -> Callable[[], RoutingPolicy]:
    """A fresh policy for each simulation, seeded like the real router."""

    def make() -> RoutingPolicy:
        return build_policy(routing, random.Random(routing.seed))  # noqa: S311 - tie-breaks

    return make


def simulate(
    requests: Sequence[SimRequest],
    calibration: Calibration,
    policy: Callable[[], RoutingPolicy],
    admission: AdmissionModel | None,
) -> list[SimResult]:
    """One simulated run of ``requests`` on the calibrated pool."""
    sim = PoolSimulator(
        replicas=calibration.replicas,
        policy_factory=policy,
        block_size=calibration.block_size,
        index_capacity_blocks=calibration.index_capacity_blocks,
        admission=admission,
    )
    return sim.run(requests)


def compare(
    result_dir: Path, calibration: Calibration, tokenizer: Tokenizer
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Per-run real vs simulated metrics, plus prompt-token agreement counts."""
    exp = Experiment(**json.loads((result_dir / "experiment.json").read_text(encoding="utf-8")))
    manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
    saturation = manifest.get("saturation_rps")
    real: dict[RunKey, dict[str, float]] = {}
    with (result_dir / "runs.csv").open(encoding="utf-8", newline="") as fh:
        for rec in csv.DictReader(fh):
            key = RunKey(rec["variant"], rec["workload"], float(rec["rate"]), int(rec["rep"]))
            real[key] = {m: float(rec[m]) for m in METRICS}
    rows: list[dict[str, Any]] = []
    tokens = {"checked": 0, "mismatched": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for variant in exp.variants:
            if exp.router is None or "_direct" in exp.variants[variant]:
                continue
            routing, admission = routing_for(exp, variant)
            for workload in exp.workloads:
                for fraction in exp.rates:
                    scale = saturation if exp.rate_unit == "saturation" else 1.0
                    rate = round(fraction * scale, 3)  # as loadgen bench rounds it
                    for rep in range(exp.reps):
                        key = RunKey(variant, workload, rate, rep)
                        if key not in real:
                            continue
                        seed = exp.trace_seed(workload, fraction, rep)
                        trace = exp.workloads[workload].build(rate, exp.duration_s, seed)
                        path = Path(tmp) / f"{variant}-{workload}-{rate:g}-{rep}.jsonl"
                        write_trace(trace, path)
                        requests = tokenize_trace(path, tokenizer, calibration.block_size)
                        _check_tokens(result_dir, key, requests, tokens)
                        results = simulate(
                            requests,
                            calibration,
                            policy_factory(routing),
                            admission,
                        )
                        simulated = sim_metrics(results, exp.warmup_s)
                        row: dict[str, Any] = {
                            "variant": variant, "workload": workload, "rate": rate, "rep": rep,
                        }  # fmt: skip
                        for m in METRICS:
                            row[f"real_{m}"] = real[key][m]
                            row[f"sim_{m}"] = simulated[m]
                        rows.append(row)
    return rows, tokens


def _check_tokens(
    result_dir: Path, key: RunKey, requests: Sequence[SimRequest], tokens: dict[str, int]
) -> None:
    path = result_dir / "runs" / key.variant / key.workload / f"rate-{key.rate:g}"
    path = path / f"rep-{key.rep}.parquet"
    if not path.exists():
        return
    expected = {(r.conversation, r.turn): r.prompt_tokens for r in requests}
    for rec in pq.read_table(path).to_pylist():
        reported = rec.get("prompt_tokens")
        ours = expected.get((rec["conversation_id"], rec["turn"]))
        if reported is None or ours is None:
            continue
        tokens["checked"] += 1
        tokens["mismatched"] += int(reported != ours)


def markdown(rows: Sequence[Mapping[str, Any]], tokens: Mapping[str, int]) -> str:
    """Medians across repetitions, error, and ranking agreement per workload and rate."""
    groups: dict[tuple[str, float, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["workload"], float(r["rate"]), r["variant"])].append(r)

    def med(items: Sequence[Mapping[str, Any]], col: str) -> float:
        values = [float(i[col]) for i in items if not math.isnan(float(i[col]))]
        return statistics.median(values) if values else math.nan

    lines = [
        (
            "| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | "
            "real p50 (ms) | sim p50 (ms) | real hit | sim hit |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_rate: dict[tuple[str, float], tuple[dict[str, list[float]], dict[str, float]]] = {}
    for (workload, rate, variant), items in sorted(groups.items()):
        real95, sim95 = med(items, "real_ttft_p95"), med(items, "sim_ttft_p95")
        real_reps, sim_order = by_rate.setdefault((workload, rate), ({}, {}))
        real_reps[variant] = [float(i["real_ttft_p95"]) for i in items]
        sim_order[variant] = sim95
        lines.append(
            f"| {workload} | {rate:g} | {variant} | {real95 * 1000:.0f} | {sim95 * 1000:.0f} | "
            f"{relative_error(sim95, real95) * 100:+.0f}% | "
            f"{med(items, 'real_ttft_p50') * 1000:.0f} | {med(items, 'sim_ttft_p50') * 1000:.0f} | "
            f"{med(items, 'real_hit_rate'):.1%} | {med(items, 'sim_hit_rate'):.1%} |"
        )
    lines += [
        "",
        "Ranking agreement on p95 (pairs of variants the real runs clearly separate):",
        "",
    ]
    totals = [0, 0, 0]
    for (workload, rate), (real_reps, sim_order) in sorted(by_rate.items()):
        if len(real_reps) < 2:  # noqa: PLR2004 - a ranking needs two variants
            continue
        agree, separated, unresolved = pair_agreement(real_reps, sim_order)
        totals = [totals[0] + agree, totals[1] + separated, totals[2] + unresolved]
        lines.append(
            f"- {workload} @ {rate:g} req/s: {agree} of {separated} separated pairs in the same "
            f"order; {unresolved} within run-to-run spread"
        )
    lines.append(
        f"- **all:** {totals[0]} of {totals[1]} separated pairs in the same order; "
        f"{totals[2]} within run-to-run spread"
    )
    checked, bad = tokens.get("checked", 0), tokens.get("mismatched", 0)
    lines += [
        "",
        (
            f"Prompt tokens: {checked - bad} of {checked} regenerated prompts match the "
            "replicas' reported counts."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    from cachet.adapters.tokenizers import HfChatTokenizer  # noqa: PLC0415 - CLI-only adapter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    calibration = load_calibration(args.calibration)
    rows, tokens = compare(
        args.result_dir, calibration, HfChatTokenizer.from_dir(args.tokenizer_dir)
    )
    if not rows:
        msg = f"no comparable runs under {args.result_dir}"
        raise SystemExit(msg)
    with (args.result_dir / "sim_vs_real.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = markdown(rows, tokens)
    (args.result_dir / "sim_vs_real.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
