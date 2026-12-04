"""Simulator calibration (analysis/calibrate.py) and the sim-vs-real comparison helpers."""

import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from analysis.calibrate import calibrate, theil_sen
from analysis.sim_sweep import parse_config
from analysis.sim_vs_real import pair_agreement, relative_error, routing_for, sim_metrics
from cachet.simulation.model import SimResult
from loadgen.experiment import Experiment

OVERHEAD_S = 0.1
PREFILL_TPS = {"fast": 2000.0, "slow": 1000.0}


def test_theil_sen_recovers_a_line_despite_queued_outliers() -> None:
    points = [(float(u), OVERHEAD_S + u / 2000) for u in range(0, 2000, 100)]
    points += [(500.0, 5.0), (900.0, 7.0)]  # two requests that queued behind others
    slope, intercept = theil_sen(points)
    assert 1 / slope == pytest.approx(2000, rel=0.01)
    assert intercept == pytest.approx(OVERHEAD_S, abs=0.005)
    with pytest.raises(ValueError, match="distinct"):
        theil_sen([(1.0, 1.0), (1.0, 2.0)])


def _write_runs(result_dir: Path) -> None:
    rows = []
    for rate in (1.0, 2.0):
        for rid, tps in PREFILL_TPS.items():
            for i in range(20):
                uncached = 40 + i * 90
                slow_down = 1.0 if rate == 1.0 else 3.0  # the higher rate must be ignored
                rows.append({
                    "rate": rate, "status": 200, "replica": rid, "itl_s": [0.02, 0.02],
                    "prompt_tokens": uncached + 160, "cached_tokens": 160,
                    "ttft_s": slow_down * (OVERHEAD_S + uncached / tps),
                })  # fmt: skip
    path = result_dir / "runs" / "round_robin" / "agentic" / "rate-1" / "rep-0.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    (result_dir / "configs").mkdir()
    config = {"replicas": [{"id": "fast", "slots": 16, "cache_tokens": 8192},
                           {"id": "slow", "slots": 8, "cache_tokens": 4096}]}  # fmt: skip
    (result_dir / "configs" / "round_robin.yaml").write_text(yaml.safe_dump(config))


def test_calibration_fits_the_lowest_rate_and_reads_replica_settings(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    data = calibrate(
        tmp_path, "round_robin", min_uncached=200, block_size=16, host_cache_tokens=1,
        slots=1, cache="blocks", devices={"slow": "gpu0"},
    )  # fmt: skip
    replicas = {r["id"]: r for r in data["replicas"]}
    assert data["rate"] == 1.0
    assert replicas["fast"]["prefill_tps"] == pytest.approx(2000, rel=0.01)
    assert replicas["slow"]["prefill_tps"] == pytest.approx(1000, rel=0.01)
    assert replicas["fast"]["ttft_overhead_s"] == pytest.approx(OVERHEAD_S, abs=0.001)
    assert (replicas["fast"]["slots"], replicas["slow"]["host_cache_tokens"]) == (16, 4096)
    assert (replicas["slow"]["device"], replicas["fast"]["device"]) == ("gpu0", "")
    assert replicas["fast"]["cache"] == "blocks"
    assert data["index_capacity_blocks"] == 4096 // 16  # smallest cache, conservatively


def test_calibration_without_runs_names_the_variant(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="least_requests"):
        calibrate(tmp_path, "least_requests", min_uncached=1, block_size=16,
                  host_cache_tokens=1, slots=1)  # fmt: skip


def test_ranking_only_scores_pairs_the_real_runs_separate() -> None:
    real = {"a": [1.0, 1.1], "b": [2.0, 2.1], "c": [1.05, 1.2]}
    sim = {"a": 1.0, "b": 2.0, "c": 3.0}
    # a<b separated and agreed; c<b separated but the simulator puts c last; a~c overlap
    assert pair_agreement(real, sim) == (1, 2, 1)


def test_sim_metrics_drop_the_warmup_window_and_shed_requests() -> None:
    results = [
        SimResult("w", 0, "r", 9.0, 9.5, 0, 100, arrived_s=1.0),  # warm-up: ignored
        SimResult("a", 0, "r", 0.2, 0.3, 50, 100, arrived_s=40.0),
        SimResult("b", 0, None, None, None, 0, 100, shed=True, arrived_s=41.0),
    ]
    metrics = sim_metrics(results, warmup_s=30.0)
    assert metrics["ttft_p95"] == pytest.approx(0.2)
    assert metrics["hit_rate"] == pytest.approx(0.5)
    assert math.isnan(relative_error(1.0, 0.0))
    assert relative_error(1.5, 1.0) == pytest.approx(0.5)


def test_routing_for_merges_variant_overrides_and_admission() -> None:
    exp = Experiment.model_validate(
        {
            "name": "t",
            "router": {
                "command": ["x"],
                "base": {"routing": {"seed": 7, "policy": "round_robin"}},
            },
            "variants": {
                "rr": {},
                "adm": {
                    "routing": {"policy": "weighted_scorer", "weights": {"prefix": 1.0}},
                    "admission": {"enabled": True, "max_queue": 8, "max_wait_s": 1.5},
                },
            },
            "workloads": {"agentic": {"kind": "agentic"}},
            "rates": [1.0],
        }
    )
    rr, no_admission = routing_for(exp, "rr")
    scorer, admission = routing_for(exp, "adm")
    assert (rr.policy, rr.seed, no_admission) == ("round_robin", 7, None)
    assert (scorer.policy, scorer.seed, scorer.weights) == ("weighted_scorer", 7, {"prefix": 1.0})
    assert admission is not None
    assert (admission.max_queue, admission.max_wait_s, admission.oversubscription) == (8, 1.5, 1.5)


def test_sim_sweep_parses_configs() -> None:
    assert parse_config("rr") == (None, False)
    scorer, admission = parse_config("3:5:2+adm")
    assert scorer is not None
    assert (scorer.prefix, scorer.queue, scorer.kv, scorer.oversubscription, admission) == (
        3.0, 5.0, 2.0, 1.0, True,
    )  # fmt: skip
    for bad in ("rr+adm", "3:3", "3:3:2+fast"):
        with pytest.raises(ValueError, match=r"admission|prefix:queue:kv|flag"):
            parse_config(bad)
