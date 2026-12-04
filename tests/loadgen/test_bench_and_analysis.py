"""Experiment parsing, the bench loop end to end (in-process stub replica), and the analysis."""

import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from analysis.summarize import aggregate, load_runs, markdown, run_metrics
from analysis.summarize import main as summarize_main
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app
from loadgen.bench import peak_rss_kib, resolve_executable, run_experiment
from loadgen.experiment import Experiment, WorkloadConfig, deep_merge, load_experiment

AGENTIC = {"kind": "agentic", "params": {"n_prompts": 2, "system_words": 40, "user_words": 4,
                                         "max_tokens": 3}}  # fmt: skip


def experiment(**overrides: object) -> dict[str, Any]:
    return {
        "name": "t",
        "target": "http://stub",
        "workloads": {"agentic": AGENTIC},
        "rates": [20.0],
        "reps": 2,
        "duration_s": 0.5,
        "warmup_s": 0.1,
    } | overrides


def test_experiment_needs_exactly_one_target() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        Experiment(**experiment(target=None))
    with pytest.raises(ValidationError, match="exactly one"):
        Experiment(**experiment(router={"command": ["x"]}))


def test_trace_seed_ignores_the_variant_but_not_the_run() -> None:
    exp = Experiment(**experiment(variants={"a": {}, "b": {}}))
    seeds = {exp.trace_seed("agentic", r, k) for r in (1.0, 2.0) for k in range(3)}
    assert len(seeds) == 6


def test_deep_merge_overrides_nested_keys_and_replaces_lists() -> None:
    base = {"routing": {"policy": "round_robin", "seed": 1}, "replicas": [1, 2]}
    merged = deep_merge(base, {"routing": {"policy": "random"}, "replicas": [3]})
    assert merged == {"routing": {"policy": "random", "seed": 1}, "replicas": [3]}
    assert base["routing"] == {"policy": "round_robin", "seed": 1}


def test_load_experiment_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "e.yaml"
    path.write_text(json.dumps(experiment()), encoding="utf-8")  # JSON is valid YAML
    exp, raw = load_experiment(path)
    assert exp.reps == 2
    assert raw["name"] == "t"


def test_workload_config_builds_each_kind(tmp_path: Path) -> None:
    data = tmp_path / "d.json"
    data.write_text(json.dumps([{"conversations": [{"from": "human", "value": "q"},
                                                   {"from": "gpt", "value": "a"}]}]))  # fmt: skip
    assert WorkloadConfig(kind="nosharing").build(5, 2, 0).workload == "nosharing"
    assert WorkloadConfig(kind="chat", params={"path": str(data)}).build(5, 2, 0).workload == "chat"


async def test_bench_writes_raw_runs_manifest_and_summary(tmp_path: Path) -> None:
    exp_raw = experiment()
    exp = Experiment(**exp_raw)
    stub = httpx.ASGITransport(app=create_stub_app(StubConfig(base_ttft_s=0, slots=8)))
    out = await run_experiment(exp, exp_raw, tmp_path, argv=["test"], transport=stub)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["name"] == "t"
    assert "finished_utc" in manifest
    assert len(list((out / "runs").rglob("*.parquet"))) == 2

    runs = load_runs(out)
    assert {r["rep"] for r in runs} == {0, 1}
    assert all(r["error_rate"] == 0 for r in runs)
    # stub replica caches prompts per slot, so a shared system prompt is reused
    assert all(r["hit_rate"] > 0 for r in runs)

    summarize_main([str(out)])
    assert (out / "summary.md").read_text().startswith("| workload |")


def row(**kw: object) -> dict[str, Any]:
    base = {"warmup_s": 1.0, "scheduled_s": 2.0, "sent_s": 2.0, "status": 200, "ttft_s": 0.1,
            "e2e_s": 0.5, "completion_tokens": 5, "prompt_tokens": 100, "cached_tokens": 50,
            "replica": "r0"}  # fmt: skip
    return base | kw


def test_run_metrics_excludes_warmup_and_normalises_by_capacity() -> None:
    rows = [
        row(scheduled_s=0.5, ttft_s=99.0),  # warm-up: ignored
        row(replica="r0"),
        row(replica="r1"),
        row(replica="r1"),
        row(status=429, ttft_s=None, replica=None),
    ]
    m = run_metrics(rows, {"r0": 1, "r1": 2})
    assert m["requests"] == 4
    assert m["ttft_p99"] == pytest.approx(0.1)
    assert m["shed_rate"] == 0.25
    assert m["error_rate"] == 0
    assert m["hit_rate"] == 0.5
    assert m["imbalance_cv"] == 0  # r1 got twice r0's requests with twice the slots
    assert m["tpot_p50"] == pytest.approx(0.1)


def test_offered_rate_counts_realised_arrivals_in_the_measured_window() -> None:
    rows = [row(scheduled_s=0.5)] + [row(scheduled_s=1.0 + k * 0.5) for k in range(5)]
    assert run_metrics(rows, {})["offered_per_s"] == pytest.approx(5 / 2.0)
    assert math.isnan(run_metrics([row()], {})["offered_per_s"])


def test_aggregate_reports_median_and_range_and_markdown_deltas() -> None:
    def run(variant: str, rep: int, p95: float) -> dict[str, Any]:
        names = ("requests", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p95", "e2e_p50",
                 "e2e_p99", "req_per_s", "tok_per_s", "hit_rate", "imbalance_cv", "shed_rate",
                 "error_rate", "late_p99")  # fmt: skip
        metrics = dict.fromkeys(names, 1.0)
        return (
            {"variant": variant, "workload": "w", "rate": 1.0, "rep": rep}
            | metrics
            | {"ttft_p95": p95}
        )

    runs = [run("round_robin", k, v) for k, v in enumerate((1.0, 2.0, 3.0))]
    runs += [run("better", k, v) for k, v in enumerate((0.5, 1.0, math.nan))]
    summary = aggregate(runs)
    best = next(s for s in summary if s["variant"] == "better")
    assert (best["ttft_p95"], best["ttft_p95_min"], best["ttft_p95_max"]) == (0.75, 0.5, 1.0)
    table = markdown(summary, "round_robin")
    assert "-62.5%" in table  # 0.75 vs median 2.0


async def test_direct_variant_bypasses_the_router(tmp_path: Path) -> None:
    exp_raw = experiment(
        target=None,
        router={"command": ["never-started"]},
        variants={"direct": {"_direct": "http://stub"}},
        reps=1,
    )
    stub = httpx.ASGITransport(app=create_stub_app(StubConfig(base_ttft_s=0)))
    out = await run_experiment(Experiment(**exp_raw), exp_raw, tmp_path, transport=stub)
    assert [p.parent.parent.parent.name for p in (out / "runs").rglob("*.parquet")] == ["direct"]


async def test_faults_fire_during_the_run_and_are_logged(tmp_path: Path) -> None:
    exp_raw = experiment(
        reps=1,
        duration_s=0.3,
        faults=[{"at_s": 0.05, "command": [sys.executable, "-c", "pass"], "label": "noop"}],
    )
    stub = httpx.ASGITransport(app=create_stub_app(StubConfig(base_ttft_s=0)))
    out = await run_experiment(Experiment(**exp_raw), exp_raw, tmp_path, transport=stub)
    entries = [
        json.loads(line)
        for p in (out / "logs").glob("*-faults.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert [e["label"] for e in entries] == ["noop"]
    assert entries[0]["exit"] == 0
    assert entries[0]["fired_s"] >= 0.05


async def test_a_fault_still_running_at_run_end_is_finished_and_logged(tmp_path: Path) -> None:
    slow = [sys.executable, "-c", "import time; time.sleep(0.6)"]
    exp_raw = experiment(
        reps=1,
        duration_s=0.2,
        warmup_s=0.0,
        faults=[
            {"at_s": 0.0, "command": slow, "label": "slow"},
            {"at_s": 30.0, "command": [sys.executable, "-c", "pass"], "label": "never"},
        ],
    )
    stub = httpx.ASGITransport(app=create_stub_app(StubConfig(base_ttft_s=0)))
    out = await run_experiment(Experiment(**exp_raw), exp_raw, tmp_path, transport=stub)
    (log_path,) = list((out / "logs").glob("*-faults.jsonl"))
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [(e["label"], e["exit"], e.get("after_run_end")) for e in entries] == [("slow", 0, True)]
    assert entries[0]["done_s"] >= 0.6


async def test_saturation_relative_rates_are_scaled_and_recorded(tmp_path: Path) -> None:
    exp_raw = experiment(rate_unit="saturation", rates=[0.5], reps=1)
    stub = httpx.ASGITransport(app=create_stub_app(StubConfig(base_ttft_s=0)))
    exp = Experiment(**exp_raw)
    with pytest.raises(ValueError, match="saturation"):
        await run_experiment(exp, exp_raw, tmp_path, transport=stub)
    out = await run_experiment(exp, exp_raw, tmp_path, transport=stub, saturation_rps=40.0)
    (path,) = list((out / "runs").rglob("*.parquet"))
    assert path.parent.name == "rate-20"
    row = __import__("pyarrow.parquet", fromlist=["x"]).read_table(path).to_pylist()[0]
    assert (row["rate"], row["rate_fraction"]) == (20.0, 0.5)
    assert json.loads((out / "manifest.json").read_text())["saturation_rps"] == 40.0


def test_resolve_executable_keeps_venv_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A venv's bin/python is a symlink to the base interpreter; following it would start the
    # router outside the venv, where cachet is not installed.
    target = tmp_path / "base-python"
    target.write_text("")
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("creating symlinks needs extra privileges on this platform")
    monkeypatch.chdir(tmp_path)
    assert resolve_executable("venv/bin/python") == str(link)


def test_resolve_executable_looks_up_bare_names() -> None:
    assert resolve_executable(Path(sys.executable).name) != ""
    assert resolve_executable("no-such-command-xyz") == "no-such-command-xyz"


def test_peak_rss_reads_vmhwm_and_is_none_without_proc(tmp_path: Path) -> None:
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "status").write_text("Name:\tpython\nVmHWM:\t  123456 kB\n")
    assert peak_rss_kib(42, tmp_path) == 123456
    assert peak_rss_kib(7, tmp_path) is None
