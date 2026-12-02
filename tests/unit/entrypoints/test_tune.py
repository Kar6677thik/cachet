import json
from pathlib import Path

import pytest
import yaml

from cachet.adapters.tokenizers import CharTokenizer
from cachet.entrypoints.tune import (
    DEFAULT,
    Calibration,
    evaluate,
    load_calibration,
    objective_value,
    report,
    search,
    tokenize_trace,
)
from cachet.simulation.model import ReplicaModel

CAL = Calibration(
    replicas=tuple(ReplicaModel(f"r{i}", 2, 200.0, 0.01, 2000) for i in range(3)),
    block_size=4,
    index_capacity_blocks=500,
)


def write_trace(path: Path, n: int, prompts: int, rate: float) -> Path:
    lines = [json.dumps({"workload": "agentic", "seed": 0})]
    for i in range(n):
        system = f"system prompt number {i % prompts} " * 30
        lines.append(json.dumps({
            "id": f"c{i}", "start_s": i / rate, "tags": {},
            "turns": [{"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": f"q{i}"}],
                       "max_tokens": 4, "think_s": 0.0}],
        }))  # fmt: skip
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_tokenize_trace_hashes_blocks(tmp_path: Path) -> None:
    reqs = tokenize_trace(write_trace(tmp_path / "t.jsonl", 4, 2, 1.0), CharTokenizer(), 4)
    assert len(reqs) == 4
    assert reqs[0].blocks[:20] == reqs[2].blocks[:20]  # same system prompt
    assert reqs[0].prompt_tokens > 0


def test_evaluate_prefix_aware_beats_round_robin_in_simulation(tmp_path: Path) -> None:
    reqs = tokenize_trace(write_trace(tmp_path / "t.jsonl", 60, 6, 2.0), CharTokenizer(), 4)
    tuned = evaluate(DEFAULT, reqs, CAL, seed=0, admission=False)
    rr = evaluate(None, reqs, CAL, seed=0, admission=False)
    assert tuned["hit_rate"] > rr["hit_rate"]
    assert tuned["p95_ttft_s"] <= rr["p95_ttft_s"]


def test_objective_penalises_shedding_above_the_limit() -> None:
    assert objective_value({"p95_ttft_s": 1.0, "shed_rate": 0.0}, 0.01) == 1.0
    assert objective_value({"p95_ttft_s": 1.0, "shed_rate": 0.02}, 0.01) == pytest.approx(11.0)


def test_search_and_report_are_reproducible(tmp_path: Path) -> None:
    train = tokenize_trace(write_trace(tmp_path / "a.jsonl", 40, 5, 2.0), CharTokenizer(), 4)
    held = tokenize_trace(write_trace(tmp_path / "b.jsonl", 40, 5, 2.5), CharTokenizer(), 4)
    best_a, history = search(train, CAL, trials=6, seed=1, max_shed=0.01, admission=True)
    best_b, _ = search(train, CAL, trials=6, seed=1, max_shed=0.01, admission=True)
    assert best_a == best_b
    assert len(history) == 6
    assert history[0]["prefix"] == DEFAULT.prefix  # the hand-set default is always trial 0
    out = report(
        best_a, CAL, {"train": train, "heldout": held}, seed=1, admission=True, max_shed=0.01
    )
    assert set(out["results"]) == {"tuned", "default_332", "round_robin"}
    assert "heldout" in out["generalisation_gap"]


def test_load_calibration(tmp_path: Path) -> None:
    path = tmp_path / "cal.yaml"
    path.write_text(yaml.safe_dump({
        "block_size": 16, "index_capacity_blocks": 875,
        "replicas": [{"id": "r0", "slots": 4, "prefill_tps": 100.0, "tpot_s": 0.05,
                      "host_cache_tokens": 14000, "speed": 1.0}],
    }), encoding="utf-8")  # fmt: skip
    cal = load_calibration(path)
    assert cal.replicas[0].prefill_tps == 100.0
    assert cal.index_capacity_blocks == 875
