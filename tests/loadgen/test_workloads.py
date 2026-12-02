import json
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from loadgen.trace import read_trace, write_trace
from loadgen.workloads import (
    AgenticSpec,
    ChatSpec,
    NoSharingSpec,
    agentic,
    chat,
    no_sharing,
    poisson_arrivals,
)


@given(st.floats(0.1, 50), st.floats(1, 100), st.integers(0, 2**32))
@settings(max_examples=50)
def test_poisson_arrivals_are_sorted_and_inside_the_window(
    rate: float, duration: float, seed: int
) -> None:
    times = poisson_arrivals(rate, duration, np.random.default_rng(seed))
    assert times == sorted(times)
    assert all(0 < t < duration for t in times)


def test_poisson_count_matches_rate_in_expectation() -> None:
    counts = [len(poisson_arrivals(5.0, 100.0, np.random.default_rng(s))) for s in range(30)]
    assert 480 < np.mean(counts) < 520  # E = 500, sd of the mean ≈ 4


def test_degenerate_rates_give_no_arrivals() -> None:
    assert poisson_arrivals(0, 10, np.random.default_rng(0)) == []
    assert poisson_arrivals(1, 0, np.random.default_rng(0)) == []


def test_agentic_is_seeded_and_shares_system_prompts() -> None:
    spec = AgenticSpec(n_prompts=3, system_words=50, user_words=5)
    a, b = agentic(spec, 5, 20, seed=1), agentic(spec, 5, 20, seed=1)
    assert a == b
    systems = {c.turns[0].messages[0]["content"] for c in a.conversations}
    assert len(systems) == 3
    users = {c.turns[0].messages[1]["content"] for c in a.conversations}
    assert len(users) > 3


def test_zipf_skews_prompt_popularity() -> None:
    trace = agentic(AgenticSpec(n_prompts=8, system_words=5, zipf_s=1.5), 20, 100, seed=3)
    counts = np.bincount([int(c.tags["prompt"]) for c in trace.conversations], minlength=8)
    assert counts[0] > 3 * counts[7]


def test_no_sharing_prompts_are_unique_from_the_first_token() -> None:
    trace = no_sharing(NoSharingSpec(system_words=20), 5, 20, seed=2)
    firsts = [c.turns[0].messages[0]["content"].split()[0] for c in trace.conversations]
    assert len(set(firsts)) == len(firsts)


def _write_sharegpt(path: Path) -> None:
    data = [
        {"conversations": [
            {"from": "human", "value": "q1"}, {"from": "gpt", "value": "a1"},
            {"from": "human", "value": "q2"}, {"from": "gpt", "value": "a2"},
        ]},
        {"conversations": [{"from": "gpt", "value": "starts with the model"}]},
        {"conversations": [{"from": "human", "value": "only"}, {"from": "gpt", "value": "x"}]},
    ]  # fmt: skip
    path.write_text(json.dumps(data), encoding="utf-8")


def test_chat_replays_history_turn_by_turn(tmp_path: Path) -> None:
    path = tmp_path / "sg.json"
    _write_sharegpt(path)
    trace = chat(ChatSpec(path=path, think_mean_s=1.0), rate=10, duration_s=10, seed=0)
    assert len(trace.conversations) == 2  # the malformed dialogue is skipped
    longest = max(trace.conversations, key=lambda c: len(c.turns))
    first, second = longest.turns
    assert [m["content"] for m in first.messages] == ["q1"]
    assert [m["content"] for m in second.messages] == ["q1", "a1", "q2"]
    assert first.think_s == 0
    assert second.think_s > 0


def test_chat_reads_lmsys_format_and_caps_prompt_size(tmp_path: Path) -> None:
    path = tmp_path / "lmsys.json"
    data = [{"conversation": [
        {"role": "user", "content": "x" * 10}, {"role": "assistant", "content": "y" * 10},
        {"role": "user", "content": "z" * 100}, {"role": "assistant", "content": "w"},
    ]}]  # fmt: skip
    path.write_text(json.dumps(data), encoding="utf-8")
    spec = ChatSpec(path=path, dataset_format="lmsys", max_prompt_chars=50)
    trace = chat(spec, rate=10, duration_s=10, seed=0)
    assert [len(c.turns) for c in trace.conversations] == [1]


def test_trace_round_trips_and_windows(tmp_path: Path) -> None:
    trace = agentic(AgenticSpec(n_prompts=2, system_words=5), 5, 20, seed=4)
    path = tmp_path / "t.jsonl"
    write_trace(trace, path)
    assert read_trace(path) == trace
    part = trace.window(5, 10)
    assert all(0 <= c.start_s < 5 for c in part.conversations)
    assert len(part.conversations) == sum(1 for c in trace.conversations if 5 <= c.start_s < 10)
    assert trace.requests == len(trace.conversations)


def test_chat_loader_tolerates_an_empty_dataset(tmp_path: Path) -> None:
    path = tmp_path / "e.json"
    path.write_text("[]", encoding="utf-8")
    assert chat(ChatSpec(path=path), 1, 10, 0).conversations == ()
