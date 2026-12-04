from analysis.decision_time import markdown, measure
from cachet.adapters.tokenizers import CharTokenizer


def test_measures_every_policy_and_planning_steps() -> None:
    result = measure(CharTokenizer(), requests=5, repeats=2, seed=1)
    assert set(result["decision"]) == {
        "consistent_hash", "least_requests", "random", "round_robin", "weighted_scorer"
    }  # fmt: skip
    assert all(r["n"] == 10 and r["p99_us"] >= r["p50_us"] for r in result["decision"].values())
    assert result["tokenize"]["n"] == 5
    result |= {"commit": "abc1234", "host": {"machine": "x", "cpus": 1, "python": "3.12"}}
    assert "| weighted_scorer |" in markdown(result)
