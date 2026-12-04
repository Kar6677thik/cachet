import math

import pytest

from analysis.saturation import saturation


def row(rate: float, achieved: float, p95: float) -> dict[str, float]:
    return {"rate": rate, "req_per_s": achieved, "ttft_p95": p95}


def test_highest_rate_that_keeps_up_without_latency_blowup() -> None:
    rows = [row(2, 2.0, 0.2), row(4, 3.9, 0.3), row(8, 7.5, 0.7), row(16, 9.0, 5.0)]
    assert saturation(rows)["saturation_rps"] == 8


def test_latency_blowup_disqualifies_even_if_throughput_keeps_up() -> None:
    rows = [row(2, 2.0, 0.2), row(4, 4.0, 0.9)]  # 4.5x the baseline p95
    assert saturation(rows)["saturation_rps"] == 2


def test_none_when_even_the_lowest_rate_fails_and_rejects_empty() -> None:
    assert saturation([row(2, 1.0, 0.2)])["saturation_rps"] is None
    assert saturation([row(2, 2.0, math.nan)])["saturation_rps"] is None
    with pytest.raises(ValueError, match="no rows"):
        saturation([])


def test_keep_up_is_judged_against_realised_arrivals_when_known() -> None:
    # The Poisson draw at rate 2 produced only 1.6 req/s; serving all of it is keeping up.
    rows = [row(2, 1.6, 0.2) | {"offered_per_s": 1.6}, row(4, 2.5, 0.3) | {"offered_per_s": 4.0}]
    assert saturation(rows)["saturation_rps"] == 2
    assert saturation([row(2, 1.6, 0.2)])["saturation_rps"] is None  # nominal fallback


def test_chat_rates_count_conversations_but_keep_up_counts_requests() -> None:
    rows = [
        row(0.5, 1.9, 0.4) | {"offered_per_s": 2.0},
        row(1.0, 2.6, 0.9) | {"offered_per_s": 4.0},
    ]
    assert saturation(rows)["saturation_rps"] == 0.5
