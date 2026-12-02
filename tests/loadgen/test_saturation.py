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
