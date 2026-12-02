from hypothesis import given
from hypothesis import strategies as st

from cachet.domain.outlier import OutlierDetector, OutlierPolicy

POLICY = OutlierPolicy(consecutive_failures=3, error_rate=0.5, window_s=10, min_requests=6,
                       base_ejection_s=10, max_ejection_s=40, max_ejected_fraction=0.5)  # fmt: skip


def detector(*ids: str) -> OutlierDetector:
    d = OutlierDetector(POLICY)
    d.set_replicas(set(ids or ("a", "b", "c", "d")))
    return d


def test_consecutive_failures_eject_and_success_resets_the_streak() -> None:
    d = detector()
    assert not d.record("a", ok=False, now=0)
    assert not d.record("a", ok=False, now=0)
    assert not d.record("a", ok=True, now=0)  # streak reset
    assert not d.record("a", ok=False, now=0)
    assert not d.record("a", ok=False, now=0)
    assert d.record("a", ok=False, now=1)
    assert d.is_ejected("a", 10.9)
    assert not d.is_ejected("a", 11.0)


def test_error_rate_ejects_only_with_enough_requests() -> None:
    d = detector()
    for i in range(5):
        assert not d.record("a", ok=i % 2 == 0, now=i)  # 5 requests: below min_requests
    assert d.record("a", ok=False, now=5)  # 6th: 3 of 6 failed = 50%


def test_ejection_time_doubles_and_is_capped() -> None:
    d = detector()
    now = 0.0
    durations = []
    for _ in range(4):
        for _ in range(3):
            d.record("a", ok=False, now=now)
        start = now
        while d.is_ejected("a", now):
            now += 1
        durations.append(now - start)
    assert durations == [10, 20, 40, 40]


def test_never_ejects_more_than_the_allowed_fraction() -> None:
    d = detector("a", "b", "c", "d")
    for rid in "abc":
        for _ in range(3):
            d.record(rid, ok=False, now=0)
    assert sum(d.is_ejected(r, 0) for r in "abcd") == 2


def test_unknown_replicas_are_ignored() -> None:
    d = detector("a")
    assert not d.record("zzz", ok=False, now=0)
    assert not d.is_ejected("zzz", 0)
    d.set_replicas({"b"})
    assert not d.record("a", ok=False, now=0)


@given(st.lists(st.booleans(), max_size=200))
def test_ejected_count_bound_holds_for_any_outcome_sequence(outcomes: list[bool]) -> None:
    d = detector("a", "b")
    for i, ok in enumerate(outcomes):
        d.record("ab"[i % 2], ok=ok, now=i * 0.1)
        assert sum(d.is_ejected(r, i * 0.1) for r in "ab") <= 1
