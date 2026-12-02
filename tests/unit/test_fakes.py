import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.fakes import FakeClock

steps = st.lists(st.floats(min_value=0, max_value=1e6, allow_nan=False), max_size=50)


@given(start=st.floats(min_value=0, max_value=1e9, allow_nan=False), advances=steps)
def test_fake_clock_is_monotonic_under_any_advance_sequence(
    start: float, advances: list[float]
) -> None:
    clock = FakeClock(start)
    previous = clock.monotonic()
    for seconds in advances:
        clock.advance(seconds)
        assert clock.monotonic() >= previous
        previous = clock.monotonic()


def test_fake_clock_rejects_going_backwards() -> None:
    with pytest.raises(ValueError, match="backwards"):
        FakeClock().advance(-1)
