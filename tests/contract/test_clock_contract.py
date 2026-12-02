"""Contract every ``Clock`` implementation must satisfy (Liskov: fakes and adapters alike)."""

from collections.abc import Callable

import pytest

from cachet.adapters.system_clock import SystemClock
from cachet.application.ports import Clock
from tests.fakes import FakeClock

CLOCKS: dict[str, Callable[[], Clock]] = {
    "system": SystemClock,
    "fake": FakeClock,
}


@pytest.fixture(params=sorted(CLOCKS))
def clock(request: pytest.FixtureRequest) -> Clock:
    factory = CLOCKS[request.param]
    return factory()


def test_monotonic_returns_float(clock: Clock) -> None:
    assert isinstance(clock.monotonic(), float)


def test_monotonic_never_goes_backwards(clock: Clock) -> None:
    readings = [clock.monotonic() for _ in range(1_000)]
    assert readings == sorted(readings)
