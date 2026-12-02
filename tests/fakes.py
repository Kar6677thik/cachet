"""In-memory fakes for ports. Preferred over mocks: they behave, so tests assert outcomes."""


class FakeClock:
    """A ``Clock`` that only moves when a test advances it."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            msg = "a monotonic clock cannot go backwards"
            raise ValueError(msg)
        self._now += seconds
