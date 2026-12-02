import time


class SystemClock:
    """Production ``Clock``: the OS monotonic clock."""

    def monotonic(self) -> float:
        """Seconds from the OS monotonic origin."""
        return time.monotonic()
