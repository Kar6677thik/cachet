"""Ports: the interfaces use cases depend on. Adapters implement them.

Each port is added with its first use case; the planned set is in docs/design.md (section 5).
``Clock`` lands first because health checks, staleness and admission deadlines all need it.
"""

from typing import Protocol


class Clock(Protocol):
    """Monotonic time source, injected so tests control time instead of sleeping."""

    def monotonic(self) -> float:
        """Seconds from an arbitrary fixed origin; never goes backwards."""
        ...
