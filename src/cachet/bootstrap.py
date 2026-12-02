"""Composition root: the only module that constructs concrete adapters and wires them.

M0 has nothing to wire beyond logging; use cases and adapters are added here as they land.
"""

from cachet.config import Settings
from cachet.log import configure_logging


def bootstrap(settings: Settings) -> None:
    """Apply process-wide setup that every entry point needs before doing work."""
    configure_logging(level=settings.log_level, json_output=settings.log_json)
