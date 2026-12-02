"""Process entry point. Parses config, bootstraps, and reports what it is.

The FastAPI app and Typer commands replace this in M1.
"""

import structlog

from cachet import __version__
from cachet.bootstrap import bootstrap
from cachet.config import Settings


def main() -> int:
    """Start Cachet; returns a process exit code."""
    settings = Settings()
    bootstrap(settings)
    structlog.get_logger(settings.service_name).info("cachet.start", version=__version__)
    return 0
