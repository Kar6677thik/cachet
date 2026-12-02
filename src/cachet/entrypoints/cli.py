"""Command line: ``cachet serve``, ``cachet stub-backend``, ``cachet version``."""

from pathlib import Path
from typing import Annotated

import structlog
import typer
import uvicorn

from cachet import __version__
from cachet.bootstrap import bootstrap, build_container
from cachet.config import load_settings
from cachet.entrypoints.api import create_app
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app

cli = typer.Typer(add_completion=False, no_args_is_help=True)

ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config")
]


@cli.command()
def version() -> None:
    """Print the version as a structured log line."""
    settings = load_settings()
    bootstrap(settings)
    structlog.get_logger(settings.service_name).info("cachet.version", version=__version__)


@cli.command()
def serve(
    config: ConfigOption = None,
    host: Annotated[str | None, typer.Option(help="Overrides config host")] = None,
    port: Annotated[int | None, typer.Option(help="Overrides config port")] = None,
) -> None:
    """Run the router."""
    settings = load_settings(config)
    bootstrap(settings)
    app = create_app(lambda: build_container(settings))
    uvicorn.run(
        app,
        host=host or settings.host,
        port=port or settings.port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=10,
    )


@cli.command("stub-backend")
def stub_backend(
    port: Annotated[int, typer.Option()] = 9001,
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    slots: Annotated[int, typer.Option(min=1)] = 4,
    base_ttft_ms: Annotated[float, typer.Option(min=0)] = 5.0,
    prefill_us_per_token: Annotated[float, typer.Option(min=0)] = 0.0,
    tpot_ms: Annotated[float, typer.Option(min=0)] = 0.0,
    tokens: Annotated[int, typer.Option(min=1)] = 16,
) -> None:
    """Run a fake llama-server (for overhead tests and demos without a model)."""
    settings = load_settings()
    bootstrap(settings)
    app = create_stub_app(
        StubConfig(
            slots=slots,
            base_ttft_s=base_ttft_ms / 1000,
            prefill_s_per_token=prefill_us_per_token / 1e6,
            tpot_s=tpot_ms / 1000,
            default_tokens=tokens,
        )
    )
    uvicorn.run(app, host=host, port=port, log_config=None, access_log=False)


def main() -> None:
    """Console-script entry point."""
    cli()
