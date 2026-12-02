"""Command line: ``cachet serve | stub-backend | tune | version``."""

import json
from pathlib import Path
from typing import Annotated

import structlog
import typer
import uvicorn
import yaml

from cachet import __version__
from cachet.adapters.tokenizers import HfChatTokenizer
from cachet.bootstrap import bootstrap, build_container
from cachet.config import load_settings
from cachet.entrypoints.api import create_app
from cachet.entrypoints.stub_backend import StubConfig, create_stub_app
from cachet.entrypoints.tune import load_calibration, report, search, tokenize_trace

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


@cli.command()
def tune(
    train: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="training trace")],
    calibration: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    tokenizer_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option(help="directory for the report")],
    holdout: Annotated[list[str] | None, typer.Option(help="name=trace.jsonl, repeatable")] = None,
    trials: Annotated[int, typer.Option(min=1)] = 100,
    seed: Annotated[int, typer.Option()] = 0,
    max_shed: Annotated[float, typer.Option(min=0, max=1)] = 0.01,
    admission: Annotated[bool, typer.Option(help="also tune admission thresholds")] = True,
) -> None:
    """Auto-tune scorer weights (and admission) in simulation, validate on held-out traces."""
    settings = load_settings()
    bootstrap(settings)
    cal = load_calibration(calibration)
    tok = HfChatTokenizer.from_dir(tokenizer_dir)
    traces = {"train": tokenize_trace(train, tok, cal.block_size)}
    for item in holdout or []:
        name, _, path = item.partition("=")
        traces[name] = tokenize_trace(Path(path), tok, cal.block_size)
    best, history = search(
        traces["train"], cal, trials=trials, seed=seed, max_shed=max_shed, admission=admission
    )
    summary = report(best, cal, traces, seed=seed, admission=admission, max_shed=max_shed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trials.jsonl").write_text(
        "".join(json.dumps(h) + "\n" for h in history), encoding="utf-8"
    )
    (out / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    router_fragment = {
        "routing": {
            "policy": "weighted_scorer",
            "weights": {"prefix": best.prefix, "queue": best.queue, "kv": best.kv},
        },
        "admission": {
            "enabled": admission,
            "oversubscription": best.oversubscription,
            "max_wait_s": best.max_wait_s,
            "max_queue": best.max_queue,
        },
    }
    (out / "tuned-router.yaml").write_text(yaml.safe_dump(router_fragment), encoding="utf-8")
    structlog.get_logger("cachet.tune").info("tune.done", out=str(out), **summary["best"])
