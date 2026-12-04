"""``loadgen trace | run | bench``."""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Annotated

import structlog
import typer

from loadgen.affinity import pin
from loadgen.bench import run_experiment, summarize_run
from loadgen.experiment import WorkloadConfig, load_experiment
from loadgen.records import write_records
from loadgen.runner import RunConfig, replay
from loadgen.trace import read_trace, write_trace

cli = typer.Typer(add_completion=False, no_args_is_help=True)
log = structlog.get_logger("loadgen")


def _configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


@cli.command()
def trace(
    workload: Annotated[str, typer.Option(help="agentic or nosharing, or a workload name")],
    rate: Annotated[float, typer.Option(min=0)],
    duration: Annotated[float, typer.Option(min=0)],
    out: Annotated[Path, typer.Option()],
    seed: Annotated[int, typer.Option()] = 1,
    experiment: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="take the named workload from this file"),
    ] = None,
) -> None:
    """Generate a trace file: a default workload, or one defined in an experiment file.

    With ``--experiment``, the trace uses exactly the workload parameters the experiment ran
    (how tuning traces match the measured workload).
    """
    _configure_logging()
    if experiment is not None:
        exp, _raw = load_experiment(experiment)
        if workload not in exp.workloads:
            msg = f"{experiment} has no workload {workload!r} (has {sorted(exp.workloads)})"
            raise typer.BadParameter(msg)
        config = exp.workloads[workload]
    elif workload in {"agentic", "nosharing"}:
        config = WorkloadConfig.model_validate({"kind": workload})
    else:
        msg = "without --experiment, --workload must be agentic or nosharing"
        raise typer.BadParameter(msg)
    built = config.build(rate, duration, seed)
    write_trace(built, out)
    log.info(
        "trace.written",
        path=str(out),
        conversations=len(built.conversations),
        requests=built.requests,
    )


@cli.command()
def run(
    target: Annotated[str, typer.Option(help="Base URL, e.g. http://127.0.0.1:8080")],
    trace_file: Annotated[Path, typer.Option("--trace", exists=True, dir_okay=False)],
    out: Annotated[Path, typer.Option(help="Parquet file to write")],
    warmup: Annotated[float, typer.Option(min=0)] = 0.0,
    label: Annotated[str, typer.Option(help="Stored in the variant column")] = "adhoc",
) -> None:
    """Replay one trace against one endpoint."""
    _configure_logging()
    loaded = read_trace(trace_file)
    records = asyncio.run(replay(loaded, RunConfig(target=target, seed=loaded.seed)))
    meta: dict[str, str | int | float] = {
        "experiment": "adhoc",
        "variant": label,
        "workload": loaded.workload,
        "rate": 0.0,
        "rep": 0,
        "seed": loaded.seed,
        "warmup_s": warmup,
        "duration_s": 0.0,
    }
    write_records(records, meta, out)
    log.info("run.done", out=str(out), **summarize_run(records, warmup))


@cli.command()
def bench(
    experiment: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    results: Annotated[Path, typer.Option(help="Results root")] = Path("results"),
    affinity: Annotated[
        str | None, typer.Option(help="Pin the load generator to these CPUs (hex mask)")
    ] = None,
    saturation_rps: Annotated[
        float | None, typer.Option(help="Measured saturation rate, for rate_unit: saturation")
    ] = None,
) -> None:
    """Run every variant × workload × rate × repetition of an experiment file."""
    _configure_logging()
    pin(0, int(affinity, 16) if affinity else None)
    exp, raw = load_experiment(experiment)
    out = asyncio.run(
        run_experiment(exp, raw, results, argv=sys.argv, saturation_rps=saturation_rps)
    )
    log.info("bench.done", results=str(out))


def main() -> None:
    """Console-script entry point."""
    cli()
