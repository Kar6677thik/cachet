"""Run an experiment matrix and write raw results to ``results/<experiment>/<timestamp>/``.

Runs are ordered repetition → workload → rate → variant, with the variant order rotated per
repetition, so slow drift (thermals, background load) is spread across variants instead of
landing on one. Every run starts the system under test fresh.
"""

import asyncio
import contextlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import structlog
import yaml

from loadgen.affinity import pin
from loadgen.experiment import Experiment, FaultConfig, deep_merge
from loadgen.manifest import collect, write_manifest
from loadgen.records import RequestRecord, write_records
from loadgen.runner import RunConfig, replay

log = structlog.get_logger(__name__)

READY_POLL_S = 0.25
STOP_GRACE_S = 10.0
BETWEEN_RUNS_TIMEOUT_S = 300.0
FAULT_GRACE_S = 60.0  # a fault still running when its run ends gets this long to finish


@contextlib.asynccontextmanager
async def system_under_test(
    exp: Experiment, variant: str, out: Path, run_label: str
) -> AsyncIterator[str]:
    """Start the router for ``variant`` (or use the fixed target) and yield its base URL.

    A variant whose overrides contain ``_direct: <url>`` bypasses the router entirely; that is
    how the router-overhead experiment measures the same replica with and without Cachet.
    """
    direct = exp.variants[variant].get("_direct")
    if direct is not None:
        yield str(direct)
        return
    if exp.router is None:
        assert exp.target is not None  # noqa: S101 - guaranteed by Experiment validation
        yield exp.target
        return
    router = exp.router
    config = deep_merge(router.base, exp.variants[variant])
    config_path = out / "configs" / f"{variant}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    argv = [a.format(config=str(config_path), port=router.port) for a in router.command]
    argv[0] = resolve_executable(argv[0])
    log_path = out / "logs" / f"{run_label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as sink:
        proc = await asyncio.create_subprocess_exec(*argv, stdout=sink, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{router.port}"
        try:
            pin(proc.pid, router.affinity_mask)
            await _wait_ready(base_url, router.ready_timeout_s, proc)
            yield base_url
        finally:
            if proc.returncode is None:
                record_peak_rss(proc.pid, out / "router-memory.jsonl", run_label)
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), STOP_GRACE_S)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()


def peak_rss_kib(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """The process's peak resident set (``VmHWM``) in KiB; None where /proc is unavailable."""
    try:
        status = (proc_root / str(pid) / "status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return None


def record_peak_rss(pid: int, path: Path, run_label: str) -> None:
    """Append the router's peak memory for one run (design.md N7), if the OS exposes it."""
    kib = peak_rss_kib(pid)
    if kib is None:
        return
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run": run_label, "peak_rss_kib": kib}) + "\n")


def resolve_executable(name: str) -> str:
    """Absolute path for a command: a path relative to the cwd, or a name looked up on PATH.

    Windows ``CreateProcess`` does not resolve relative paths with forward slashes. Symlinks are
    kept: a venv's ``bin/python`` links to the base interpreter, and only the link path makes
    Python start inside the venv.
    """
    if "/" in name or "\\" in name:
        return str(Path(name).absolute())
    return shutil.which(name) or name


async def _wait_ready(base_url: str, timeout_s: float, proc: asyncio.subprocess.Process) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=1.0) as client:
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                msg = f"router exited with {proc.returncode} before becoming ready"
                raise RuntimeError(msg)
            with contextlib.suppress(httpx.HTTPError):
                if (await client.get(f"{base_url}/readyz")).status_code == 200:  # noqa: PLR2004
                    return
            await asyncio.sleep(READY_POLL_S)
    msg = f"router not ready within {timeout_s}s"
    raise TimeoutError(msg)


async def inject_faults(faults: list[FaultConfig], out: Path, label: str) -> None:
    """Run each fault command at its offset from now; outcomes are logged next to the results."""
    started = time.monotonic()
    log_path = out / "logs" / f"{label}-faults.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for fault in sorted(faults, key=lambda f: f.at_s):
        await asyncio.sleep(max(0.0, started + fault.at_s - time.monotonic()))
        fired = time.monotonic() - started
        argv = [resolve_executable(fault.command[0]), *fault.command[1:]]
        proc = await asyncio.create_subprocess_exec(*argv)
        entry: dict[str, Any] = {"label": fault.label, "at_s": fault.at_s, "fired_s": fired}
        try:
            entry["exit"] = await proc.wait()
        except asyncio.CancelledError:
            # The run ended first. A fault that already fired has changed the system, so it is
            # finished and logged rather than dropped; faults not yet fired are skipped.
            entry["exit"] = await _finish(proc)
            entry["after_run_end"] = True
            _log_fault(log_path, label, entry, time.monotonic() - started)
            raise
        _log_fault(log_path, label, entry, time.monotonic() - started)


async def _finish(proc: asyncio.subprocess.Process) -> int:
    try:
        return await asyncio.wait_for(proc.wait(), FAULT_GRACE_S)
    except TimeoutError:
        proc.kill()
        return await proc.wait()


def _log_fault(log_path: Path, label: str, entry: dict[str, Any], done_s: float) -> None:
    entry = {**entry, "done_s": done_s}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    log.info("bench.fault", run=label, **entry)


def _run_commands(commands: list[list[str]]) -> None:
    for argv in commands:
        subprocess.run(argv, check=True, timeout=BETWEEN_RUNS_TIMEOUT_S)  # noqa: S603 - argv from the experiment file


def summarize_run(records: list[RequestRecord], warmup_s: float) -> dict[str, Any]:
    """A one-line progress summary (the real analysis reads the Parquet files)."""
    measured = [r for r in records if r.scheduled_s >= warmup_s]
    ok = [r.ttft_s for r in measured if r.status == 200 and r.ttft_s is not None]  # noqa: PLR2004
    return {
        "requests": len(measured),
        "errors": sum(1 for r in measured if r.status != 200),  # noqa: PLR2004
        "ttft_p50": float(np.percentile(ok, 50)) if ok else None,
        "ttft_p95": float(np.percentile(ok, 95)) if ok else None,
    }


async def run_experiment(  # noqa: PLR0913 - experiment, outputs and run-time inputs
    exp: Experiment,
    raw: dict[str, Any],
    results_root: Path,
    *,
    argv: list[str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    saturation_rps: float | None = None,
) -> Path:
    """Execute every run of ``exp``; returns the result directory.

    ``transport`` replays against an in-process app (tests); runs normally use sockets.
    With ``rate_unit: saturation`` each rate is a fraction of ``saturation_rps``, a rate
    measured on the same testbed (``analysis/saturation.py``); both are recorded per run.
    """
    scale = 1.0
    if exp.rate_unit == "saturation":
        if saturation_rps is None or saturation_rps <= 0:
            msg = f"{exp.name}: rates are fractions of saturation; pass a positive saturation_rps"
            raise ValueError(msg)
        scale = saturation_rps
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = results_root / exp.name / stamp
    manifest = collect(config=raw, replica_urls=exp.replica_urls, argv=argv or sys.argv)
    manifest["saturation_rps"] = saturation_rps
    write_manifest(out / "manifest.json", manifest)
    variants = sorted(exp.variants)
    for rep in range(exp.reps):
        order = variants[rep % len(variants) :] + variants[: rep % len(variants)]
        for workload in sorted(exp.workloads):
            for fraction in exp.rates:
                rate = round(fraction * scale, 3)
                seed = exp.trace_seed(workload, fraction, rep)
                trace = exp.workloads[workload].build(rate, exp.duration_s, seed)
                for variant in order:
                    label = f"{variant}-{workload}-rate{rate:g}-rep{rep}"
                    await asyncio.to_thread(_run_commands, exp.between_runs)
                    async with system_under_test(exp, variant, out, label) as target:
                        faults = asyncio.create_task(inject_faults(exp.faults, out, label))
                        try:
                            records = await replay(
                                trace, RunConfig(target=target, seed=seed), transport=transport
                            )
                        finally:
                            faults.cancel()
                            await asyncio.gather(faults, return_exceptions=True)
                    meta: dict[str, str | int | float] = {
                        "experiment": exp.name, "variant": variant, "workload": workload,
                        "rate": rate, "rate_fraction": fraction, "rep": rep, "seed": seed,
                        "warmup_s": exp.warmup_s, "duration_s": exp.duration_s,
                    }  # fmt: skip
                    path = (
                        out / "runs" / variant / workload / f"rate-{rate:g}" / f"rep-{rep}.parquet"
                    )
                    write_records(records, meta, path)
                    log.info("bench.run_done", run=label, **summarize_run(records, exp.warmup_s))
                    await asyncio.sleep(exp.cooldown_s)
    manifest["finished_utc"] = datetime.now(UTC).isoformat()
    write_manifest(out / "manifest.json", manifest)
    (out / "experiment.json").write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
    return out
