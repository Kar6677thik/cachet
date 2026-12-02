"""Experiment files: a YAML matrix of variants × workloads × rates × repetitions."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from loadgen.trace import Trace
from loadgen.workloads import (
    AgenticSpec,
    ChatSpec,
    NoSharingSpec,
    agentic,
    chat,
    no_sharing,
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WorkloadConfig(_Model):
    """Which generator, with its parameters (see ``loadgen.workloads``)."""

    kind: Literal["agentic", "nosharing", "chat"]
    params: dict[str, Any] = Field(default_factory=dict)

    def build(self, rate: float, duration_s: float, seed: int) -> Trace:
        """Generate the trace for one run."""
        if self.kind == "agentic":
            return agentic(AgenticSpec(**self.params), rate, duration_s, seed)
        if self.kind == "nosharing":
            return no_sharing(NoSharingSpec(**self.params), rate, duration_s, seed)
        params = dict(self.params)
        params["path"] = Path(params["path"])
        return chat(ChatSpec(**params), rate, duration_s, seed)


class RouterConfig(_Model):
    """How to start the system under test for each run.

    ``command`` may use ``{config}`` and ``{port}`` placeholders. ``base`` is the router YAML
    every variant starts from; a variant's overrides are deep-merged on top.
    """

    command: list[str]
    base: dict[str, Any] = Field(default_factory=dict)
    port: int = 8080
    ready_timeout_s: float = 60.0
    affinity_mask: int | None = Field(default=None, gt=0, description="CPUs the router may use")


class FaultConfig(_Model):
    """A command run ``at_s`` seconds into every run (kill a replica, slow it, ...)."""

    at_s: float = Field(ge=0)
    command: list[str] = Field(min_length=1)
    label: str = ""


def _default_variants() -> dict[str, dict[str, Any]]:
    return {"default": {}}


class Experiment(_Model):
    """One experiment file. Exactly one of ``router`` or ``target`` is set."""

    name: str
    description: str = ""
    router: RouterConfig | None = None
    target: str | None = None
    variants: dict[str, dict[str, Any]] = Field(default_factory=_default_variants)
    workloads: dict[str, WorkloadConfig]
    rates: list[float] = Field(min_length=1)
    rate_unit: Literal["rps", "saturation"] = Field(
        default="rps",
        description="saturation: rates are fractions of a measured rate (--saturation-rps)",
    )
    reps: int = Field(default=3, ge=1)
    duration_s: float = Field(default=300.0, gt=0)
    warmup_s: float = Field(default=60.0, ge=0)
    cooldown_s: float = Field(default=0.0, ge=0)
    seed: int = 1
    replica_urls: list[str] = Field(default_factory=list)
    between_runs: list[list[str]] = Field(default_factory=list)
    faults: list[FaultConfig] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _one_target(self) -> "Experiment":
        if (self.router is None) == (self.target is None):
            msg = "set exactly one of `router` or `target`"
            raise ValueError(msg)
        return self

    def trace_seed(self, workload: str, rate: float, rep: int) -> int:
        """Same seed for every variant, so variants are compared on identical traffic."""
        index = sorted(self.workloads).index(workload)
        return self.seed * 1_000_003 + index * 10_007 + int(rate * 1000) * 101 + rep


def load_experiment(path: Path) -> tuple[Experiment, dict[str, Any]]:
    """Parse and validate; also returns the raw mapping for the manifest."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"{path}: top level must be a mapping"
        raise TypeError(msg)
    return Experiment(**raw), raw


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``override`` wins, lists are replaced, not concatenated."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
