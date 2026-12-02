"""``cachet tune``: search scorer weights and admission thresholds on a training trace.

Objective: minimise simulated p95 TTFT subject to a shed rate below ``max_shed`` (default 1%,
design.md N6), enforced as a penalty. The best configuration is then evaluated, still in
simulation, on held-out traces (a later slice of the same workload and a different workload),
and compared with the hand-set defaults; the generalisation gap is reported. Real-hardware
validation of the tuned configuration is a separate ``loadgen bench`` experiment.
"""

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from cachet.application.ports import Tokenizer
from cachet.domain.prefix import block_hashes
from cachet.domain.routing import RoundRobinPolicy, RoutingPolicy
from cachet.domain.scoring import (
    KvUsageScorer,
    PrefixAffinityScorer,
    QueueDepthScorer,
    WeightedScorer,
    WeightedScorerPolicy,
)
from cachet.simulation.model import (
    AdmissionModel,
    PoolSimulator,
    ReplicaModel,
    SimRequest,
    p95_ttft,
    shed_rate,
)

CHAT = "/v1/chat/completions"
SHED_PENALTY_S = 1_000.0


@dataclass(frozen=True, slots=True)
class Calibration:
    """Replica models plus the router settings the simulation must mirror."""

    replicas: tuple[ReplicaModel, ...]
    block_size: int
    index_capacity_blocks: int


@dataclass(frozen=True, slots=True)
class Candidate:
    """One point of the search space."""

    prefix: float
    queue: float
    kv: float
    oversubscription: float
    max_wait_s: float
    max_queue: int = 64


DEFAULT = Candidate(prefix=3.0, queue=3.0, kv=2.0, oversubscription=1.5, max_wait_s=2.0)


def load_calibration(path: Path) -> Calibration:
    """Read the YAML written by ``analysis/calibrate.py``."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    replicas = tuple(ReplicaModel(**r) for r in data["replicas"])
    return Calibration(replicas, int(data["block_size"]), int(data["index_capacity_blocks"]))


def tokenize_trace(path: Path, tokenizer: Tokenizer, block_size: int) -> list[SimRequest]:
    """Read a loadgen trace file (JSON lines, documented in ``loadgen.trace``)."""
    _header, *rows = path.read_text(encoding="utf-8").splitlines()
    requests: list[SimRequest] = []
    for row in rows:
        conv = json.loads(row)
        for k, turn in enumerate(conv["turns"]):
            tokens = tokenizer.prompt_tokens(CHAT, {"messages": turn["messages"]})
            requests.append(
                SimRequest(
                    conversation=conv["id"],
                    turn=k,
                    start_s=float(conv["start_s"]),
                    think_s=float(turn.get("think_s", 0.0)),
                    blocks=block_hashes(tokens, block_size),
                    prompt_tokens=len(tokens),
                    max_tokens=int(turn["max_tokens"]),
                )
            )
    return requests


def policy_for(candidate: Candidate | None, seed: int) -> RoutingPolicy:
    """Weighted scorer for a candidate, round-robin for None (the baseline)."""
    if candidate is None:
        return RoundRobinPolicy()
    scorers = [
        WeightedScorer(PrefixAffinityScorer(), candidate.prefix),
        WeightedScorer(QueueDepthScorer(), candidate.queue),
        WeightedScorer(KvUsageScorer(), candidate.kv),
    ]
    return WeightedScorerPolicy(scorers, random.Random(seed))  # noqa: S311 - routing tie-breaks


def evaluate(
    candidate: Candidate | None,
    requests: Sequence[SimRequest],
    calibration: Calibration,
    *,
    seed: int,
    admission: bool,
) -> dict[str, float]:
    """Simulated p95 TTFT and shed rate of one configuration on one trace."""
    sim = PoolSimulator(
        replicas=calibration.replicas,
        policy_factory=lambda: policy_for(candidate, seed),
        block_size=calibration.block_size,
        index_capacity_blocks=calibration.index_capacity_blocks,
        admission=(
            AdmissionModel(candidate.max_queue, candidate.max_wait_s, candidate.oversubscription)
            if admission and candidate is not None
            else None
        ),
    )
    results = sim.run(requests)
    served = [r for r in results if r.ttft_s is not None]
    prompt = sum(r.prompt_tokens for r in served)
    return {
        "p95_ttft_s": p95_ttft(results),
        "shed_rate": shed_rate(results),
        "hit_rate": sum(r.cached_tokens for r in served) / prompt if prompt else math.nan,
        "requests": float(len(results)),
    }


def objective_value(metrics: dict[str, float], max_shed: float) -> float:
    """p95 TTFT plus a steep penalty per unit of shed rate above the limit."""
    penalty = SHED_PENALTY_S * max(0.0, metrics["shed_rate"] - max_shed)
    return metrics["p95_ttft_s"] + penalty


def search(  # noqa: PLR0913 - search inputs
    train: Sequence[SimRequest],
    calibration: Calibration,
    *,
    trials: int,
    seed: int,
    max_shed: float,
    admission: bool,
) -> tuple[Candidate, list[dict[str, Any]]]:
    """Optuna TPE search over the candidate space; returns the best and every trial."""
    import optuna  # noqa: PLC0415 - optional dependency group "tuning"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        candidate = Candidate(
            prefix=trial.suggest_float("prefix", 0.0, 5.0),
            queue=trial.suggest_float("queue", 0.0, 5.0),
            kv=trial.suggest_float("kv", 0.0, 5.0),
            oversubscription=trial.suggest_float("oversubscription", 1.0, 3.0),
            max_wait_s=trial.suggest_float("max_wait_s", 0.5, 10.0, log=True),
        )
        if candidate.prefix + candidate.queue + candidate.kv <= 0:
            return math.inf
        metrics = evaluate(candidate, train, calibration, seed=seed, admission=admission)
        value = objective_value(metrics, max_shed)
        history.append({"trial": trial.number, **asdict(candidate), **metrics, "objective": value})
        return value

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: v for k, v in asdict(DEFAULT).items() if k != "max_queue"})
    study.optimize(objective, n_trials=trials)
    best = Candidate(**study.best_params)
    return best, history


def report(  # noqa: PLR0913 - one report, several inputs
    best: Candidate,
    calibration: Calibration,
    traces: Mapping[str, Sequence[SimRequest]],
    *,
    seed: int,
    admission: bool,
    max_shed: float,
) -> dict[str, Any]:
    """Tuned vs default vs round-robin on every trace, plus the generalisation gap."""
    configs: dict[str, Candidate | None] = {
        "tuned": best,
        "default_332": DEFAULT,
        "round_robin": None,
    }
    table = {
        name: {
            trace: evaluate(cfg, reqs, calibration, seed=seed, admission=admission)
            for trace, reqs in traces.items()
        }
        for name, cfg in configs.items()
    }
    train = table["tuned"]["train"]["p95_ttft_s"]
    gaps = {
        trace: (table["tuned"][trace]["p95_ttft_s"] - train) / train
        for trace in traces
        if trace != "train" and train > 0
    }
    return {
        "best": asdict(best),
        "max_shed": max_shed,
        "results": table,
        "generalisation_gap": gaps,
    }
