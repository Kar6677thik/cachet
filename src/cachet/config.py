"""Runtime configuration. The only place environment variables and config files are read.

Precedence, highest first: values in the YAML file passed to ``load_settings`` (experiment
configs), then ``CACHET_*`` environment variables (nested with ``__``), then ``.env``, then
defaults.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
PolicyName = Literal[
    "round_robin", "random", "least_requests", "consistent_hash", "weighted_scorer"
]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReplicaConfig(_Section):
    """One statically configured replica."""

    id: str = Field(min_length=1)
    url: str = Field(min_length=1)
    slots: int = Field(default=1, ge=1)
    speed: float = Field(default=1.0, gt=0, description="throughput relative to other replicas")
    cache_tokens: int = Field(
        default=16_384, ge=1, description="approximate prompt-cache capacity, in tokens"
    )


class TimeoutsConfig(_Section):
    """Every network wait is bounded (design.md, section 6.1)."""

    connect_s: float = Field(default=1.0, gt=0)
    first_byte_s: float = Field(default=30.0, gt=0)
    idle_s: float = Field(default=30.0, gt=0)
    total_s: float = Field(default=300.0, gt=0)
    health_interval_s: float = Field(default=2.0, gt=0)
    health_timeout_s: float = Field(default=0.5, gt=0)
    scrape_interval_s: float = Field(default=0.2, gt=0)
    scrape_timeout_s: float = Field(default=0.15, gt=0)
    staleness_factor: float = Field(default=3.0, ge=1)

    @property
    def staleness_s(self) -> float:
        """A metrics sample older than this is treated as missing."""
        return self.scrape_interval_s * self.staleness_factor


class TokenizerConfig(_Section):
    """How prompts are tokenized for the prefix index."""

    kind: Literal["hf", "chars"] = "chars"
    path: Path | None = Field(default=None, description="model dir with tokenizer.json (hf)")


class RoutingConfig(_Section):
    """Which policy routes, and its knobs."""

    policy: PolicyName = "round_robin"
    seed: int = 0
    max_retries: int = Field(
        default=1, ge=0, le=1, description="at most one retry, before the first byte"
    )
    weights: dict[str, float] = Field(
        default_factory=lambda: {"prefix": 3.0, "queue": 3.0, "kv": 2.0}
    )
    block_size: int = Field(default=16, ge=1)
    hash_key_blocks: int = Field(default=4, ge=1)
    hash_vnodes: int = Field(default=100, ge=1)
    hash_load_factor: float = Field(default=1.25, ge=1.0)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)


class AdmissionConfig(_Section):
    """Bounded admission queue (design.md, section 8). Off unless enabled."""

    enabled: bool = False
    max_queue: int = Field(default=64, ge=1)
    max_wait_s: float = Field(default=2.0, gt=0)
    oversubscription: float = Field(default=1.5, ge=1.0)
    batch_shed_fraction: float = Field(default=0.5, gt=0, le=1)


class OutlierConfig(_Section):
    """Passive outlier ejection (design.md, section 9)."""

    enabled: bool = True
    consecutive_failures: int = Field(default=5, ge=1)
    error_rate: float = Field(default=0.5, gt=0, le=1)
    window_s: float = Field(default=10.0, gt=0)
    min_requests: int = Field(default=20, ge=1)
    base_ejection_s: float = Field(default=10.0, gt=0)
    max_ejection_s: float = Field(default=300.0, gt=0)
    max_ejected_fraction: float = Field(default=0.5, gt=0, le=1)


class DiscoveryConfig(_Section):
    """Where replicas come from: the static ``replicas`` list, or a Kubernetes Service."""

    kind: Literal["static", "kubernetes"] = "static"
    namespace: str = "cachet"
    service: str = "llm-replicas"
    port_name: str = "http"
    default_slots: int = Field(default=4, ge=1)
    default_cache_tokens: int = Field(default=16_384, ge=1)
    interval_s: float = Field(default=5.0, gt=0)
    timeout_s: float = Field(default=2.0, gt=0)


class FaultsConfig(_Section):
    """Fault injection for experiments only."""

    metrics_stale_after_s: float | None = Field(default=None, ge=0)


class Settings(BaseSettings):
    """Process-wide settings."""

    model_config = SettingsConfigDict(
        env_prefix="CACHET_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="forbid",
        frozen=True,
    )

    service_name: str = "cachet"
    log_level: LogLevel = "INFO"
    log_json: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    replicas: list[ReplicaConfig] = Field(default_factory=list)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    timeouts: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    admission: AdmissionConfig = Field(default_factory=AdmissionConfig)
    outliers: OutlierConfig = Field(default_factory=OutlierConfig)
    faults: FaultsConfig = Field(default_factory=FaultsConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    scrape_metrics: bool = True
    otel_endpoint: str | None = None

    @model_validator(mode="after")
    def _unique_replica_ids(self) -> "Settings":
        ids = [r.id for r in self.replicas]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            msg = f"duplicate replica ids: {duplicates}"
            raise ValueError(msg)
        return self


def load_settings(config_file: Path | None = None) -> Settings:
    """Build settings from env plus an optional YAML file (file values win)."""
    data: dict[str, Any] = {}
    if config_file is not None:
        loaded = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            msg = f"{config_file}: top level must be a mapping"
            raise ValueError(msg)
        data = loaded or {}
    return Settings(**data)
