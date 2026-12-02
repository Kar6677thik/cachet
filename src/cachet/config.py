"""Runtime configuration. The only place environment variables are read."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(BaseSettings):
    """Process-wide settings, loaded from ``CACHET_*`` env vars and an optional ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="CACHET_",
        env_file=".env",
        extra="forbid",
        frozen=True,
    )

    service_name: str = "cachet"
    log_level: LogLevel = "INFO"
    log_json: bool = False
