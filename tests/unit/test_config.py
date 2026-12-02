import pydantic
import pytest

from cachet.config import Settings


def test_defaults_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir("/")  # no stray .env
    for name in ("CACHET_SERVICE_NAME", "CACHET_LOG_LEVEL", "CACHET_LOG_JSON"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.service_name == "cachet"
    assert settings.log_level == "INFO"
    assert settings.log_json is False


def test_reads_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHET_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CACHET_LOG_JSON", "true")
    settings = Settings()
    assert settings.log_level == "DEBUG"
    assert settings.log_json is True


def test_rejects_unknown_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHET_LOG_LEVEL", "LOUD")
    with pytest.raises(pydantic.ValidationError):
        Settings()
