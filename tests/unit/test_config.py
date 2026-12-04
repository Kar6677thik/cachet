import os
from pathlib import Path

import pydantic
import pytest

from cachet.config import Settings, load_settings


def test_defaults_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir("/")  # no stray .env
    for name in list(os.environ):
        if name.upper().startswith("CACHET_"):
            monkeypatch.delenv(name)
    settings = Settings()
    assert settings.service_name == "cachet"
    assert settings.log_level == "INFO"
    assert settings.log_json is False
    assert settings.routing.policy == "round_robin"
    assert settings.timeouts.staleness_s == pytest.approx(0.6)


def test_reads_prefixed_and_nested_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHET_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CACHET_LOG_JSON", "true")
    monkeypatch.setenv("CACHET_ROUTING__POLICY", "least_requests")
    settings = Settings()
    assert settings.log_level == "DEBUG"
    assert settings.log_json is True
    assert settings.routing.policy == "least_requests"


def test_rejects_unknown_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHET_LOG_LEVEL", "LOUD")
    with pytest.raises(pydantic.ValidationError):
        Settings()


def test_yaml_file_values_are_loaded(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text(
        "replicas:\n  - {id: r0, url: 'http://127.0.0.1:9001', slots: 4}\n"
        "routing: {policy: random, seed: 7}\n",
        encoding="utf-8",
    )
    settings = load_settings(config)
    assert settings.replicas[0].slots == 4
    assert (settings.routing.policy, settings.routing.seed) == ("random", 7)


def test_yaml_must_be_a_mapping_and_typos_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(bad)
    typo = tmp_path / "typo.yaml"
    typo.write_text("routing: {polcy: random}\n", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_settings(typo)


def test_more_than_one_retry_is_rejected() -> None:
    with pytest.raises(pydantic.ValidationError):
        Settings.model_validate({"routing": {"max_retries": 2}})


def test_duplicate_replica_ids_are_rejected() -> None:
    replicas = [{"id": "r0", "url": "http://a"}, {"id": "r0", "url": "http://b"}]
    with pytest.raises(pydantic.ValidationError, match="duplicate replica ids"):
        Settings.model_validate({"replicas": replicas})
