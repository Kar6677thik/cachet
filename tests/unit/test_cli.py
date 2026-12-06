import json

import pytest
from typer.testing import CliRunner

from cachet import __version__
from cachet.entrypoints.cli import cli


def test_version_logs_a_structured_event(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHET_LOG_JSON", "true")
    result = CliRunner().invoke(cli, ["version"])
    assert result.exit_code == 0
    event = json.loads(result.stdout.strip().splitlines()[-1])
    assert event["event"] == "cachet.version"
    assert event["version"] == __version__


def test_serve_rejects_a_missing_config_file() -> None:
    result = CliRunner().invoke(cli, ["serve", "--config", "/does/not/exist.yaml"])
    assert result.exit_code != 0
