import json

import pytest

from cachet import __version__
from cachet.entrypoints.cli import main


def test_main_logs_a_structured_start_event(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CACHET_LOG_JSON", "true")
    assert main() == 0
    event = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert event["event"] == "cachet.start"
    assert event["version"] == __version__
    assert event["level"] == "info"
