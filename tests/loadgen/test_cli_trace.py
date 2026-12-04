"""``loadgen trace``: default workloads, and workloads taken from an experiment file."""

from pathlib import Path

from typer.testing import CliRunner

from loadgen.cli import cli
from loadgen.experiment import WorkloadConfig
from loadgen.trace import read_trace

EXPERIMENT = """\
name: t
target: http://x
workloads:
  small: {kind: agentic, params: {n_prompts: 2, system_words: 40, user_words: 4, max_tokens: 3}}
rates: [1.0]
"""


def _run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(cli, ["trace", *args])
    return result.exit_code, result.output


def test_trace_uses_the_experiments_workload_parameters(tmp_path: Path) -> None:
    exp = tmp_path / "exp.yaml"
    exp.write_text(EXPERIMENT, encoding="utf-8")
    out = tmp_path / "t.jsonl"
    common = ["--rate", "4", "--duration", "5", "--seed", "3"]
    code, output = _run("--workload", "small", "--experiment", str(exp), "--out", str(out), *common)
    assert code == 0, output
    expected = WorkloadConfig.model_validate(
        {
            "kind": "agentic",
            "params": {"n_prompts": 2, "system_words": 40, "user_words": 4, "max_tokens": 3},
        }
    ).build(4, 5, 3)
    assert read_trace(out) == expected


def test_trace_rejects_unknown_workloads(tmp_path: Path) -> None:
    exp = tmp_path / "exp.yaml"
    exp.write_text(EXPERIMENT, encoding="utf-8")
    out = str(tmp_path / "t.jsonl")
    code, output = _run("--workload", "nope", "--experiment", str(exp), "--out", out,
                        "--rate", "1", "--duration", "1")  # fmt: skip
    assert code != 0
    assert "small" in output
    code, _ = _run("--workload", "small", "--out", out, "--rate", "1", "--duration", "1")
    assert code != 0


def test_trace_still_builds_default_workloads(tmp_path: Path) -> None:
    out = tmp_path / "t.jsonl"
    code, output = _run("--workload", "nosharing", "--out", str(out), "--rate", "2",
                        "--duration", "3")  # fmt: skip
    assert code == 0, output
    assert read_trace(out).workload == "nosharing"
