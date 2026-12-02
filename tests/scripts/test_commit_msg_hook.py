import shutil
import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / "scripts" / "hooks" / "commit-msg"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="hook needs bash")


def _run(tmp_path: Path, message: str) -> subprocess.CompletedProcess[str]:
    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_text(message, encoding="utf-8")
    return subprocess.run(
        ["bash", str(HOOK), str(msg_file)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "message",
    [
        "feat(router): add prefix-affinity scorer\n",
        "fix: bound the admission queue\n\nThe queue grew without limit under bursts.\n",
        "perf(index)!: switch to xxhash block hashing\n",
        "docs: add engineering rules\n# Please enter the commit message\n",
    ],
)
def test_accepts_conventional_messages(tmp_path: Path, message: str) -> None:
    assert _run(tmp_path, message).returncode == 0


@pytest.mark.parametrize(
    "message",
    [
        "feat: add router\n\nCo-Authored-By: Someone <x@example.com>\n",
        "chore: tidy\n\nGenerated with some tool\n",
        "fix: thing\n\nai-generated\n",
    ],
)
def test_rejects_attribution_and_tool_mentions(tmp_path: Path, message: str) -> None:
    result = _run(tmp_path, message)
    assert result.returncode == 1
    assert "forbidden" in result.stderr


@pytest.mark.parametrize("message", ["wip\n", "Fix stuff\n", "feat add router\n"])
def test_rejects_non_conventional_subjects(tmp_path: Path, message: str) -> None:
    result = _run(tmp_path, message)
    assert result.returncode == 1
    assert "Conventional Commits" in result.stderr
