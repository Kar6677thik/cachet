"""Publish the benchmarked commit to Kaggle and start a runner notebook.

Usage::

    uv run python deploy/kaggle/push.py --user <kaggle-user> --experiments k-overhead k-policies

1. ``git archive`` of HEAD (committed files only: no models, environments or secrets) becomes the
   private dataset ``<user>/cachet-src`` (created on first use, new version afterwards), with a
   marker file ``commit-<sha>.txt`` naming the commit.
2. Wait until Kaggle has processed that version (the marker appears in its file list). A kernel
   pushed earlier can mount the previous version: session 2's first attempt did.
3. ``deploy/kaggle/runner/run.py`` is rendered with the commit hash and experiment list and pushed
   as the private script kernel ``<user>/cachet-runner`` on 2x T4 with internet enabled. The
   runner refuses to start if the mounted dataset's marker names a different commit.

Refuses to run with uncommitted changes, so every result traces to a commit.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KAGGLE = ["uvx", "--quiet", "--with", "six==1.17.0", "kaggle@2.2.5"]
MAX_RUNTIME_S = 11 * 3600  # Kaggle sessions stop at 12 h
DATASET_READY_TIMEOUT_S = 20 * 60
DATASET_POLL_S = 20
NEXT_PAGE = "Next Page Token = "


def git(*args: str) -> str:
    """Run git in the repo and return stdout."""
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def kaggle(*args: str) -> str:
    """Run the Kaggle CLI and return its output (raises on failure)."""
    done = subprocess.run([*KAGGLE, *args], check=False, capture_output=True, text=True)
    if done.returncode != 0:
        msg = f"kaggle {' '.join(args)} failed: {done.stdout}{done.stderr}"
        raise SystemExit(msg)
    return done.stdout


def publish_source(user: str, commit: str, work: Path) -> None:
    """Create or version the private source dataset."""
    data = work / "dataset"
    data.mkdir()
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(data / "cachet-src.tar.gz"), commit],
        cwd=ROOT, check=True,
    )  # fmt: skip
    meta = {"title": "cachet-src", "id": f"{user}/cachet-src", "licenses": [{"name": "other"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (data / f"commit-{commit}.txt").write_text(f"{commit}\n", encoding="utf-8")
    exists = subprocess.run(
        [*KAGGLE, "datasets", "status", f"{user}/cachet-src"], check=False, capture_output=True
    ).returncode == 0  # fmt: skip
    if exists:
        kaggle("datasets", "version", "-p", str(data), "-m", f"commit {commit}")
    else:
        kaggle("datasets", "create", "-p", str(data))  # private unless --public is passed
    wait_for_version(user, commit)


def dataset_files(user: str) -> set[str]:
    """Every file name in the dataset's latest processed version (all pages)."""
    names: set[str] = set()
    token = ""
    while True:
        page = ["--page-token", token] if token else []
        out = kaggle("datasets", "files", f"{user}/cachet-src", "--page-size", "200", *page)
        token = ""
        for line in out.splitlines():
            if line.startswith(NEXT_PAGE):
                token = line.removeprefix(NEXT_PAGE).strip()
            elif line.strip() and not line.startswith(("name ", "---")):
                names.add(line.split()[0])
        if not token:
            return names


def wait_for_version(user: str, commit: str) -> None:
    """Block until the dataset version for ``commit`` is processed and listed."""
    marker = f"commit-{commit}.txt"
    deadline = time.monotonic() + DATASET_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if marker in dataset_files(user):
            print(f"dataset version for {commit[:7]} is ready")
            return
        time.sleep(DATASET_POLL_S)
    msg = f"dataset version for {commit} not listed after {DATASET_READY_TIMEOUT_S}s"
    raise SystemExit(msg)


def push_runner(user: str, commit: str, experiments: list[str], work: Path) -> None:
    """Render and push the runner kernel."""
    kernel = work / "kernel"
    kernel.mkdir()
    source = (ROOT / "deploy" / "kaggle" / "runner" / "run.py").read_text(encoding="utf-8")
    source = source.replace(
        "EXPERIMENTS: list[str] = []", f"EXPERIMENTS: list[str] = {experiments!r}"
    )
    source = source.replace('COMMIT = ""', f'COMMIT = "{commit}"')
    (kernel / "run.py").write_text(source, encoding="utf-8")
    meta = {
        "id": f"{user}/cachet-runner",
        "title": "cachet-runner",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{user}/cachet-src"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(kernel), "--accelerator", "NvidiaTeslaT4",
                 "-t", str(MAX_RUNTIME_S)))  # fmt: skip


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--experiments", nargs="+", required=True)
    args = parser.parse_args()
    if git("status", "--porcelain").strip():
        msg = "commit your changes first: results must trace to a commit"
        raise SystemExit(msg)
    for exp in args.experiments:
        if (
            not re.fullmatch(r"[a-z0-9-]+", exp)
            or not (ROOT / "experiments" / "kaggle" / f"{exp}.yaml").exists()
        ):
            msg = f"no such experiment: experiments/kaggle/{exp}.yaml"
            raise SystemExit(msg)
    commit = git("rev-parse", "HEAD").strip()
    work = Path(tempfile.mkdtemp(prefix="cachet-kaggle-"))
    try:
        publish_source(args.user, commit, work)
        push_runner(args.user, commit, args.experiments, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
