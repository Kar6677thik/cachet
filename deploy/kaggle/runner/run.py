"""Kaggle runner: unpack Cachet, start the vLLM pool, run experiments, keep raw results.

Pushed as a private Kaggle script kernel by ``deploy/kaggle/push.py``, which fills in
``EXPERIMENTS``. The source arrives as the private dataset ``cachet-src`` (a ``git archive`` of
the commit being benchmarked; its hash is in ``COMMIT``). Everything the run produces lands in
``/kaggle/working`` (raw Parquet, manifests, logs, summaries, plots, environment dump).
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

EXPERIMENTS: list[str] = []  # filled in by push.py
COMMIT = ""  # filled in by push.py
VLLM = "vllm==0.33.0"
UV = "uv==0.13.7"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DIR = Path("/tmp/models/qwen2.5-1.5b-instruct")
INPUT = Path("/kaggle/input")
WORK = Path("/tmp/cachet")
OUT = Path("/kaggle/working")
LOG = OUT / "runner.log"
# ShareGPT chat dataset (docs/adr/0006-chat-dataset.md), pinned by revision and SHA-256.
CHAT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
CHAT_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
CHAT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
CHAT_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
DATA_DIR = Path("/tmp/data")
STUB_PORT = 9200


def log(message: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def sh(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
       check: bool = True) -> subprocess.CompletedProcess[str]:  # fmt: skip
    log("$ " + " ".join(cmd))
    done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    with LOG.open("a") as fh:
        fh.write(done.stdout[-4000:] + done.stderr[-4000:] + "\n")
    if check and done.returncode != 0:
        log(f"FAILED ({done.returncode}): {done.stderr[-2000:]}")
        raise SystemExit(done.returncode)
    return done


def check_source() -> None:
    """Refuse to run code other than COMMIT: the dataset marker must name it."""
    markers = sorted(p.name for p in INPUT.rglob("commit-*.txt"))
    if f"commit-{COMMIT}.txt" not in markers:
        log(f"source dataset is {markers or 'unmarked'}, expected commit-{COMMIT}.txt")
        raise SystemExit(1)


def check_experiments() -> None:
    """Fail before any setup if an experiment file is missing."""
    missing = [
        e for e in EXPERIMENTS if not (WORK / "experiments" / "kaggle" / f"{e}.yaml").exists()
    ]
    if missing:
        log(f"missing experiment files: {missing}")
        raise SystemExit(1)


def unpack_source() -> None:
    """Copy the benchmarked commit into WORK.

    Kaggle unpacks uploaded archives, so the dataset is usually the source tree itself; the
    tarball is handled too in case a future upload keeps it packed.
    """
    tarballs = sorted(INPUT.rglob("cachet-src.tar.gz"))
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(WORK, filter="data")
        return
    roots = sorted(
        lock.parent for lock in INPUT.rglob("uv.lock") if (lock.parent / "src/cachet").is_dir()
    )
    if not roots:
        log(f"no Cachet source under {INPUT}")
        raise SystemExit(1)
    shutil.copytree(roots[0], WORK, dirs_exist_ok=True)  # /kaggle/input is read-only


def fetch_chat_dataset() -> None:
    """Download the pinned ShareGPT file and refuse to continue if its hash differs."""
    sh(["hf", "download", CHAT_REPO, CHAT_FILE, "--repo-type", "dataset",
        "--revision", CHAT_REVISION, "--local-dir", str(DATA_DIR)])  # fmt: skip
    digest = hashlib.sha256()
    with (DATA_DIR / CHAT_FILE).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHAT_SHA256:
        log(f"{CHAT_FILE}: sha256 {digest.hexdigest()}, expected {CHAT_SHA256}")
        raise SystemExit(1)
    log(f"{CHAT_FILE}: sha256 verified")


def experiment_text(exp: str) -> str:
    return (WORK / "experiments" / "kaggle" / f"{exp}.yaml").read_text()


def analyse(py: str, exp: str, result: Path) -> None:
    """Tables and plots for one result directory, written next to its raw data."""
    sh([py, "analysis/summarize.py", str(result)], cwd=WORK, check=False)
    sh([py, "analysis/plots.py", str(result)], cwd=WORK, check=False)
    if "overhead" in exp or exp.endswith("-stub"):
        sh([py, "analysis/overhead.py", str(result)], cwd=WORK, check=False)
    if any(k in exp for k in ("kill", "slow", "stale")):
        sh([py, "analysis/failures.py", str(result)], cwd=WORK, check=False)
    if "kind: chat" in experiment_text(exp) and not exp.endswith("-pilot"):
        # The simulator replays the exact traces here, where the dataset already is.
        sh([py, "-m", "analysis.sim_vs_real", str(result), "--calibration",
            "experiments/kaggle/calibration.yaml", "--tokenizer-dir", str(MODEL_DIR)],
           cwd=WORK, check=False)  # fmt: skip


def bench(py: str, exp: str, results: Path, env: dict[str, str],
          saturation: float | None) -> Path | None:  # fmt: skip
    """Run one experiment and analyse it; returns its result directory."""
    cmd = [
        py,
        "-m",
        "loadgen",
        "bench",
        f"experiments/kaggle/{exp}.yaml",
        "--results",
        str(results),
    ]
    if saturation is not None:
        cmd += ["--saturation-rps", str(saturation)]
    done = sh(cmd, cwd=WORK, env=env, check=False)
    log(f"experiment {exp} exit {done.returncode}")
    latest = max((results / exp).glob("*"), default=None)
    if latest is not None:
        analyse(py, exp, latest)
    return latest


def run_cpu_only(py: str, results: Path, env: dict[str, str]) -> None:
    """Router-cost measurements, before the GPU replicas start and load the CPUs."""
    sh([py, "-m", "analysis.decision_time", "--tokenizer-dir", str(MODEL_DIR),
        "--out", str(results / "microbench")], cwd=WORK, env=env, check=False)  # fmt: skip
    stubs = [e for e in EXPERIMENTS if e.endswith("-stub")]
    if not stubs:
        return
    stub = subprocess.Popen(
        [py, "-m", "cachet", "stub-backend", "--port", str(STUB_PORT), "--slots", "512",
         "--base-ttft-ms", "0", "--tokens", "8"],
        cwd=WORK, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        time.sleep(5)
        for exp in stubs:
            log(f"experiment {exp} (CPU only)")
            bench(py, exp, results, env, None)
    finally:
        stub.terminate()
        stub.wait(timeout=30)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    log(f"commit {COMMIT}, experiments {EXPERIMENTS}")
    check_source()
    unpack_source()
    check_experiments()
    sh([sys.executable, "-m", "pip", "install", "-q", UV, VLLM])
    env = {**os.environ, "UV_LINK_MODE": "copy", "UV_PYTHON_PREFERENCE": "managed"}
    sh(["uv", "sync", "--locked", "--all-packages", "--group", "analysis"], cwd=WORK, env=env)
    sh(["hf", "download", MODEL, "--local-dir", str(MODEL_DIR)])
    if any("kind: chat" in experiment_text(e) for e in EXPERIMENTS):
        fetch_chat_dataset()
    env_dump = {
        "commit": COMMIT,
        "nvidia_smi": sh(["nvidia-smi"], check=False).stdout,
        "lscpu": sh(["lscpu"], check=False).stdout,
        "free": sh(["free", "-g"], check=False).stdout,
        "vllm": sh([sys.executable, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"]).stdout,
    }  # fmt: skip
    (OUT / "environment.json").write_text(json.dumps(env_dump, indent=2))
    replica_env = {**os.environ, "MODEL_DIR": str(MODEL_DIR), "VLLM_PY": sys.executable,
                   "STATE": str(OUT / "replica-logs"), "CACHET_COMMIT": COMMIT}  # fmt: skip
    py = str(WORK / ".venv" / "bin" / "python")
    results = OUT / "results"
    run_cpu_only(py, results, replica_env)
    gpu_experiments = [e for e in EXPERIMENTS if not e.endswith("-stub")]
    started = time.time()
    sh(["bash", "deploy/kaggle/replicas.sh", "start"], cwd=WORK, env=replica_env)
    log(f"replicas ready after {time.time() - started:.0f}s")
    saturation: float | None = None
    try:
        for exp in gpu_experiments:
            needs_saturation = "rate_unit: saturation" in experiment_text(exp)
            if needs_saturation and saturation is None:
                log(f"skipping {exp}: no measured saturation rate (run a *-pilot experiment first)")
                continue
            log(
                f"experiment {exp}"
                + (f" at saturation {saturation} rps" if needs_saturation else "")
            )
            latest = bench(py, exp, results, replica_env, saturation if needs_saturation else None)
            if exp.endswith("-pilot") and latest is not None:
                out = sh([py, "analysis/saturation.py", str(latest)], cwd=WORK, check=False)
                saturation = float(out.stdout.strip()) if out.returncode == 0 else None
                log(f"saturation: {saturation}")
    finally:
        sh(["bash", "deploy/kaggle/replicas.sh", "stop"], cwd=WORK, env=replica_env, check=False)
    if results.exists():
        shutil.copy(LOG, results / "runner.log")
    log("done")


if __name__ == "__main__":
    main()
