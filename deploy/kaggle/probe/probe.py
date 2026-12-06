"""Kaggle probe: can vLLM serve Qwen2.5-0.5B on this GPU, and what does it export?

Writes /kaggle/working/probe.json. Every step's output is kept, failures included.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
VLLM = "vllm==0.33.0"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
report: dict[str, object] = {"started": time.time()}


def run(name: str, cmd: list[str], timeout: float = 1800) -> str:
    """Run a command, record its output and exit code under ``name``."""
    t0 = time.time()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out = (done.stdout + done.stderr)[-6000:]
        report[name] = {"exit": done.returncode, "seconds": round(time.time() - t0, 1), "tail": out}
    except subprocess.TimeoutExpired:
        out = "timeout"
        report[name] = {"exit": None, "seconds": timeout, "tail": out}
    except FileNotFoundError as exc:
        out = f"not found: {exc}"
        report[name] = {"exit": None, "seconds": 0, "tail": out}
    save()
    return out


def save() -> None:
    (OUT / "probe.json").write_text(json.dumps(report, indent=2))


def get(url: str, body: dict[str, object] | None = None) -> str:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode()


run("nvidia_smi", ["nvidia-smi"])
run(
    "env_accel",
    [
        "bash",
        "-c",
        "env | cut -d= -f1 | grep -iE 'KAGGLE|CUDA|ACCELERATOR' | sort; ls /dev | grep -i nvidia || true",
    ],
)
run(
    "internet",
    [
        "bash",
        "-c",
        "curl -sS -m 10 -o /dev/null -w '%{http_code}' https://pypi.org/simple/ || echo no-internet",
    ],
)
gpu = run(
    "torch_cuda",
    [
        sys.executable,
        "-c",
        "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())",
    ],
)
if not gpu.strip().startswith("True"):
    report["aborted"] = "no CUDA device visible; GPU not attached to this session"
    save()
    print(json.dumps(report, indent=1)[:20000])
    raise SystemExit(0)
run("lscpu", ["lscpu"])
run("free", ["free", "-g"])
run(
    "python",
    [
        sys.executable,
        "-c",
        "import sys, torch; print(sys.version, torch.__version__, torch.cuda.is_available())",
    ],
)
run("pip_install", [sys.executable, "-m", "pip", "install", "-q", VLLM])
run(
    "vllm_version",
    [sys.executable, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"],
)

log = open(OUT / "vllm.log", "w")
server = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL,
     "--port", "8000", "--dtype", "half", "--gpu-memory-utilization", "0.40",
     "--max-model-len", "8192", "--enable-prefix-caching", "--enable-prompt-tokens-details"],
    stdout=log, stderr=subprocess.STDOUT, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "0"},
)  # fmt: skip
t0 = time.time()
ready = False
while time.time() - t0 < 900 and server.poll() is None:
    try:
        ready = get("http://127.0.0.1:8000/health") == ""
        break
    except OSError:
        time.sleep(5)
report["server"] = {"ready": ready, "startup_s": round(time.time() - t0, 1), "exit": server.poll()}
save()
if ready:
    system = "You are a careful assistant. " * 120
    for attempt in ("cold", "warm"):
        t1 = time.time()
        body = {"model": MODEL, "max_tokens": 16, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": attempt}]}  # fmt: skip
        resp = json.loads(get("http://127.0.0.1:8000/v1/chat/completions", body))
        report[f"request_{attempt}"] = {
            "wall_s": round(time.time() - t1, 3),
            "usage": resp.get("usage"),
        }
    metrics = get("http://127.0.0.1:8000/metrics")
    report["metric_names"] = sorted({line.split("{")[0].split(" ")[0] for line in metrics.splitlines()
                                     if line.startswith("vllm:")})  # fmt: skip
server.terminate()
report["finished"] = time.time()
save()
print(json.dumps({k: v for k, v in report.items() if k != "lscpu"}, indent=1)[:20000])
