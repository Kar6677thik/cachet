"""Generate the Kaggle experiment files from one shared pool definition (rerun after edits)."""

import json
from pathlib import Path

HERE = Path(__file__).parent

POOL = """router:
  command: [".venv/bin/python", "-m", "cachet", "serve", "--config", "{config}", "--port", "{port}"]
  port: 8080
  base:
    log_json: true
    log_level: WARNING
    replicas:
      - {id: g1, url: "http://127.0.0.1:8001", slots: 16, cache_tokens: 16384}
      - {id: g0a, url: "http://127.0.0.1:8002", slots: 8, cache_tokens: 16384}
      - {id: g0b, url: "http://127.0.0.1:8003", slots: 8, cache_tokens: 16384}
    routing:
      seed: 7
      tokenizer: {kind: hf, path: /tmp/models/qwen2.5-1.5b-instruct}
# Every run starts with all replicas up and every prefix cache empty.
between_runs:
  - [bash, deploy/kaggle/replicas.sh, ensure]
"""

AGENTIC = "{n_prompts: 24, system_words: 1500, user_words: 30, max_tokens: 16}"
# Session 2: twice the prompts, a working set (~86k tokens) larger than the pool's three KV caches
# (3 x 16,384 tokens), so prefix affinity alone overloads replicas and evicts its own prefixes.
OVERFLOW = "{n_prompts: 48, system_words: 1500, user_words: 30, max_tokens: 16}"
# Session 3: multi-turn chat replayed from ShareGPT (docs/adr/0006-chat-dataset.md). The runner
# downloads the pinned file to this path and checks its SHA-256. Prompts are capped at 6,000
# characters so that every turn fits vLLM's 4,096-token context with room for the answer.
CHAT = (
    "{path: /tmp/data/ShareGPT_V3_unfiltered_cleaned_split.json, max_turns: 6, "
    "max_prompt_chars: 6000, max_tokens: 64, think_mean_s: 5.0}"
)
STUB_DESCRIPTION = (
    "Router cost on an idle VM: a zero-delay stub replica measured directly and through Cachet."
)
W100 = "{routing: {policy: weighted_scorer, weights: {prefix: 1, queue: 0, kv: 0}}}"
RR = "round_robin: {routing: {policy: round_robin}}"
W332 = "{routing: {policy: weighted_scorer, weights: {prefix: 3, queue: 3, kv: 2}}}"
W352 = "{routing: {policy: weighted_scorer, weights: {prefix: 3, queue: 5, kv: 2}}}"


def experiment(name: str, description: str, body: str) -> str:
    """One experiment file: header, shared pool, then the experiment-specific part."""
    return f"# {description}\nname: {name}\ndescription: {json.dumps(description)}\n{POOL}{body}"


FILES = {
    "k-pilot": experiment(
        "k-pilot",
        "Round-robin rate sweep to measure pool saturation (rule in analysis/saturation.py).",
        f"""variants:
  {RR}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rates: [2, 4, 8, 12, 16, 24, 32]
reps: 1
duration_s: 60
warmup_s: 15
seed: 11
""",
    ),
    "k-overhead": experiment(
        "k-overhead",
        "Router overhead: replica g1 measured directly and through Cachet at light load.",
        """variants:
  g1-direct: {_direct: "http://127.0.0.1:8001"}
  g1-router: {replicas: [{id: g1, url: "http://127.0.0.1:8001", slots: 16, cache_tokens: 16384}], routing: {policy: round_robin, max_retries: 0}}
workloads:
  short: {kind: nosharing, params: {system_words: 30, user_words: 10, max_tokens: 8}}
rate_unit: saturation
rates: [0.1]
reps: 3
duration_s: 90
warmup_s: 15
seed: 12
""",
    ),
    "k-policies": experiment(
        "k-policies",
        "Every policy on the agentic workload at 0.5, 0.8 and 1.1 x round-robin saturation.",
        f"""variants:
  {RR}
  least_requests: {{routing: {{policy: least_requests}}}}
  consistent_hash: {{routing: {{policy: consistent_hash}}}}
  weighted_scorer: {W332}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rate_unit: saturation
rates: [0.5, 0.8, 1.1]
reps: 3
duration_s: 120
warmup_s: 30
seed: 13
""",
    ),
    "k-control": experiment(
        "k-control",
        "Control: unique prompts of the same size, where prefix-aware routing should not help.",
        f"""variants:
  {RR}
  weighted_scorer: {W332}
workloads:
  nosharing: {{kind: nosharing, params: {{system_words: 1500, user_words: 30, max_tokens: 16}}}}
rate_unit: saturation
rates: [0.25]
reps: 3
duration_s: 120
warmup_s: 30
seed: 14
""",
    ),
    "k-weights": experiment(
        "k-weights",
        "Weights on a Zipf-skewed workload: prefix-only hotspot vs 3:3:2 vs 3:5:2.",
        f"""variants:
  {RR}
  w-1-0-0: {{routing: {{policy: weighted_scorer, weights: {{prefix: 1, queue: 0, kv: 0}}}}}}
  w-3-3-2: {W332}
  w-3-5-2: {W352}
workloads:
  skewed: {{kind: agentic, params: {{n_prompts: 24, system_words: 1500, user_words: 30, max_tokens: 16, zipf_s: 1.2}}}}
rate_unit: saturation
rates: [0.8]
reps: 3
duration_s: 120
warmup_s: 30
seed: 15
""",
    ),
    "k-kill": experiment(
        "k-kill",
        "Replica g0a killed 40 s into the run: error rate and recovery.",
        f"""variants:
  {RR}
  w-3-5-2: {W352}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rate_unit: saturation
rates: [0.5]
reps: 3
duration_s: 120
warmup_s: 20
seed: 16
faults:
  - {{at_s: 40, label: kill-g0a, command: [bash, deploy/kaggle/replicas.sh, kill, g0a]}}
""",
    ),
    "k-stale": experiment(
        "k-stale",
        "Weighted scorer with fresh metrics vs metrics frozen 40 s into the run.",
        f"""variants:
  fresh: {W352}
  stale-after-40s: {{routing: {{policy: weighted_scorer, weights: {{prefix: 3, queue: 5, kv: 2}}}}, faults: {{metrics_stale_after_s: 40}}}}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rate_unit: saturation
rates: [0.8]
reps: 3
duration_s: 120
warmup_s: 20
seed: 17
""",
    ),
    "k-admission": experiment(
        "k-admission",
        "Overload at 1.5 x saturation with admission control off vs on.",
        f"""variants:
  no-admission: {W352}
  admission: {{routing: {{policy: weighted_scorer, weights: {{prefix: 3, queue: 5, kv: 2}}}}, admission: {{enabled: true, max_queue: 64, max_wait_s: 2.0, oversubscription: 1.0}}}}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rate_unit: saturation
rates: [1.5]
reps: 3
duration_s: 120
warmup_s: 20
seed: 18
""",
    ),
    # ---- session 2 (docs/results/kaggle-session-1.md explains why each one exists)
    "k2-pilot": experiment(
        "k2-pilot",
        "Finer round-robin sweep around session 1's saturation bound (2-3 req/s).",
        f"""variants:
  {RR}
workloads:
  agentic: {{kind: agentic, params: {AGENTIC}}}
rates: [1.5, 2, 2.5, 3, 3.5, 4]
reps: 1
duration_s: 60
warmup_s: 15
seed: 21
""",
    ),
    "k2-overflow": experiment(
        "k2-overflow",
        "Working set larger than the pool's KV caches: round-robin vs prefix-only vs 3:3:2.",
        f"""variants:
  {RR}
  w-1-0-0: {W100}
  w-3-3-2: {W332}
workloads:
  overflow: {{kind: agentic, params: {OVERFLOW}}}
rate_unit: saturation
rates: [0.5, 0.8, 1.1]
reps: 3
duration_s: 120
warmup_s: 30
seed: 22
""",
    ),
    "k2-admission": experiment(
        "k2-admission",
        "Real overload (2x and 3x saturation, cache-overflow workload): admission off vs on.",
        f"""variants:
  no-admission: {W332}
  admission: {{routing: {{policy: weighted_scorer, weights: {{prefix: 3, queue: 3, kv: 2}}}}, admission: {{enabled: true, max_queue: 64, max_wait_s: 2.0, oversubscription: 1.0}}}}
workloads:
  overflow: {{kind: agentic, params: {OVERFLOW}}}
rate_unit: saturation
rates: [2.0, 3.0]
reps: 3
duration_s: 120
warmup_s: 30
seed: 23
""",
    ),
    # Session 3. The stub experiment runs before the GPU replicas start, so the router's cost
    # is measured on an otherwise idle VM.
    "k3-stub": f"""# {STUB_DESCRIPTION}
name: k3-stub
description: {json.dumps(STUB_DESCRIPTION)}
router:
  command: [".venv/bin/python", "-m", "cachet", "serve", "--config", "{{config}}", "--port", "{{port}}"]
  port: 8080
  base:
    log_json: true
    log_level: WARNING
    replicas:
      - {{id: stub, url: "http://127.0.0.1:9200", slots: 512}}
    routing:
      policy: round_robin
      max_retries: 0
      seed: 7
      tokenizer: {{kind: hf, path: /tmp/models/qwen2.5-1.5b-instruct}}
variants:
  stub-direct: {{_direct: "http://127.0.0.1:9200"}}
  stub-router: {{}}
workloads:
  short: {{kind: nosharing, params: {{system_words: 30, user_words: 10, max_tokens: 8}}}}
  long: {{kind: agentic, params: {{n_prompts: 24, system_words: 1500, user_words: 30, max_tokens: 8}}}}
rates: [10, 100, 250]
reps: 3
duration_s: 20
warmup_s: 5
seed: 31
""",
    "k3-pilot": experiment(
        "k3-pilot",
        "Round-robin sweep on the ShareGPT chat workload (rates are conversations/s).",
        f"""variants:
  {RR}
workloads:
  chat: {{kind: chat, params: {CHAT}}}
rates: [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
reps: 1
duration_s: 90
warmup_s: 15
seed: 32
""",
    ),
    "k3-chat": experiment(
        "k3-chat",
        "Policies on multi-turn ShareGPT chat at 0.5, 0.8 and 1.1 x round-robin saturation.",
        f"""variants:
  {RR}
  least_requests: {{routing: {{policy: least_requests}}}}
  consistent_hash: {{routing: {{policy: consistent_hash}}}}
  weighted_scorer: {W332}
workloads:
  chat: {{kind: chat, params: {CHAT}}}
rate_unit: saturation
rates: [0.5, 0.8, 1.1]
reps: 3
duration_s: 120
warmup_s: 30
seed: 33
""",
    ),
}

if __name__ == "__main__":
    for name, text in FILES.items():
        (HERE / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")
