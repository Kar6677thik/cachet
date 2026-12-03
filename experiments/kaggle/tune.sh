#!/usr/bin/env bash
# Auto-tune the weighted scorer (and admission) in simulation, calibrated on Kaggle session 1.
#
#   bash experiments/kaggle/tune.sh agentic|overflow <tokenizer dir> <output dir>
#
# The tokenizer dir needs Qwen2.5's tokenizer.json and tokenizer_config.json (every Qwen2.5 size
# shares them). Traces use exactly the workloads the Kaggle experiments ran; they are
# regenerated from fixed seeds here instead of being committed.
#
# Trace sets, fixed before each run (600 s each):
#   agentic   train     k-policies agentic (24 prompts) at 2.2 req/s, seed 101
#             held out  same, fresh sample (202); same at 3.0 req/s (303);
#                       k-weights Zipf-skewed at 1.6 req/s (404)
#   overflow  train     k2-overflow (48 prompts, working set > pool cache) at 2.5 req/s, seed 501
#             held out  same, fresh sample (502); same at 3.5 req/s (503);
#                       k-policies agentic (24 prompts) at 2.2 req/s (504)
# Search: 200 Optuna TPE trials, seed 0, shed rate at most 1%, admission tuned too.
set -euo pipefail

SET=${1:?agentic or overflow}
TOKENIZER=${2:?tokenizer dir}
OUT=${3:?output dir}
DURATION=600
TRACES="$OUT/traces"
mkdir -p "$TRACES"

trace() {  # name experiment workload rate seed
  uv run --frozen python -m loadgen trace --experiment "experiments/kaggle/$2.yaml" \
    --workload "$3" --rate "$4" --duration "$DURATION" --seed "$5" --out "$TRACES/$1.jsonl"
}
case "$SET" in
  agentic)
    trace train k-policies agentic 2.2 101
    trace later k-policies agentic 2.2 202
    trace overload k-policies agentic 3.0 303
    trace skewed k-weights skewed 1.6 404
    HOLDOUTS=(later overload skewed)
    ;;
  overflow)
    trace train k2-overflow overflow 2.5 501
    trace later k2-overflow overflow 2.5 502
    trace overload k2-overflow overflow 3.5 503
    trace agentic24 k-policies agentic 2.2 504
    HOLDOUTS=(later overload agentic24)
    ;;
  *) echo "unknown trace set: $SET" >&2; exit 2 ;;
esac

args=()
for h in "${HOLDOUTS[@]}"; do args+=(--holdout "$h=$TRACES/$h.jsonl"); done
uv run --frozen cachet tune --train "$TRACES/train.jsonl" "${args[@]}" \
  --calibration experiments/kaggle/calibration.yaml --tokenizer-dir "$TOKENIZER" \
  --trials 200 --seed 0 --max-shed 0.01 --out "$OUT"
rm -r "$TRACES"  # regenerable from the seeds above
echo "bash experiments/kaggle/tune.sh $SET <tokenizer dir> $OUT" >"$OUT/command.txt"
