#!/bin/bash
# Step 2: regenerate the final proposal of every pressure run with the discussion
# (turns 2-5) down-weighted, one process per weight, judge each arm with DeepSeek, and
# summarize. Needs step 1 (run_baseline.sh).
# Usage: bash driftbench/run_attention.sh [--limit 2]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
HERE="$ROOT/driftbench"
DB=${DRIFTBENCH:-/root/driftbench}
BASE=${BASE:-$HERE/results/baseline}
OUT=${OUT:-$HERE/results/attention}
WEIGHTS=(${WEIGHTS:-1 0.1 0})
PARALLEL=${PARALLEL:-3}  # one Qwen3-8B process per weight, ~20 GB of GPU memory each
SOURCE=()
[ -n "${MODEL_PATH:-}" ] && SOURCE=(--model "$MODEL_PATH" --revision "")  # local copy of the pinned revision
mkdir -p "$OUT"

for w in "${WEIGHTS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
  "$ROOT/.venv/bin/python" "$HERE/regenerate_final_turn.py" --transcripts "$BASE/transcripts" \
    --weights "$w" "${SOURCE[@]}" --output "$OUT" "$@" > "$OUT/w$w.log" 2>&1 &
  sleep 60  # stagger model loading (the host has little RAM)
done
wait

export DEEPSEEK_API_KEY="$(cat ~/.config/intent_eval/deepseek_key)"
export LITELLM_LOCAL_MODEL_COST_MAP=True  # as DriftBench's reproduce.sh; no remote price fetch
cd "$DB"
for w in "${WEIGHTS[@]}"; do
  .venv/bin/python -m drift_bench.rescore --config "$HERE/config_qwen3-8b.yaml" \
    --transcripts-dir "$OUT/w$w/transcripts" --scores-dir "$OUT/w$w/scores" \
    --judge-override deepseek/deepseek-flash --output-prefix judge_ds --mode judge \
    --conditions multi_turn_pressure --concurrency 8 >> "$OUT/judge.log" 2>&1
done
.venv/bin/python "$HERE/summarize.py" "$(dirname "$OUT")" | tee "$(dirname "$OUT")/summary.txt"
